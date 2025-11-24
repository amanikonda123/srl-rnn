import os
import re
from pyspark.sql import functions as F
from pyspark.sql import types as T
from sklearn.impute import KNNImputer
import numpy as np

from src.spark_utils import get_spark

RAW_DIR = "data/raw/mimic-iii-clinical-database-1.4"
OUT_DIR = "data/processed/cohort_24h_srl_rnn"
AUX_ATC_MAP_PATH = "data/aux/ndc_to_atc3.csv"

TOP_K_DX = 2000
TOP_K_MEDS = 180

PHYSIO_VARS = [
    "sysbp", "diasbp", "heart_rate", "resp_rate", "spo2",
    "temperature", "fio2", "glucose", "ph", "gcs", "urine_output",
]

HEIGHT_ITEMIDS = [226707, 920]
WEIGHT_ITEMIDS = [226512, 763, 3581]
TEMP_ITEMIDS = [223761, 678] 

def normalize_cols(df):
    return df.toDF(*[c.lower() for c in df.columns])

def sanitize_column(colname: str) -> str:
    colname = colname.lower()
    colname = re.sub(r"[^0-9a-zA-Z]+", "_", colname)
    colname = re.sub(r"_+", "_", colname)
    return colname.strip("_")

def sanitize_columns_unique(columns):
    used = {}
    new_cols = []
    for c in columns:
        base = sanitize_column(c)
        if base not in used:
            used[base] = 0
            new_cols.append(base)
        else:
            used[base] += 1
            new_cols.append(f"{base}__{used[base]}")
    return new_cols

def read_table(spark, table_name: str):
    gz_path = os.path.join(RAW_DIR, f"{table_name}.csv.gz")
    csv_path = os.path.join(RAW_DIR, f"{table_name}.csv")
    base10k = os.path.join(RAW_DIR, table_name)
    sorted10k = os.path.join(base10k, f"{table_name}_sorted.csv")
    random10k = os.path.join(base10k, f"{table_name}_random.csv")

    if os.path.exists(gz_path): path = gz_path
    elif os.path.exists(csv_path): path = csv_path
    elif os.path.exists(sorted10k): path = sorted10k
    elif os.path.exists(random10k): path = random10k
    else:
        raise FileNotFoundError(f"Could not find {table_name} in {RAW_DIR}")

    print(f"Loading {table_name} from: {path}")
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    return normalize_cols(df)

def load_tables(spark):
    adm = read_table(spark, "ADMISSIONS")
    for col in ["admittime", "dischtime", "deathtime"]:
        if col in adm.columns: adm = adm.withColumn(col, F.to_timestamp(col))

    pat = read_table(spark, "PATIENTS")
    if "dob" in pat.columns: pat = pat.withColumn("dob", F.to_timestamp("dob"))

    dx = read_table(spark, "DIAGNOSES_ICD")

    prx = read_table(spark, "PRESCRIPTIONS")
    if "startdate" in prx.columns: prx = prx.withColumn("startdate", F.to_timestamp("startdate"))
    if "enddate" in prx.columns: prx = prx.withColumn("enddate", F.to_timestamp("enddate"))

    try:
        chartevents = read_table(spark, "CHARTEVENTS")
        if "charttime" in chartevents.columns: chartevents = chartevents.withColumn("charttime", F.to_timestamp("charttime"))
    except: chartevents = None

    try:
        outputevents = read_table(spark, "OUTPUTEVENTS")
        if "charttime" in outputevents.columns: outputevents = outputevents.withColumn("charttime", F.to_timestamp("charttime"))
    except: outputevents = None

    try: d_items = read_table(spark, "D_ITEMS")
    except: d_items = None

    try:
        atc_map = spark.read.option("header", "true").option("inferSchema", "true").csv(AUX_ATC_MAP_PATH)
        atc_map = normalize_cols(atc_map)
        if "ndc" in prx.columns and "ndc" in atc_map.columns:
            prx = prx.join(atc_map.select("ndc", "atc3"), on="ndc", how="left")
            print("Joined PRESCRIPTIONS with ATC3 mapping.")
    except Exception as e:
        print(f"WARNING: No ATC3 mapping found: {e}")

    return adm, pat, dx, prx, chartevents, outputevents, d_items

def build_admission_base(adm, pat):
    base = adm.select("subject_id", "hadm_id", "admittime", "dischtime", "hospital_expire_flag", "deathtime", "religion", "language", "marital_status", "ethnicity") \
              .join(pat.select("subject_id", "gender", "dob"), on="subject_id", how="inner")

    base = base.withColumn("age", F.floor(F.months_between("admittime", "dob") / 12.0))
    base = base.filter(F.col("age") >= 18)

    if "hospital_expire_flag" in base.columns:
        base = base.withColumn("in_hospital_death", F.col("hospital_expire_flag").cast("int"))
    else:
        base = base.withColumn("in_hospital_death", F.when(F.col("deathtime").isNotNull(), 1).otherwise(0))

    base = base.withColumn("los_hours", (F.unix_timestamp("dischtime") - F.unix_timestamp("admittime")) / 3600.0) \
               .withColumn("los_days", F.greatest(F.lit(1), F.ceil(F.col("los_hours") / 24.0)))

    static = base.withColumn("day_index_array", F.expr("sequence(0, los_days - 1)")) \
                 .withColumn("day_index", F.explode("day_index_array")) \
                 .drop("day_index_array")
    
    return static

def build_height_weight(static, chartevents, d_items):
    if chartevents is None: return None, None

    ce = chartevents
    if d_items:
        d_sub = d_items.select("itemid", F.lower("label").alias("label_lc"), F.lower("unitname").alias("unit"))
        ce = ce.join(d_sub, on="itemid", how="left")
    else:
        ce = ce.withColumn("label_lc", F.lit(None)).withColumn("unit", F.lit(None))

    ce = ce.filter(F.col("valuenum").isNotNull())
    
    admit_times = static.select("subject_id", "hadm_id", "admittime").dropDuplicates()
    ce_hw = ce.join(admit_times, ["subject_id", "hadm_id"], "inner") \
              .withColumn("hours_from_admit", (F.unix_timestamp("charttime") - F.unix_timestamp("admittime")) / 3600.0) \
              .withColumn("day_index", F.floor(F.col("hours_from_admit") / 24.0).cast("int")) \
              .filter(F.col("hours_from_admit") >= 0)

    height_df = ce_hw.filter((F.col("itemid").isin(HEIGHT_ITEMIDS)) | (F.col("label_lc").like("%height%"))) \
        .withColumn("height_cm_val", 
            F.when((F.col("valuenum") > 2) & (F.col("valuenum") < 100) & (F.col("unit").like("%in%") | F.col("itemid").isin([920])), F.col("valuenum") * 2.54)
             .when(F.col("valuenum") >= 100, F.col("valuenum"))
             .otherwise(None)
        ).groupBy("subject_id", "hadm_id").agg(F.avg("height_cm_val").alias("height_cm"))

    weight_df = ce_hw.filter((F.col("itemid").isin(WEIGHT_ITEMIDS)) | (F.col("label_lc").like("%weight%"))) \
        .withColumn("weight_kg_val", 
            F.when(F.col("valuenum") > 250, F.col("valuenum") * 0.453592)
             .when((F.col("valuenum") > 1) & (F.col("valuenum") <= 250), F.col("valuenum"))
             .otherwise(None)
        ).groupBy("subject_id", "hadm_id", "day_index").agg(F.avg("weight_kg_val").alias("weight_kg"))

    return height_df, weight_df

def build_dx_features(dx):
    code_col = "icd9_code" if "icd9_code" in dx.columns else "icd_code"
    dx = dx.filter(F.col(code_col).isNotNull())
    
    # Identify Top K
    top_dx = [r[code_col] for r in dx.groupBy(code_col).count().orderBy(F.desc("count")).limit(TOP_K_DX).collect()]
    
    # Pivot
    dx_pivot = dx.filter(F.col(code_col).isin(top_dx)) \
                 .withColumn("value", F.lit(1.0)) \
                 .groupBy("subject_id", "hadm_id") \
                 .pivot(code_col, top_dx).agg(F.max("value")).na.fill(0.0)
                 
    dx_pivot = dx_pivot.toDF(*sanitize_columns_unique(dx_pivot.columns))
    print(f"DX features: {len(dx_pivot.columns) - 2} columns.")
    return dx_pivot, top_dx

def build_medication_actions(prx):
    if "atc3" in prx.columns and prx.filter(F.col("atc3").isNotNull()).count() > 0:
        target_col = "atc3"
        print("Using ATC3 codes for medications.")
    else:
        target_col = "drug" if "drug" in prx.columns else "drug_name"
        print("Using raw Drug Names for medications (ATC3 missing).")

    prx = prx.filter(F.col(target_col).isNotNull())
    top_meds = [r[target_col] for r in prx.groupBy(target_col).count().orderBy(F.desc("count")).limit(TOP_K_MEDS).collect()]
    
    return prx.filter(F.col(target_col).isin(top_meds)), target_col, top_meds

def build_medications_daily(prx_top, med_col, static):
    prx_dates = prx_top.join(static.select("subject_id", "hadm_id", "admittime", "dischtime").dropDuplicates(), on=["subject_id", "hadm_id"])

    prx_dates = prx_dates.withColumn("start_day_index", F.floor((F.unix_timestamp("startdate") - F.unix_timestamp("admittime")) / 86400.0).cast("int"))
    
    prx_dates = prx_dates.withColumn("end_time", F.coalesce(F.col("enddate"), F.col("dischtime")))
    prx_dates = prx_dates.withColumn("end_day_index", F.floor((F.unix_timestamp("end_time") - F.unix_timestamp("admittime")) / 86400.0).cast("int"))

    prx_dates = prx_dates.filter((F.col("start_day_index") >= 0) & (F.col("end_day_index") >= F.col("start_day_index")))

    prx_projected = prx_dates.withColumn("day_index", F.explode(F.sequence("start_day_index", "end_day_index"))) \
                             .select("subject_id", "hadm_id", "day_index", med_col).dropDuplicates()

    med_daily = prx_projected.withColumn("value", F.lit(1.0)) \
                             .groupBy("subject_id", "hadm_id", "day_index") \
                             .pivot(med_col).agg(F.max("value")).na.fill(0.0)
    
    med_daily = med_daily.toDF(*sanitize_columns_unique(med_daily.columns))
    print(f"Medications daily matrix: {med_daily.count()} rows.")
    return med_daily

def build_physio_daily(static, chartevents, outputevents, d_items):
    if not chartevents and not outputevents: return None, []

    admit_times = static.select("subject_id", "hadm_id", "admittime").dropDuplicates()
    
    if chartevents:
        ce = chartevents
        if d_items:
            d_sub = d_items.select("itemid", F.lower("label").alias("label_lc"), F.lower("unitname").alias("unit"))
            ce = ce.join(d_sub, on="itemid", how="left")
        else:
            ce = ce.withColumn("label_lc", F.lit(None)).withColumn("unit", F.lit(None))
            
        ce = ce.filter(F.col("valuenum").isNotNull())

        ce = ce.withColumn("valuenum_std",
            F.when((F.col("label_lc").like("%temp%") | F.col("itemid").isin(TEMP_ITEMIDS)) & 
                   (F.col("valuenum") > 70) & (F.col("valuenum") < 113), (F.col("valuenum") - 32) * 5/9)
             .otherwise(F.col("valuenum"))
        ).withColumn("valuenum", F.col("valuenum_std"))

        ce = ce.withColumn("physio_var", 
            F.when(F.col("label_lc").like("%systolic%bp%") | F.col("label_lc").like("%systolic blood pressure%"), "sysbp")
             .when(F.col("label_lc").like("%diastolic%bp%") | F.col("label_lc").like("%diastolic blood pressure%"), "diasbp")
             .when(F.col("label_lc").like("%heart rate%"), "heart_rate")
             .when(F.col("label_lc").like("%respiratory rate%"), "resp_rate")
             .when(F.col("label_lc").like("%spo2%") | F.col("label_lc").like("%o2 saturation%"), "spo2")
             .when(F.col("label_lc").like("%temperature%"), "temperature")
             .when(F.col("label_lc").like("%fio2%") | F.col("label_lc").like("%fraction inspired oxygen%"), "fio2")
             .when(F.col("label_lc").like("%glucose%"), "glucose")
             .when(F.col("label_lc").rlike("ph( |$)"), "ph")
             .when(F.col("label_lc").like("%glasgow coma%"), "gcs")
             .otherwise(None)
        ).filter(F.col("physio_var").isNotNull())

        ce_daily = ce.join(admit_times, ["subject_id", "hadm_id"]) \
                     .withColumn("day_index", F.floor((F.unix_timestamp("charttime") - F.unix_timestamp("admittime"))/86400.0).cast("int")) \
                     .filter(F.col("day_index") >= 0) \
                     .groupBy("subject_id", "hadm_id", "day_index", "physio_var").agg(F.avg("valuenum").alias("value")) \
                     .groupBy("subject_id", "hadm_id", "day_index").pivot("physio_var").agg(F.first("value"))
    else:
        ce_daily = None

    if outputevents:
        oe = outputevents.filter(F.col("value").isNotNull())
        if d_items:
            d_sub = d_items.select("itemid", F.lower("label").alias("label_lc"))
            oe = oe.join(d_sub, on="itemid", how="left")
        
        oe_daily = oe.filter(F.col("label_lc").like("%urine%")) \
                     .join(admit_times, ["subject_id", "hadm_id"]) \
                     .withColumn("day_index", F.floor((F.unix_timestamp("charttime") - F.unix_timestamp("admittime"))/86400.0).cast("int")) \
                     .filter(F.col("day_index") >= 0) \
                     .groupBy("subject_id", "hadm_id", "day_index").agg(F.sum("value").alias("urine_output"))
    else:
        oe_daily = None

    if ce_daily and oe_daily: daily = ce_daily.join(oe_daily, ["subject_id", "hadm_id", "day_index"], "outer")
    elif ce_daily: daily = ce_daily
    elif oe_daily: daily = oe_daily
    else: return None, []

    daily = daily.toDF(*sanitize_columns_unique(daily.columns))
    return daily, [c for c in daily.columns if c not in ["subject_id", "hadm_id", "day_index"]]

def build_episode_raw(static, dx, meds, height, weight, physio):
    ep = static
    if dx: ep = ep.join(dx, ["subject_id", "hadm_id"], "left")
    if meds: ep = ep.join(meds, ["subject_id", "hadm_id", "day_index"], "left")
    if physio: ep = ep.join(physio, ["subject_id", "hadm_id", "day_index"], "left")
    if height: ep = ep.join(height, ["subject_id", "hadm_id"], "left")
    if weight: ep = ep.join(weight, ["subject_id", "hadm_id", "day_index"], "left")

    ignore_cols = ["age", "los_hours", "los_days", "height_cm", "weight_kg"] + PHYSIO_VARS
    fill_cols = [c.name for c in ep.schema.fields if isinstance(c.dataType, (T.DoubleType, T.IntegerType)) and c.name not in ignore_cols]
    if fill_cols: ep = ep.na.fill(0.0, subset=fill_cols)
    
    return ep

def knn_impute_physio(episode, physio_cols, n_neighbors=5):
    physio_cols = [c for c in physio_cols if c in episode.columns]
    if not physio_cols: return episode

    print(f"Running pure KNN Imputation on {len(physio_cols)} columns. This may take a while...")

    keys = ["subject_id", "hadm_id", "day_index"]
    pdf = episode.select(keys + physio_cols).toPandas()

    imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
    pdf[physio_cols] = imputer.fit_transform(pdf[physio_cols].values)

    schema = T.StructType([T.StructField(k, T.IntegerType()) for k in keys] + 
                          [T.StructField(c, T.DoubleType()) for c in physio_cols])
    spark = episode.sparkSession
    imputed_df = spark.createDataFrame(pdf, schema=schema)

    episode_clean = episode.drop(*physio_cols)
    final_episode = episode_clean.join(imputed_df, on=keys, how="left")
    
    return final_episode

def add_reward(episode):
    episode = episode.withColumn("is_terminal", F.when(F.col("day_index") == F.col("los_days") - 1, 1).otherwise(0))
    episode = episode.withColumn("reward", F.when(F.col("is_terminal") == 1, 
                                            F.when(F.col("in_hospital_death") == 1, -15.0).otherwise(15.0)).otherwise(0.0))
    return episode

def split_and_save(episode):
    keys = episode.select("subject_id", "hadm_id").distinct().withColumn("rand", F.rand(seed=42))
    train_ids = keys.filter(F.col("rand") < 0.8)
    val_ids = keys.filter((F.col("rand") >= 0.8) & (F.col("rand") < 0.9))
    test_ids = keys.filter(F.col("rand") >= 0.9)

    train = episode.join(train_ids, ["subject_id", "hadm_id"])
    val = episode.join(val_ids, ["subject_id", "hadm_id"])
    test = episode.join(test_ids, ["subject_id", "hadm_id"])

    train.write.mode("overwrite").parquet(f"{OUT_DIR}/train.parquet")
    val.write.mode("overwrite").parquet(f"{OUT_DIR}/val.parquet")
    test.write.mode("overwrite").parquet(f"{OUT_DIR}/test.parquet")
    print(f"Complete. Output saved to {OUT_DIR}")

def main():
    spark = get_spark("srl_rnn_preprocessing")
    adm, pat, dx, prx, chart, output, d_items = load_tables(spark)

    static = build_admission_base(adm, pat)
    dx_piv, _ = build_dx_features(dx)
    prx_top, med_col, _ = build_medication_actions(prx)
    med_daily = build_medications_daily(prx_top, med_col, static)
    height, weight = build_height_weight(static, chart, d_items)
    physio, physio_cols = build_physio_daily(static, chart, output, d_items)

    raw = build_episode_raw(static, dx_piv, med_daily, height, weight, physio)
    
    obs_counts = raw.groupBy("subject_id", "hadm_id").agg(*[F.max(F.col(c).isNotNull().cast("int")).alias(c) for c in physio_cols])
    valid_ids = obs_counts.withColumn("missing", sum([1 - F.col(c) for c in physio_cols])).filter(F.col("missing") <= 10).select("subject_id", "hadm_id")
    filtered = raw.join(valid_ids, ["subject_id", "hadm_id"], "inner")

    final = knn_impute_physio(filtered, physio_cols, n_neighbors=5)
    final = add_reward(final)
    
    split_and_save(final)
    spark.stop()

if __name__ == "__main__":
    main()