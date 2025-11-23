import os
import re
from pyspark.sql import functions as F
from pyspark.sql import types as T
from sklearn.impute import KNNImputer
import numpy as np

from src.spark_utils import get_spark

RAW_DIR = "data/raw/mimic-iii-clinical-database-1.4"

OUT_DIR = "data/processed/cohort_24h_srl_rnn"

TOP_K_DX = 2000
TOP_K_MEDS = 180

AUX_ATC_MAP_PATH = "data/aux/ndc_to_atc3.csv"

PHYSIO_VARS = [
    "sysbp",
    "diasbp",
    "heart_rate",
    "resp_rate",
    "spo2",
    "temperature",
    "fio2",
    "glucose",
    "ph",
    "gcs",
    "urine_output",
]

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

    if os.path.exists(gz_path):
        path = gz_path
    elif os.path.exists(csv_path):
        path = csv_path
    elif os.path.exists(sorted10k):
        path = sorted10k
    elif os.path.exists(random10k):
        path = random10k
    else:
        raise FileNotFoundError(
            f"Could not find {table_name} in any supported location:\n"
            f"  {gz_path}\n  {csv_path}\n  {sorted10k}\n  {random10k}"
        )

    print(f"Loading {table_name} from: {path}")
    df = (
        spark.read
             .option("header", "true")
             .option("inferSchema", "true")
             .csv(path)
    )
    return normalize_cols(df)

def load_tables(spark):
    adm = read_table(spark, "ADMISSIONS")
    for col in ["admittime", "dischtime", "deathtime", "edregtime", "edouttime"]:
        if col in adm.columns:
            adm = adm.withColumn(col, F.to_timestamp(col))

    pat = read_table(spark, "PATIENTS")
    if "dob" in pat.columns:
        pat = pat.withColumn("dob", F.to_timestamp("dob"))
    if "dod" in pat.columns:
        pat = pat.withColumn("dod", F.to_timestamp("dod"))

    dx = read_table(spark, "DIAGNOSES_ICD")

    prx = read_table(spark, "PRESCRIPTIONS")
    if "startdate" in prx.columns:
        prx = prx.withColumn("startdate", F.to_timestamp("startdate"))

    try:
        chartevents = read_table(spark, "CHARTEVENTS")
        if "charttime" in chartevents.columns:
            chartevents = chartevents.withColumn("charttime", F.to_timestamp("charttime"))
        print("Loaded CHARTEVENTS.")
    except Exception as e:
        print(f"WARNING: could not load CHARTEVENTS: {e}")
        chartevents = None

    try:
        outputevents = read_table(spark, "OUTPUTEVENTS")
        if "charttime" in outputevents.columns:
            outputevents = outputevents.withColumn("charttime", F.to_timestamp("charttime"))
        print("Loaded OUTPUTEVENTS.")
    except Exception as e:
        print(f"WARNING: could not load OUTPUTEVENTS: {e}")
        outputevents = None

    try:
        d_items = read_table(spark, "D_ITEMS")
        print("Loaded D_ITEMS.")
    except Exception as e:
        print(f"WARNING: could not load D_ITEMS: {e}")
        d_items = None

    try:
        atc_map = (
            spark.read
                 .option("header", "true")
                 .option("inferSchema", "true")
                 .csv(AUX_ATC_MAP_PATH)
        )
        atc_map = normalize_cols(atc_map)  # ensure ndc, atc3
        if "ndc" in prx.columns and "ndc" in atc_map.columns:
            prx = prx.join(atc_map.select("ndc", "atc3"), on="ndc", how="left")
            print("Joined PRESCRIPTIONS with NDC→ATC3 mapping.")
        else:
            print("WARNING: 'ndc' column missing in PRESCRIPTIONS or mapping; no ATC3 join.")
    except Exception as e:
        print(f"WARNING: could not load ATC3 mapping from {AUX_ATC_MAP_PATH}: {e}")

    return adm, pat, dx, prx, chartevents, outputevents, d_items

def build_admission_base(adm, pat):
    base = (
        adm.select(
            "subject_id", "hadm_id",
            "admittime", "dischtime",
            "religion", "language", "marital_status", "ethnicity",
            "hospital_expire_flag", "deathtime"
        )
        .join(
            pat.select("subject_id", "gender", "dob"),
            on="subject_id",
            how="inner"
        )
    )

    base = base.withColumn(
        "age",
        F.floor(F.months_between("admittime", "dob") / 12.0)
    )

    base = base.filter(F.col("age") >= 18)

    if "hospital_expire_flag" in base.columns:
        base = base.withColumn(
            "in_hospital_death", F.col("hospital_expire_flag").cast("int")
        )
    else:
        base = base.withColumn(
            "in_hospital_death",
            F.when(F.col("deathtime").isNotNull(), 1).otherwise(0)
        )

    base = base.withColumn(
        "los_hours",
        (F.unix_timestamp("dischtime") - F.unix_timestamp("admittime")) / 3600.0
    ).withColumn(
        "los_days",
        F.greatest(F.lit(1), F.ceil(F.col("los_hours") / 24.0))
    )

    static = base.select(
        "subject_id", "hadm_id",
        "admittime", "dischtime",
        "gender", "age",
        "religion", "language", "marital_status", "ethnicity",
        "in_hospital_death", "los_hours", "los_days"
    )

    static = (
        static.withColumn("day_index_array", F.expr("sequence(0, los_days - 1)"))
              .withColumn("day_index", F.explode("day_index_array"))
              .drop("day_index_array")
    )

    return static

HEIGHT_ITEMIDS = [226707, 920]
WEIGHT_ITEMIDS = [226512, 763, 3581]


def build_height_weight(static, chartevents, d_items):
    if chartevents is None:
        return None, None

    ce = chartevents
    if d_items is not None:
        d_sub = d_items.select("itemid", F.lower("label").alias("label_lc"))
        ce = ce.join(d_sub, on="itemid", how="left")
    else:
        ce = ce.withColumn("label_lc", F.lit(None).cast("string"))

    ce = ce.select(
        "subject_id", "hadm_id", "charttime", "itemid", "valuenum", "label_lc"
    ).filter(F.col("valuenum").isNotNull())

    height_cond = (
        (F.col("itemid").isin(HEIGHT_ITEMIDS)) |
        (F.col("label_lc").like("%height%"))
    )
    weight_cond = (
        (F.col("itemid").isin(WEIGHT_ITEMIDS)) |
        (F.col("label_lc").like("%weight%"))
    )

    admit_times = static.select("subject_id", "hadm_id", "admittime").dropDuplicates()

    ce_hw = (
        ce.join(admit_times, ["subject_id", "hadm_id"], "inner")
          .withColumn(
              "hours_from_admit",
              (F.unix_timestamp("charttime") - F.unix_timestamp("admittime")) / 3600.0
          )
          .filter(F.col("hours_from_admit") >= 0)
          .withColumn(
              "day_index",
              F.floor(F.col("hours_from_admit") / 24.0).cast("int")
          )
    )

    height_df = (
        ce_hw.filter(height_cond)
             .groupBy("subject_id", "hadm_id")
             .agg(F.avg("valuenum").alias("height_cm"))
    )

    weight_df = (
        ce_hw.filter(weight_cond)
             .groupBy("subject_id", "hadm_id", "day_index")
             .agg(F.avg("valuenum").alias("weight_kg"))
    )

    return height_df, weight_df

def build_dx_features(dx):
    if "icd9_code" in dx.columns:
        code_col = "icd9_code"
    elif "icd_code" in dx.columns:
        code_col = "icd_code"
    else:
        raise ValueError(f"No ICD code column in DIAGNOSES_ICD: {dx.columns}")

    dx = dx.filter(F.col(code_col).isNotNull())

    dx_counts = (
        dx.groupBy(code_col)
          .count()
          .orderBy(F.desc("count"))
          .limit(TOP_K_DX)
    )
    top_dx = [r[code_col] for r in dx_counts.collect()]

    dx_top = dx.filter(F.col(code_col).isin(top_dx))

    dx_pivot = (
        dx_top.withColumn("value", F.lit(1.0))
              .groupBy("subject_id", "hadm_id")
              .pivot(code_col, top_dx)
              .agg(F.max("value"))
              .na.fill(0.0)
    )

    dx_pivot = dx_pivot.toDF(*sanitize_columns_unique(dx_pivot.columns))

    print(f"DX feature columns (excluding ids): {len(dx_pivot.columns) - 2}")
    return dx_pivot, top_dx

def build_medication_actions(prx):
    if "atc3" in prx.columns:
        prx_atc = prx.filter(F.col("atc3").isNotNull())
        if prx_atc.count() > 0:
            atc_counts = (
                prx_atc.groupBy("atc3")
                       .count()
                       .orderBy(F.desc("count"))
                       .limit(TOP_K_MEDS)
            )
            top_atc3 = [r["atc3"] for r in atc_counts.collect()]
            prx_top = prx_atc.filter(F.col("atc3").isin(top_atc3))
            print(f"\nUsing ATC3-based meds: {len(top_atc3)} classes (target ~{TOP_K_MEDS})\n")
            return prx_top, "atc3", top_atc3
        else:
            print("WARNING: 'atc3' column present but all null; falling back to raw drugs.")

    lower = [c.lower() for c in prx.columns]
    if "drug" in lower:
        med_col = prx.columns[lower.index("drug")]
    elif "drug_name" in lower:
        med_col = prx.columns[lower.index("drug_name")]
    else:
        raise ValueError(f"No usable drug column in PRESCRIPTIONS: {prx.columns}")

    prx_nonnull = prx.filter(F.col(med_col).isNotNull())

    med_counts = (
        prx_nonnull.groupBy(med_col)
                   .count()
                   .orderBy(F.desc("count"))
                   .limit(TOP_K_MEDS)
    )
    top_meds = [r[med_col] for r in med_counts.collect()]

    print(f"\nUsing RAW drug-based meds: {len(top_meds)} classes (target ~{TOP_K_MEDS})\n")

    prx_top = prx_nonnull.filter(F.col(med_col).isin(top_meds))
    return prx_top, med_col, top_meds


def build_medications_daily(prx_top, med_col, static):
    if "startdate" not in prx_top.columns:
        prx_with_day = (
            prx_top.join(
                static.select("subject_id", "hadm_id", "admittime").dropDuplicates(),
                on=["subject_id", "hadm_id"],
                how="inner"
            )
            .withColumn("day_index", F.lit(0).cast("int"))
        )
    else:
        prx_with_day = (
            prx_top.join(
                static.select("subject_id", "hadm_id", "admittime").dropDuplicates(),
                on=["subject_id", "hadm_id"],
                how="inner"
            )
            .withColumn(
                "hours_from_admit",
                (F.unix_timestamp("startdate") - F.unix_timestamp("admittime")) / 3600.0
            )
            .filter(F.col("hours_from_admit") >= 0)
            .withColumn(
                "day_index",
                F.floor(F.col("hours_from_admit") / 24.0).cast("int")
            )
        )

    med_daily = (
        prx_with_day.withColumn("value", F.lit(1.0))
                    .groupBy("subject_id", "hadm_id", "day_index")
                    .pivot(med_col)
                    .agg(F.max("value"))
                    .na.fill(0.0)
    )

    med_daily = med_daily.toDF(*sanitize_columns_unique(med_daily.columns))

    print(f"med_daily: rows={med_daily.count()}, cols={len(med_daily.columns)}")
    return med_daily

def build_physio_daily(static, chartevents, outputevents, d_items):
    if chartevents is None and outputevents is None:
        return None, []

    admit_times = static.select("subject_id", "hadm_id", "admittime").dropDuplicates()

    if chartevents is not None:
        ce = chartevents
        if d_items is not None:
            d_sub = d_items.select("itemid", F.lower("label").alias("label_lc"))
            ce = ce.join(d_sub, on="itemid", how="left")
        else:
            ce = ce.withColumn("label_lc", F.lit(None).cast("string"))

        ce = ce.select(
            "subject_id", "hadm_id", "charttime",
            "itemid", "valuenum", "label_lc"
        ).filter(F.col("valuenum").isNotNull())

        ce = ce.withColumn(
            "physio_var",
            F.when(F.col("label_lc").like("%systolic%bp%"), "sysbp")
             .when(F.col("label_lc").like("%systolic blood pressure%"), "sysbp")
             .when(F.col("label_lc").like("%diastolic%bp%"), "diasbp")
             .when(F.col("label_lc").like("%diastolic blood pressure%"), "diasbp")
             .when(F.col("label_lc").like("%heart rate%"), "heart_rate")
             .when(F.col("label_lc").like("%respiratory rate%"), "resp_rate")
             .when(F.col("label_lc").like("%spo2%"), "spo2")
             .when(F.col("label_lc").like("%o2 saturation%"), "spo2")
             .when(F.col("label_lc").like("%temperature%"), "temperature")
             .when(F.col("label_lc").like("%fio2%"), "fio2")
             .when(F.col("label_lc").like("%fraction inspired oxygen%"), "fio2")
             .when(F.col("label_lc").like("%glucose%"), "glucose")
             .when(F.col("label_lc").like("%ph %"), "ph")
             .when(F.col("label_lc").like("ph"), "ph")
             .when(F.col("label_lc").like("%glasgow coma%"), "gcs")
             .otherwise(F.lit(None))
        )

        ce = ce.filter(F.col("physio_var").isNotNull())

        ce = (
            ce.join(admit_times, ["subject_id", "hadm_id"], "inner")
              .withColumn(
                  "hours_from_admit",
                  (F.unix_timestamp("charttime") - F.unix_timestamp("admittime")) / 3600.0
              )
              .filter(F.col("hours_from_admit") >= 0)
              .withColumn(
                  "day_index",
                  F.floor(F.col("hours_from_admit") / 24.0).cast("int")
              )
        )

        ce_physio = (
            ce.groupBy("subject_id", "hadm_id", "day_index", "physio_var")
              .agg(F.avg("valuenum").alias("value"))
        )

        physio_pivot = (
            ce_physio.groupBy("subject_id", "hadm_id", "day_index")
                     .pivot("physio_var")
                     .agg(F.first("value"))
        )
    else:
        physio_pivot = None

    if outputevents is not None:
        oe = outputevents
        if d_items is not None:
            d_sub = d_items.select("itemid", F.lower("label").alias("label_lc"))
            oe = oe.join(d_sub, on="itemid", how="left")
        else:
            oe = oe.withColumn("label_lc", F.lit(None).cast("string"))

        oe = oe.select(
            "subject_id", "hadm_id", "charttime",
            "itemid", "value", "label_lc"
        ).filter(F.col("value").isNotNull())

        oe = oe.filter(F.col("label_lc").like("%urine%"))

        oe = (
            oe.join(admit_times, ["subject_id", "hadm_id"], "inner")
              .withColumn(
                  "hours_from_admit",
                  (F.unix_timestamp("charttime") - F.unix_timestamp("admittime")) / 3600.0
              )
              .filter(F.col("hours_from_admit") >= 0)
              .withColumn(
                  "day_index",
                  F.floor(F.col("hours_from_admit") / 24.0).cast("int")
              )
        )

        urine_daily = (
            oe.groupBy("subject_id", "hadm_id", "day_index")
              .agg(F.sum("value").alias("urine_output"))
        )
    else:
        urine_daily = None

    if physio_pivot is not None and urine_daily is not None:
        physio_daily = physio_pivot.join(
            urine_daily,
            on=["subject_id", "hadm_id", "day_index"],
            how="outer"
        )
    elif physio_pivot is not None:
        physio_daily = physio_pivot
    elif urine_daily is not None:
        physio_daily = urine_daily
    else:
        return None, []

    physio_daily = physio_daily.toDF(*sanitize_columns_unique(physio_daily.columns))

    physio_cols_present = [c for c in physio_daily.columns
                           if c not in ("subject_id", "hadm_id", "day_index")]

    print(f"Physio daily: rows={physio_daily.count()}, physio_cols={len(physio_cols_present)}")
    return physio_daily, physio_cols_present

def build_episode_raw(static, dx_pivot, med_daily, height_df, weight_df, physio_daily):
    episode = static

    if dx_pivot is not None:
        episode = episode.join(dx_pivot, on=["subject_id", "hadm_id"], how="left")

    if med_daily is not None:
        episode = episode.join(med_daily, on=["subject_id", "hadm_id", "day_index"], how="left")

    if physio_daily is not None:
        episode = episode.join(physio_daily, on=["subject_id", "hadm_id", "day_index"], how="left")

    if height_df is not None:
        episode = episode.join(height_df, on=["subject_id", "hadm_id"], how="left")

    if weight_df is not None:
        episode = episode.join(weight_df, on=["subject_id", "hadm_id", "day_index"], how="left")

    binary_like_cols = []
    for f in episode.schema.fields:
        if isinstance(f.dataType, (T.IntegerType, T.LongType, T.FloatType, T.DoubleType)):
            if f.name not in ["age", "los_hours", "los_days", "height_cm", "weight_kg"]:
                binary_like_cols.append(f.name)

    if binary_like_cols:
        episode = episode.na.fill(0.0, subset=binary_like_cols)

    print(f"Raw episode (before KNN imputation): rows={episode.count()}, cols={len(episode.columns)}")
    return episode

def remove_sparse_admissions(episode, physio_cols):
    if not physio_cols:
        return episode

    physio_cols = [c for c in physio_cols if c in episode.columns]
    if not physio_cols:
        return episode

    agg_exprs = [
        F.max(F.col(c).isNotNull().cast("int")).alias(f"{c}_obs")
        for c in physio_cols
    ]

    obs = episode.groupBy("subject_id", "hadm_id").agg(*agg_exprs)

    missing_expr = None
    for c in physio_cols:
        col_obs = F.col(f"{c}_obs")
        term = (1 - col_obs)
        missing_expr = term if missing_expr is None else (missing_expr + term)

    obs = obs.withColumn("missing_physio_vars", missing_expr)

    good_ids = obs.filter(F.col("missing_physio_vars") <= 10).select("subject_id", "hadm_id")

    filtered = episode.join(good_ids, on=["subject_id", "hadm_id"], how="inner")

    print(
        f"Removed sparse admissions: kept {filtered.select('subject_id','hadm_id').distinct().count()} "
        f"admissions out of {episode.select('subject_id','hadm_id').distinct().count()}"
    )

    return filtered

def knn_impute_physio(episode, physio_cols, n_neighbors=5):
    physio_cols = [c for c in physio_cols if c in episode.columns]
    if not physio_cols:
        print("No physio columns for KNN imputation; skipping.")
        return episode

    cols = ["subject_id", "hadm_id", "day_index"] + physio_cols
    pdf = episode.select(*cols).toPandas()

    imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
    physio_array = imputer.fit_transform(pdf[physio_cols].values)

    pdf_imputed = pdf.copy()
    pdf_imputed[physio_cols] = physio_array

    spark = episode.sparkSession
    physio_imputed = spark.createDataFrame(pdf_imputed)

    episode_wo_physio = episode.drop(*physio_cols)

    episode_imputed = episode_wo_physio.join(
        physio_imputed.select("subject_id", "hadm_id", "day_index", *physio_cols),
        on=["subject_id", "hadm_id", "day_index"],
        how="left"
    )

    print("Applied KNN imputation to physio variables.")
    return episode_imputed

def add_reward(episode):
    episode = episode.withColumn(
        "is_terminal",
        F.when(F.col("day_index") == F.col("los_days") - 1, 1).otherwise(0)
    )

    episode = episode.withColumn(
        "reward",
        F.when(
            F.col("is_terminal") == 1,
            F.when(F.col("in_hospital_death") == 1, -15.0).otherwise(15.0)
        ).otherwise(0.0)
    )

    return episode


def split_and_save(episode):
    adm_keys = (
        episode.select("subject_id", "hadm_id")
               .distinct()
               .withColumn("rand", F.rand())
    )

    train_ids = adm_keys.filter(F.col("rand") < 0.8)
    val_ids = adm_keys.filter((F.col("rand") >= 0.8) & (F.col("rand") < 0.9))
    test_ids = adm_keys.filter(F.col("rand") >= 0.9)

    train = episode.join(train_ids, ["subject_id", "hadm_id"])
    val = episode.join(val_ids, ["subject_id", "hadm_id"])
    test = episode.join(test_ids, ["subject_id", "hadm_id"])

    train = train.coalesce(8)
    val = val.coalesce(4)
    test = test.coalesce(4)

    train.write.mode("overwrite").parquet(f"{OUT_DIR}/train.parquet")
    val.write.mode("overwrite").parquet(f"{OUT_DIR}/val.parquet")
    test.write.mode("overwrite").parquet(f"{OUT_DIR}/test.parquet")

    print("Saved train/val/test to", OUT_DIR)

def main():
    spark = get_spark("srl_rnn_mimic_preprocessing")

    adm, pat, dx, prx, chartevents, outputevents, d_items = load_tables(spark)

    static = build_admission_base(adm, pat)

    dx_pivot, _ = build_dx_features(dx)

    height_df, weight_df = build_height_weight(static, chartevents, d_items)

    prx_top, med_col, _ = build_medication_actions(prx)
    med_daily = build_medications_daily(prx_top, med_col, static)

    physio_daily, physio_cols_present = build_physio_daily(
        static, chartevents, outputevents, d_items
    )
    episode_raw = build_episode_raw(
        static, dx_pivot, med_daily,
        height_df, weight_df,
        physio_daily
    )

    episode_filtered = remove_sparse_admissions(episode_raw, physio_cols_present)

    episode_imputed = knn_impute_physio(episode_filtered, physio_cols_present, n_neighbors=5)

    episode_final = add_reward(episode_imputed)

    print(
        f"Final episode: rows={episode_final.count()}, "
        f"cols={len(episode_final.columns)}"
    )

    split_and_save(episode_final)

    spark.stop()


if __name__ == "__main__":
    main()
