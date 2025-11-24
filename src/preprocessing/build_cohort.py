import os
import re
import math
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window
from pyspark.sql import SparkSession

RAW_DIR = "data/raw/MIMIC -III (10000 patients)"
OUT_DIR = "data/processed/cohort_24h_srl_rnn_new2"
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
    base10k = os.path.join(RAW_DIR, table_name)
    sorted10k = os.path.join(base10k, f"{table_name}_sorted.csv")
    random10k = os.path.join(base10k, f"{table_name}_random.csv")

    csv_path = os.path.join(RAW_DIR, f"{table_name}.csv")
    gz_path = os.path.join(RAW_DIR, f"{table_name}.csv.gz")

    if os.path.exists(sorted10k):
        path = sorted10k
    elif os.path.exists(random10k):
        path = random10k
    elif os.path.exists(csv_path):
        path = csv_path
    elif os.path.exists(gz_path):
        path = gz_path
    else:
        raise FileNotFoundError(f"Could not find {table_name} in {RAW_DIR}")

    print(f"-> Loading {table_name} from: {path}")
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    return normalize_cols(df)

def load_tables(spark):
    print("--- Starting Data Table Loading ---")
    adm = read_table(spark, "ADMISSIONS")
    for col in ["admittime", "dischtime", "deathtime"]:
        if col.lower() in adm.columns:
            adm = adm.withColumn(col.lower(), F.to_timestamp(col.lower()))

    pat = read_table(spark, "PATIENTS")
    if "dob" in pat.columns:
        pat = pat.withColumn("dob", F.to_timestamp("dob"))

    dx = read_table(spark, "DIAGNOSES_ICD")

    prx = read_table(spark, "PRESCRIPTIONS")
    if "startdate" in prx.columns:
        prx = prx.withColumn("startdate", F.to_timestamp("startdate"))
    if "enddate" in prx.columns:
        prx = prx.withColumn("enddate", F.to_timestamp("enddate"))

    # in case these tables are missing in the 10k subset
    try:
        chartevents = read_table(spark, "CHARTEVENTS")
    except FileNotFoundError:
        chartevents = None

    try:
        outputevents = read_table(spark, "OUTPUTEVENTS")
    except FileNotFoundError:
        outputevents = None

    try:
        d_items = read_table(spark, "D_ITEMS")
    except FileNotFoundError:
        d_items = None

    # try to join ATC3 mapping
    try:
        atc_map = (
            spark.read.option("header", "true")
            .option("inferSchema", "true")
            .csv(AUX_ATC_MAP_PATH)
        )
        atc_map = normalize_cols(atc_map)
        if "ndc" in prx.columns and "ndc" in atc_map.columns:
            prx = prx.join(atc_map.select("ndc", "atc3"), on="ndc", how="left")
            print("-> Joined PRESCRIPTIONS with ATC3 mapping.")
    except Exception as e:
        print(f"WARNING: No ATC3 mapping found at {AUX_ATC_MAP_PATH}: {e}")

    print("--- Finished Data Table Loading ---")
    return adm, pat, dx, prx, chartevents, outputevents, d_items


def build_admission_base(adm, pat):
    print("--- Starting Admission Base & Timeline Building ---")
    base = (
        adm.select(
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "hospital_expire_flag",
            "deathtime",
            "religion", 
            "language", 
            "marital_status", 
            "ethnicity", 
        )
        .join(pat.select("subject_id", "gender", "dob"), on="subject_id", how="inner")
    )

    base = base.withColumn("age", F.floor(F.months_between("admittime", "dob") / 12.0))
    base = base.filter(F.col("age") >= 18)

    if "hospital_expire_flag" in base.columns:
        base = base.withColumn(
            "in_hospital_death", F.col("hospital_expire_flag").cast("int")
        )
    else:
        base = base.withColumn(
            "in_hospital_death",
            F.when(F.col("deathtime").isNotNull(), 1).otherwise(0),
        )

    base = (
        base.withColumn(
            "los_hours",
            (F.unix_timestamp("dischtime") - F.unix_timestamp("admittime")) / 3600.0,
        )
        .withColumn(
            "los_days", F.greatest(F.lit(1), F.ceil(F.col("los_hours") / 24.0))
        )
    )

    static = (
        base.withColumn("day_index_array", F.expr("sequence(0, los_days - 1)"))
        .withColumn("day_index", F.explode("day_index_array"))
        .drop("day_index_array")
    )

    print(f"-> Base timeline built: {static.count()} daily records.")
    print("--- Finished Admission Base & Timeline Building ---")
    return static

def build_height_weight(static, chartevents, d_items):
    print("--- Starting Height/Weight Extraction ---")
    if chartevents is None:
        print("-> CHARTEVENTS not available. Skipping H/W.")
        return None, None

    ce = chartevents
    if d_items is not None:
        d_sub = d_items.select(
            "itemid",
            F.lower("label").alias("label_lc"),
            F.lower("unitname").alias("unit"),
        )
        ce = ce.join(d_sub, on="itemid", how="left")
    else:
        ce = ce.withColumn("label_lc", F.lit(None)).withColumn("unit", F.lit(None))

    ce = ce.filter(F.col("valuenum").isNotNull())

    admit_times = static.select("subject_id", "hadm_id", "admittime").dropDuplicates()
    ce_hw = (
        ce.join(admit_times, ["subject_id", "hadm_id"], "inner")
        .withColumn(
            "hours_from_admit",
            (F.unix_timestamp("charttime") - F.unix_timestamp("admittime")) / 3600.0,
        )
        .withColumn("day_index", F.floor(F.col("hours_from_admit") / 24.0).cast("int"))
        .filter(F.col("hours_from_admit") >= 0)
    )

    height_df = (
        ce_hw.filter(
            (F.col("itemid").isin(HEIGHT_ITEMIDS))
            | (F.col("label_lc").like("%height%"))
        )
        .withColumn(
            "height_cm_val",
            F.when(
                (F.col("valuenum") > 2)
                & (F.col("valuenum") < 100)
                & (F.col("unit").like("%in%") | F.col("itemid").isin([920])),
                F.col("valuenum") * 2.54,
            )
            .when(F.col("valuenum") >= 100, F.col("valuenum"))
            .otherwise(None),
        )
        .groupBy("subject_id", "hadm_id")
        .agg(F.avg("height_cm_val").alias("height_cm"))
    )

    weight_df = (
        ce_hw.filter(
            (F.col("itemid").isin(WEIGHT_ITEMIDS))
            | (F.col("label_lc").like("%weight%"))
        )
        .withColumn(
            "weight_kg_val",
            F.when(F.col("valuenum") > 250, F.col("valuenum") * 0.453592)
            .when(
                (F.col("valuenum") > 1) & (F.col("valuenum") <= 250),
                F.col("valuenum"),
            )
            .otherwise(None),
        )
        .groupBy("subject_id", "hadm_id", "day_index")
        .agg(F.avg("weight_kg_val").alias("weight_kg"))
    )

    print(f"-> Extracted height for {height_df.count()} admissions.")
    print(f"-> Extracted weight for {weight_df.count()} daily records.")
    print("--- Finished Height/Weight Extraction ---")
    return height_df, weight_df

def build_dx_features(dx):
    print("--- Starting DX Feature Extraction ---")
    code_col = "icd9_code" if "icd9_code" in dx.columns else "icd_code"
    dx = dx.filter(F.col(code_col).isNotNull())

    top_dx = [
        r[code_col]
        for r in dx.groupBy(code_col)
        .count()
        .orderBy(F.desc("count"))
        .limit(TOP_K_DX)
        .coalesce(1)
        .collect()
    ]

    dx_pivot = (
        dx.filter(F.col(code_col).isin(top_dx))
        .withColumn("value", F.lit(1.0))
        .groupBy("subject_id", "hadm_id")
        .pivot(code_col, top_dx)
        .agg(F.max("value"))
        .na.fill(0.0)
    )

    dx_pivot = dx_pivot.toDF(*sanitize_columns_unique(dx_pivot.columns))
    print(
        f"-> DX features pivoted: {len(dx_pivot.columns) - 2} columns (Top {TOP_K_DX})."
    )
    print("--- Finished DX Feature Extraction ---")
    return dx_pivot, top_dx

def build_medication_actions(prx):
    if "atc3" in prx.columns and prx.filter(F.col("atc3").isNotNull()).count() > 0:
        target_col = "atc3"
        print("-> Using ATC3 codes for medications.")
    else:
        target_col = "drug" if "drug" in prx.columns else "drug_name"
        print("-> Using raw Drug Names for medications (ATC3 missing).")

    prx = prx.filter(F.col(target_col).isNotNull())
    
    top_meds = [
        r[target_col]
        for r in prx.groupBy(target_col)
        .count()
        .orderBy(F.desc("count"))
        .limit(TOP_K_MEDS)
        .coalesce(1)
        .collect()
    ]
    print(f"-> Identified Top {TOP_K_MEDS} medication actions.")

    return prx.filter(F.col(target_col).isin(top_meds)), target_col, top_meds

def build_medications_daily(prx_top, med_col, static):
    print("--- Starting Medication Daily Projection ---")
    prx_dates = prx_top.join(
        static.select("subject_id", "hadm_id", "admittime", "dischtime").dropDuplicates(),
        on=["subject_id", "hadm_id"],
    )

    prx_dates = prx_dates.withColumn(
        "start_day_index",
        F.floor(
            (F.unix_timestamp("startdate") - F.unix_timestamp("admittime")) / 86400.0
        ).cast("int"),
    )

    prx_dates = prx_dates.withColumn(
        "end_time", F.coalesce(F.col("enddate"), F.col("dischtime"))
    )
    prx_dates = prx_dates.withColumn(
        "end_day_index",
        F.floor(
            (F.unix_timestamp("end_time") - F.unix_timestamp("admittime")) / 86400.0
        ).cast("int"),
    )

    # need to go through the start and end day indices
    prx_dates = prx_dates.filter(
        (F.col("start_day_index") >= 0)
        & (F.col("end_day_index") >= F.col("start_day_index"))
    )

    prx_projected = (
        prx_dates.withColumn(
            "day_index",
            F.explode(F.sequence("start_day_index", F.col("end_day_index"))),
        )
        .select("subject_id", "hadm_id", "day_index", med_col)
        .dropDuplicates()
    )

    med_daily = (
        prx_projected.withColumn("value", F.lit(1.0))
        .groupBy("subject_id", "hadm_id", "day_index")
        .pivot(med_col)
        .agg(F.max("value"))
        .na.fill(0.0)
    )

    med_daily = med_daily.toDF(*sanitize_columns_unique(med_daily.columns))
    print(f"-> Medication daily matrix built: {med_daily.count()} daily records.")
    print("--- Finished Medication Daily Projection ---")
    return med_daily

def build_physio_daily(static, chartevents, outputevents, d_items):
    print("--- Starting Physiological Feature Extraction ---")
    if chartevents is None and outputevents is None:
        print("-> CHARTEVENTS and OUTPUTEVENTS not available. Skipping Physio.")
        return None, []

    admit_times = static.select("subject_id", "hadm_id", "admittime").dropDuplicates()

    if chartevents is not None:
        ce = chartevents
        if d_items is not None:
            d_sub = d_items.select(
                "itemid",
                F.lower("label").alias("label_lc"),
                F.lower("unitname").alias("unit"),
            )
            ce = ce.join(d_sub, on="itemid", how="left")
        else:
            ce = ce.withColumn("label_lc", F.lit(None)).withColumn("unit", F.lit(None))

        ce = ce.filter(F.col("valuenum").isNotNull())

        ce = (
            ce.withColumn(
                "valuenum_std",
                F.when(
                    (F.col("label_lc").like("%temp%") | F.col("itemid").isin(TEMP_ITEMIDS))
                    & (F.col("valuenum") > 70)
                    & (F.col("valuenum") < 113),
                    (F.col("valuenum") - 32) * 5 / 9,
                ).otherwise(F.col("valuenum")),
            )
            .withColumn("valuenum", F.col("valuenum_std"))
        )

        ce = (
            ce.withColumn(
                "physio_var",
                F.when(
                    F.col("label_lc").like("%systolic%bp%")
                    | F.col("label_lc").like("%systolic blood pressure%"),
                    "sysbp",
                )
                .when(
                    F.col("label_lc").like("%diastolic%bp%")
                    | F.col("label_lc").like("%diastolic blood pressure%"),
                    "diasbp",
                )
                .when(F.col("label_lc").like("%heart rate%"), "heart_rate")
                .when(F.col("label_lc").like("%respiratory rate%"), "resp_rate")
                .when(
                    F.col("label_lc").like("%spo2%")
                    | F.col("label_lc").like("%o2 saturation%"),
                    "spo2",
                )
                .when(F.col("label_lc").like("%temperature%"), "temperature")
                .when(
                    F.col("label_lc").like("%fio2%")
                    | F.col("label_lc").like("%fraction inspired oxygen%"),
                    "fio2",
                )
                .when(F.col("label_lc").like("%glucose%"), "glucose")
                .when(F.col("label_lc").rlike("ph( |$)"), "ph")
                .when(F.col("label_lc").like("%glasgow coma%"), "gcs")
                .otherwise(None),
            )
            .filter(F.col("physio_var").isNotNull())
        )

        ce_daily = (
            ce.join(admit_times, ["subject_id", "hadm_id"])
            .withColumn(
                "day_index",
                F.floor(
                    (F.unix_timestamp("charttime") - F.unix_timestamp("admittime"))
                    / 86400.0
                ).cast("int"),
            )
            .filter(F.col("day_index") >= 0)
            .groupBy("subject_id", "hadm_id", "day_index", "physio_var")
            .agg(F.avg("valuenum").alias("value"))
            .groupBy("subject_id", "hadm_id", "day_index")
            .pivot("physio_var")
            .agg(F.first("value"))
        )
    else:
        ce_daily = None

    # there's one mismatch here between outputevents and d_items
    if outputevents is not None:
        oe = outputevents.filter(F.col("value").isNotNull())
        
        if d_items is not None:
            d_sub = d_items.select("itemid", F.lower("label").alias("label_lc"))
            oe = oe.join(d_sub, on="itemid", how="left")
        else:
            oe = oe.withColumn("label_lc", F.lit(None)) 

        oe_daily = (
            oe.filter(F.col("label_lc").like("%urine%"))
            .join(admit_times, ["subject_id", "hadm_id"])
            .withColumn(
                "day_index",
                F.floor(
                    (F.unix_timestamp("charttime") - F.unix_timestamp("admittime"))
                    / 86400.0
                ).cast("int"),
            )
            .filter(F.col("day_index") >= 0)
            .groupBy("subject_id", "hadm_id", "day_index")
            .agg(F.sum("value").alias("urine_output"))
        )
    else:
        oe_daily = None

    if ce_daily is not None and oe_daily is not None:
        daily = ce_daily.join(
            oe_daily, ["subject_id", "hadm_id", "day_index"], "outer"
        )
    elif ce_daily is not None:
        daily = ce_daily
    elif oe_daily is not None:
        daily = oe_daily
    else:
        return None, []

    daily = daily.toDF(*sanitize_columns_unique(daily.columns))
    print(
        f"-> Physio daily matrix built: {daily.count()} daily records, {len(daily.columns) - 3} columns."
    )
    print("--- Finished Physiological Feature Extraction ---")
    return daily, [
        c for c in daily.columns if c not in ["subject_id", "hadm_id", "day_index"]
    ]


def build_episode_raw(static, dx, meds, height, weight, physio):
    print("--- Starting Episode Raw Join ---")
    ep = static
    if dx is not None:
        ep = ep.join(dx, ["subject_id", "hadm_id"], "left")
    if meds is not None:
        ep = ep.join(meds, ["subject_id", "hadm_id", "day_index"], "left")
    if physio is not None:
        ep = ep.join(physio, ["subject_id", "hadm_id", "day_index"], "left")
    if height is not None:
        ep = ep.join(height, ["subject_id", "hadm_id"], "left")
    if weight is not None:
        ep = ep.join(weight, ["subject_id", "hadm_id", "day_index"], "left")

    ignore_cols = ["age", "los_hours", "los_days", "height_cm", "weight_kg"] + PHYSIO_VARS
    fill_cols = [
        c.name
        for c in ep.schema.fields
        if isinstance(c.dataType, (T.DoubleType, T.IntegerType))
        and c.name not in ignore_cols
    ]
    if fill_cols:
        ep = ep.na.fill(0.0, subset=fill_cols)

    print(f"-> Raw episode data joined: {ep.count()} records.")
    print("--- Finished Episode Raw Join ---")
    return ep


def distributed_impute_physio(episode, physio_cols):
    physio_cols = [c for c in physio_cols if c in episode.columns]
    if not physio_cols:
        print("No physio columns for imputation; skipping.")
        return episode

    window_spec = Window.partitionBy("subject_id", "hadm_id").orderBy("day_index")

    for col in physio_cols:
        episode = episode.withColumn(
            col,
            F.last(F.col(col), ignorenulls=True).over(
                window_spec.rowsBetween(Window.unboundedPreceding, 0)
            ),
        )

    reversed_window = Window.partitionBy("subject_id", "hadm_id").orderBy(
        F.desc("day_index")
    )
    for col in physio_cols:
        episode = episode.withColumn(
            col,
            F.first(F.col(col), ignorenulls=True).over(
                reversed_window.rowsBetween(Window.unboundedPreceding, 0)
            ),
        )

    print("Applied distributed LOCF/NOCB imputation to physio variables.")

    mean_values = episode.agg(
        *[F.mean(F.col(col)).alias(f"mean_{col}") for col in physio_cols]
    ).collect()[0].asDict()

    fill_dict = {col: mean_values[f"mean_{col}"] for col in physio_cols if mean_values[f"mean_{col}"] is not None}

    episode_imputed = episode.na.fill(fill_dict, subset=physio_cols)

    print("Filled remaining physio variables with global mean.")
    return episode_imputed


def add_reward(episode):
    print("--- Starting Reward Signal Calculation ---")
    episode = episode.withColumn(
        "is_terminal",
        F.when(F.col("day_index") == F.col("los_days") - 1, 1).otherwise(0),
    )
    episode = episode.withColumn(
        "reward",
        F.when(
            F.col("is_terminal") == 1,
            F.when(F.col("in_hospital_death") == 1, -15.0).otherwise(15.0),
        ).otherwise(0.0),
    )
    print("--- Finished Reward Signal Calculation ---")
    return episode


def split_and_save(episode):
    print("--- Starting Final Split and Save ---")
    keys = episode.select("subject_id", "hadm_id").distinct().withColumn(
        "rand", F.rand(seed=42)
    )
    train_ids = keys.filter(F.col("rand") < 0.8)
    val_ids = keys.filter((F.col("rand") >= 0.8) & (F.col("rand") < 0.9))
    test_ids = keys.filter(F.col("rand") >= 0.9)

    train = episode.join(train_ids.select("subject_id", "hadm_id"), ["subject_id", "hadm_id"], "inner")
    val = episode.join(val_ids.select("subject_id", "hadm_id"), ["subject_id", "hadm_id"], "inner")
    test = episode.join(test_ids.select("subject_id", "hadm_id"), ["subject_id", "hadm_id"], "inner")

    # Force even distribution before writing
    TARGET_PARTITIONS = 150

    train = train.repartition(TARGET_PARTITIONS)
    val = val.repartition(TARGET_PARTITIONS)
    test = test.repartition(TARGET_PARTITIONS)

    os.makedirs(OUT_DIR, exist_ok=True)

    train.write.mode("overwrite").parquet(f"{OUT_DIR}/train.parquet")
    val.write.mode("overwrite").parquet(f"{OUT_DIR}/val.parquet")
    test.write.mode("overwrite").parquet(f"{OUT_DIR}/test.parquet")

    print(f"✅ Complete. Output saved to {OUT_DIR}")
    print("--- Finished Final Split and Save ---")


def main():
    SPARK_SCRATCH_DIR = "/tmp/spark-scratch"
    os.makedirs(SPARK_SCRATCH_DIR, exist_ok=True)
    
    # all this is to ensure that Spark doesn't run out of memory
    spark = (
        SparkSession.builder.appName("srl_rnn_preprocessing")
        .config("spark.sql.parquet.int96RebaseModeInWrite", "LEGACY")
        .config("spark.local.dir", SPARK_SCRATCH_DIR)
        .config("spark.driver.memory", "8g")
        .config("spark.executor.memory", "8g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.executor.cores", "4")
        .config("spark.default.parallelism", "150")
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")
        .config("spark.memory.storageFraction", "0.1")
        .config("spark.memory.fraction", "0.95")
        .config("spark.shuffle.spill.enabled", "true")
        .config("spark.memory.offHeap.enabled", "true")
        .config("spark.memory.offHeap.size", "3g") 
        .getOrCreate()
    )

    adm, pat, dx, prx, chart, output, d_items = load_tables(spark)

    static = build_admission_base(adm, pat)
    dx_piv, _ = build_dx_features(dx)
    prx_top, med_col, _ = build_medication_actions(prx)
    med_daily = build_medications_daily(prx_top, med_col, static)
    height, weight = build_height_weight(static, chart, d_items)
    physio, physio_cols = build_physio_daily(static, chart, output, d_items)

    raw = build_episode_raw(static, dx_piv, med_daily, height, weight, physio)

    print("--- Starting Quality Filtering ---")
    if not physio_cols:
        print("Skipping quality filtering because no physiological data was found.")
        filtered = raw
    else:
        obs_counts = raw.groupBy("subject_id", "hadm_id").agg(
            *[
                F.max(F.col(c).isNotNull().cast("int")).alias(c)
                for c in physio_cols
            ]
        )
        valid_ids = (
            obs_counts.withColumn(
                "missing", sum([1 - F.col(c) for c in physio_cols])
            )
            .filter(F.col("missing") <= 10)
            .select("subject_id", "hadm_id")
        )
        filtered = raw.join(valid_ids, ["subject_id", "hadm_id"], "inner")
        print(f"-> {valid_ids.count()} admissions retained after filtering.")
    print("--- Finished Quality Filtering ---")

    final = distributed_impute_physio(filtered, physio_cols)
    final = add_reward(final)

    split_and_save(final)
    spark.stop()


if __name__ == "__main__":
    main()