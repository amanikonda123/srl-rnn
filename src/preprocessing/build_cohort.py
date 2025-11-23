import os
import re
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.spark_utils import get_spark

RAW_DIR = "data/raw/mimic-iii-clinical-database-1.4"

OUT_DIR = "data/processed/cohort_24h_atc"

TOP_K_DX = 2000
TOP_K_MEDS = 180

AUX_ATC_MAP_PATH = "data/aux/ndc_to_atc3.csv"

# these are the CHARTEVENTS itemids for height/weights
HEIGHT_ITEMIDS = [226707, 920]
WEIGHT_ITEMIDS = [226512, 763, 3581]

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
        print("Loaded CHARTEVENTS for height/weight.")
    except Exception as e:
        print(f"WARNING: could not load CHARTEVENTS: {e}")
        chartevents = None

    try:
        atc_map = (
            spark.read
                 .option("header", "true")
                 .option("inferSchema", "true")
                 .csv(AUX_ATC_MAP_PATH)
        )
        atc_map = normalize_cols(atc_map)

        if "ndc" in prx.columns and "ndc" in atc_map.columns:
            prx = prx.join(atc_map.select("ndc", "atc3"), on="ndc", how="left")
            print("Joined PRESCRIPTIONS with NDC→ATC3 mapping.")
        else:
            print("WARNING: 'ndc' column missing in PRESCRIPTIONS or mapping; no ATC3 join.")
    except Exception as e:
        print(f"WARNING: could not load ATC3 mapping from {AUX_ATC_MAP_PATH}: {e}")

    return adm, pat, dx, prx, chartevents


def build_admission_base(adm, pat):
    # builds static features for every 24 hours of each admission
    base = (
        adm.select(
            "subject_id", "hadm_id", "admittime", "dischtime",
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
        "subject_id", "hadm_id", "admittime", "dischtime",
        "gender", "age", "religion", "language", "marital_status",
        "ethnicity", "in_hospital_death", "los_hours", "los_days"
    )

    static = (
        static.withColumn("day_index_array", F.expr("sequence(0, los_days - 1)"))
              .withColumn("day_index", F.explode("day_index_array"))
              .drop("day_index_array")
    )

    return static

def build_height_weight(static, chartevents):
    if chartevents is None:
        return None, None

    ce = (
        chartevents.select("subject_id", "hadm_id", "charttime", "itemid", "valuenum")
                   .filter(F.col("itemid").isin(HEIGHT_ITEMIDS + WEIGHT_ITEMIDS))
                   .filter(F.col("valuenum").isNotNull())
    )

    # take the avg height and weight per admission
    height = (
        ce.filter(F.col("itemid").isin(HEIGHT_ITEMIDS))
          .groupBy("subject_id", "hadm_id")
          .agg(F.avg("valuenum").alias("height_cm"))
    )

    admit_times = static.select("subject_id", "hadm_id", "admittime").dropDuplicates()

    weight_events = (
        ce.filter(F.col("itemid").isin(WEIGHT_ITEMIDS))
          .join(admit_times, ["subject_id", "hadm_id"], "inner")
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

    weight = (
        weight_events.groupBy("subject_id", "hadm_id", "day_index")
                     .agg(F.avg("valuenum").alias("weight_kg"))
    )

    return height, weight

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
    # try conversion to atc3 first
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

    # if the conversion failed or no atc3 column, use raw drugs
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

def build_episodes(static, dx_pivot, med_daily, height_df, weight_df):
    episode = static

    if dx_pivot is not None:
        episode = episode.join(dx_pivot, on=["subject_id", "hadm_id"], how="left")

    if med_daily is not None:
        episode = episode.join(med_daily, on=["subject_id", "hadm_id", "day_index"], how="left")

    if height_df is not None:
        episode = episode.join(height_df, on=["subject_id", "hadm_id"], how="left")

    if weight_df is not None:
        episode = episode.join(weight_df, on=["subject_id", "hadm_id", "day_index"], how="left")

    id_cols = {"subject_id", "hadm_id", "day_index", "admittime", "dischtime"}
    label_cols = {"in_hospital_death", "los_hours", "los_days"}

    numeric_cols = [
        f.name for f in episode.schema.fields
        if isinstance(f.dataType, (T.IntegerType, T.LongType, T.FloatType, T.DoubleType))
        and f.name not in id_cols
    ]

    if numeric_cols:
        means = episode.select([F.mean(c).alias(c) for c in numeric_cols]).collect()[0]
        fill_dict = {c: means[c] for c in numeric_cols if means[c] is not None}
        episode = episode.na.fill(fill_dict)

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

    print(f"Final episode: rows={episode.count()}, cols={len(episode.columns)}")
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

    train.write.mode("overwrite").parquet(f"{OUT_DIR}/train.parquet")
    val.write.mode("overwrite").parquet(f"{OUT_DIR}/val.parquet")
    test.write.mode("overwrite").parquet(f"{OUT_DIR}/test.parquet")

    print("Saved train/val/test to", OUT_DIR)

def main():
    spark = get_spark("srl_dtr_mimic_preprocessing")

    adm, pat, dx, prx, chartevents = load_tables(spark)

    static = build_admission_base(adm, pat)
    dx_pivot, _ = build_dx_features(dx)

    height_df, weight_df = build_height_weight(static, chartevents)

    prx_top, med_col, _ = build_medication_actions(prx)
    med_daily = build_medications_daily(prx_top, med_col, static)

    episode = build_episodes(static, dx_pivot, med_daily, height_df, weight_df)

    split_and_save(episode)

    spark.stop()


if __name__ == "__main__":
    main()
