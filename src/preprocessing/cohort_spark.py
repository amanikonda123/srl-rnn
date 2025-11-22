from pyspark.sql import functions as F
from pyspark.sql.window import Window

from .. import config


def build_cohort_spark(spark):
    """
    Build base cohort using Spark:
      - Join PATIENTS, ADMISSIONS, ICUSTAYS
      - Compute age
      - Filter adults (>=18)
      - Keep first ICU stay per admission
    Returns a Spark DataFrame.
    """
    patients = spark.read.csv(config.PATH_PATIENTS, header=True, inferSchema=True)
    admissions = spark.read.csv(config.PATH_ADMISSIONS, header=True, inferSchema=True)
    icu = spark.read.csv(config.PATH_ICUSTAYS, header=True, inferSchema=True)

    df = (
        icu.join(admissions, ["SUBJECT_ID", "HADM_ID"])
           .join(patients, ["SUBJECT_ID"])
    )

    # Cast timestamps
    df = df.withColumn("ADMITTIME", F.to_timestamp("ADMITTIME")) \
           .withColumn("DOB", F.to_timestamp("DOB")) \
           .withColumn("INTIME", F.to_timestamp("INTIME")) \
           .withColumn("OUTTIME", F.to_timestamp("OUTTIME"))

    # Age in years
    df = df.withColumn(
        "age",
        F.round(F.months_between("ADMITTIME", "DOB") / 12.0, 2)
    )

    # Adult patients
    df = df.filter(F.col("age") >= config.MIN_AGE_YEARS)

    # Choose first ICU stay per admission
    w = Window.partitionBy("SUBJECT_ID", "HADM_ID").orderBy("INTIME")
    df = df.withColumn("rn", F.row_number().over(w)) \
           .filter(F.col("rn") == 1) \
           .drop("rn")

    # Keep relevant columns
    df = df.select(
        "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID",
        "INTIME", "OUTTIME",
        "age",
        "GENDER", "RELIGION", "LANGUAGE", "MARITAL_STATUS", "ETHNICITY",
        "HOSPITAL_EXPIRE_FLAG",
    )

    return df


# def build_cohort_pandas(spark):
#     """
#     Convenience: build cohort in Spark, then return as Pandas DataFrame.
#     """
#     cohort_sdf = build_cohort_spark(spark)
#     return cohort_sdf.toPandas()
