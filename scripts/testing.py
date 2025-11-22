from src.spark_utils import get_spark
from src.preprocessing.cohort_spark import build_cohort_pandas

spark = get_spark()
cohort_pd = build_cohort_pandas(spark)
print(cohort_pd.head())
print(len(cohort_pd))
spark.stop()
