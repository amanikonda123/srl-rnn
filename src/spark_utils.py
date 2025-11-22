from pyspark.sql import SparkSession

def get_spark(app_name="mimic_preprocessing", memory="8g"):
    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
