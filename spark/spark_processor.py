import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, to_json, struct, lit, round as spark_round
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from pyspark.ml import PipelineModel


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "library_demand_model")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "spark", "checkpoints", "library_demand_stream")

KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
REQUEST_TOPIC = "library-demand-requests"
RESPONSE_TOPIC = "library-demand-responses"


def main():
    spark = (
        SparkSession.builder
        .appName("LibraryDemandSparkStreamingProcessor")
        .master("local[*]")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    print("Loading ML model from:", MODEL_PATH)
    model = PipelineModel.load(MODEL_PATH)

    request_schema = StructType([
        StructField("request_id", StringType(), False),
        StructField("genre", StringType(), False),
        StructField("publication_year", IntegerType(), False),
        StructField("pages", IntegerType(), False),
        StructField("average_rating", DoubleType(), False),
        StructField("available_copies", IntegerType(), False),
        StructField("author_popularity", IntegerType(), False),
    ])

    kafka_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", REQUEST_TOPIC)
        .option("startingOffsets", "latest")
        .load()
    )

    parsed_requests = (
        kafka_stream
        .select(from_json(col("value").cast("string"), request_schema).alias("data"))
        .select("data.*")
    )

    predictions = model.transform(parsed_requests)

    responses = predictions.select(
        col("request_id").cast("string").alias("key"),
        to_json(
            struct(
                col("request_id"),
                col("genre"),
                col("publication_year"),
                col("pages"),
                col("average_rating"),
                col("available_copies"),
                col("author_popularity"),
                spark_round(col("prediction"), 0).cast("integer").alias("predicted_monthly_borrows"),
                lit("success").alias("status")
            )
        ).alias("value")
    )

    query = (
        responses.writeStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("topic", RESPONSE_TOPIC)
        .option("checkpointLocation", CHECKPOINT_PATH)
        .outputMode("append")
        .start()
    )

    print("Spark processor is running.")
    print(f"Reading from Kafka topic: {REQUEST_TOPIC}")
    print(f"Writing to Kafka topic: {RESPONSE_TOPIC}")

    query.awaitTermination()


if __name__ == "__main__":
    main()
