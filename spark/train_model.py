import os
import random
import shutil

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "library_demand.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "library_demand_model")


def generate_dataset():
    random.seed(42)

    genres = [
        ("Fiction", 1.10),
        ("Science", 1.00),
        ("History", 0.82),
        ("Technology", 1.35),
        ("Medicine", 1.20),
        ("Business", 1.15),
        ("Psychology", 1.05),
        ("Art", 0.72),
    ]

    rows = []

    for _ in range(420):
        genre, genre_factor = random.choice(genres)
        publication_year = random.randint(1980, 2026)
        pages = random.randint(80, 950)
        average_rating = round(random.uniform(2.5, 5.0), 1)
        available_copies = random.randint(1, 25)
        author_popularity = random.randint(5, 100)

        age = 2026 - publication_year

        demand = 18
        demand *= genre_factor
        demand += average_rating * 8
        demand += author_popularity * 0.35
        demand += available_copies * 0.9
        demand -= age * 0.32
        demand -= max(pages - 450, 0) * 0.025
        demand += random.uniform(-7, 7)

        if demand < 2:
            demand = random.uniform(2, 6)

        rows.append((
            genre,
            publication_year,
            pages,
            float(average_rating),
            available_copies,
            author_popularity,
            float(round(demand, 2))
        ))

    return rows


def main():
    spark = (
        SparkSession.builder
        .appName("LibraryDemandModelTraining")
        .master("local[*]")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "model"), exist_ok=True)

    rows = generate_dataset()

    schema = StructType([
        StructField("genre", StringType(), False),
        StructField("publication_year", IntegerType(), False),
        StructField("pages", IntegerType(), False),
        StructField("average_rating", DoubleType(), False),
        StructField("available_copies", IntegerType(), False),
        StructField("author_popularity", IntegerType(), False),
        StructField("monthly_borrows", DoubleType(), False),
    ])

    df = spark.createDataFrame(rows, schema=schema)

    pandas_df = df.toPandas()
    pandas_df.to_csv(DATA_PATH, index=False)

    genre_indexer = StringIndexer(
        inputCol="genre",
        outputCol="genre_index",
        handleInvalid="keep"
    )

    encoder = OneHotEncoder(
        inputCols=["genre_index"],
        outputCols=["genre_vec"],
        handleInvalid="keep"
    )

    assembler = VectorAssembler(
        inputCols=[
            "genre_vec",
            "publication_year",
            "pages",
            "average_rating",
            "available_copies",
            "author_popularity"
        ],
        outputCol="features"
    )

    regressor = RandomForestRegressor(
        featuresCol="features",
        labelCol="monthly_borrows",
        predictionCol="prediction",
        numTrees=60,
        maxDepth=8,
        seed=42
    )

    pipeline = Pipeline(stages=[
        genre_indexer,
        encoder,
        assembler,
        regressor
    ])

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    model = pipeline.fit(train_df)

    predictions = model.transform(test_df)
    predictions.select(
        "genre",
        "publication_year",
        "pages",
        "average_rating",
        "available_copies",
        "author_popularity",
        "monthly_borrows",
        "prediction"
    ).show(10, truncate=False)

    if os.path.exists(MODEL_PATH):
        shutil.rmtree(MODEL_PATH)

    model.save(MODEL_PATH)

    print("\nMODEL TRAINING FINISHED")
    print(f"Dataset saved to: {DATA_PATH}")
    print(f"Model saved to: {MODEL_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()
