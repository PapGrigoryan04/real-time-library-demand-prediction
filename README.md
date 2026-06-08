# Real-Time Library Book Demand Prediction System

This project is a real-time machine learning pipeline for predicting the expected monthly demand of a library book.

## Main Pipeline

Web App -> Kafka -> Spark Structured Streaming -> Spark ML Model -> Kafka -> Web App

## Project Goal

The user enters book information on a web page. Flask sends the request to Kafka. Spark reads the request from Kafka, applies a trained machine learning model, predicts the expected monthly borrow count, and sends the result back to Kafka. The web application receives the result and displays it to the user.

## Technologies

- Python 3.11
- Flask
- Apache Kafka
- Docker
- Spark Structured Streaming
- Spark MLlib
- RandomForestRegressor
- HTML
- CSS

## Kafka Topics

- library-demand-requests
- library-demand-responses

## ML Model

The model predicts a numeric value, so this is a regression problem.

Input features:

- genre
- publication_year
- pages
- average_rating
- available_copies
- author_popularity

Target value:

- monthly_borrows

The Spark ML pipeline uses:

- StringIndexer
- OneHotEncoder
- VectorAssembler
- RandomForestRegressor

## How to Run

1. Open the project folder:

cd ~/Desktop/library_demand_project

2. Create and activate virtual environment:

python3.11 -m venv .venv
source .venv/bin/activate

3. Install dependencies:

pip install --upgrade pip
pip install -r requirements.txt

4. Start Kafka:

docker compose up -d

5. Create Kafka topics:

docker exec -it library-demand-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic library-demand-requests

docker exec -it library-demand-kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic library-demand-responses

6. Train the model:

python spark/train_model.py

7. Start Spark processor:

spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.6 spark/spark_processor.py

8. Open another Terminal and start Flask:

cd ~/Desktop/library_demand_project
source .venv/bin/activate
python app/app.py

9. Open the website:

http://127.0.0.1:5000

## Conclusion

The project demonstrates an end-to-end real-time machine learning pipeline using Web, Kafka, Spark Streaming, and ML prediction.
