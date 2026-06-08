import json
import time
import uuid
from pathlib import Path

from flask import Flask, render_template, request
from kafka import KafkaProducer, KafkaConsumer


BASE_DIR = Path(__file__).resolve().parent.parent

KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
REQUEST_TOPIC = "library-demand-requests"
RESPONSE_TOPIC = "library-demand-responses"

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "app" / "templates"),
    static_folder=str(BASE_DIR / "app" / "static")
)


def create_producer():
    return KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        key_serializer=lambda value: value.encode("utf-8") if value else None
    )


def create_response_consumer(request_id):
    return KafkaConsumer(
        RESPONSE_TOPIC,
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        group_id=f"library-demand-web-{request_id}",
        value_deserializer=lambda value: json.loads(value.decode("utf-8")),
        consumer_timeout_ms=1000
    )


def wait_for_response(consumer, request_id, timeout_seconds=20):
    start_time = time.time()

    try:
        while time.time() - start_time < timeout_seconds:
            records = consumer.poll(timeout_ms=1000)

            for _, messages in records.items():
                for message in messages:
                    data = message.value
                    if data.get("request_id") == request_id:
                        return data

        return {
            "request_id": request_id,
            "status": "timeout",
            "error": "No response received from Spark within the timeout."
        }

    finally:
        consumer.close()


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    submitted_data = None
    error = None

    if request.method == "POST":
        try:
            request_id = str(uuid.uuid4())

            submitted_data = {
                "request_id": request_id,
                "genre": request.form["genre"],
                "publication_year": int(request.form["publication_year"]),
                "pages": int(request.form["pages"]),
                "average_rating": float(request.form["average_rating"].replace(",", ".")),
                "available_copies": int(request.form["available_copies"]),
                "author_popularity": int(request.form["author_popularity"])
            }

            consumer = create_response_consumer(request_id)

            producer = create_producer()
            producer.send(
                REQUEST_TOPIC,
                key=request_id,
                value=submitted_data
            )
            producer.flush()
            producer.close()

            result = wait_for_response(consumer, request_id)

        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        result=result,
        submitted_data=submitted_data,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
