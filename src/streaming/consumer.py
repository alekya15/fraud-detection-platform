import json
import requests
from kafka import KafkaConsumer

TOPIC = "transactions"
API_URL = "http://localhost:8001/predict"

consumer = KafkaConsumer(
    TOPIC,
    bootstrap_servers="localhost:9092",
    auto_offset_reset="earliest",
    value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    group_id="fraud-scorer",
)

print("Listening for transactions...")

for message in consumer:
    txn = message.value
    try:
        response = requests.post(API_URL, json={"fields": txn}, timeout=5)
        result = response.json()
        flag = "FRAUD" if result.get("is_fraud") else "ok"
        print(f"TransactionID={txn.get('TransactionID')} "
              f"prob={result.get('fraud_probability', 0):.4f} [{flag}] "
              f"(actual isFraud={txn.get('isFraud')})")
    except requests.exceptions.RequestException as e:
        print(f"API call failed for TransactionID={txn.get('TransactionID')}: {e}")