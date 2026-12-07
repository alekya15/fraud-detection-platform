import json

import redis
import requests
from kafka import KafkaConsumer

TOPIC = "transactions"
API_URL = "http://localhost:8001/predict"

redis_client = redis.Redis(host="localhost", port=6379, decode_responses=True)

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
    card1 = txn.get("card1")

    # Increment and fetch this card's running transaction count from Redis
    txn_count_key = f"card1_txn_count:{card1}"
    txn_count = redis_client.incr(txn_count_key)
    txn["card1_txn_count"] = txn_count

    try:
        response = requests.post(API_URL, json={"fields": txn}, timeout=5)
        result = response.json()
        flag = "FRAUD" if result.get("is_fraud") else "ok"
        print(f"TransactionID={txn.get('TransactionID')} card1={card1} "
              f"txn_count={txn_count} prob={result.get('fraud_probability', 0):.4f} "
              f"[{flag}] (actual isFraud={txn.get('isFraud')})")
    except requests.exceptions.RequestException as e:
        print(f"API call failed for TransactionID={txn.get('TransactionID')}: {e}")