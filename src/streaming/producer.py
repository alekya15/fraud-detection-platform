import json
import time
import random
from pathlib import Path

import pandas as pd
from kafka import KafkaProducer

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TOPIC = "transactions"

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
)

def stream_transactions(sample_size=200, delay_range=(0.1, 0.5)):
    df = pd.read_csv(DATA_DIR / "train_transaction.csv", nrows=sample_size)

    for _, row in df.iterrows():
        txn = row.where(pd.notnull(row), None).to_dict()
        producer.send(TOPIC, value=txn)
        print(f"Sent TransactionID={txn.get('TransactionID')}, isFraud={txn.get('isFraud')}")
        time.sleep(random.uniform(*delay_range))

    producer.flush()
    print("Done streaming.")

if __name__ == "__main__":
    stream_transactions()