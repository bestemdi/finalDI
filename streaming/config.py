import os

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9094")
TOPIC = os.getenv("KAFKA_TOPIC", "engine.cycles")
DLQ_TOPIC = os.getenv("KAFKA_DLQ_TOPIC", "engine.cycles.dlq")
GROUP_ID = os.getenv("KAFKA_GROUP_ID", "cycle-processors")
PARTITIONS = int(os.getenv("KAFKA_PARTITIONS", "3"))
API_URL = os.getenv("API_URL", "")
ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.94"))
