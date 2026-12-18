from .config import BOOTSTRAP, TOPIC, DLQ_TOPIC, PARTITIONS


def ensure_topics(bootstrap=BOOTSTRAP, topics=None):
    from confluent_kafka.admin import AdminClient, NewTopic
    admin = AdminClient({"bootstrap.servers": bootstrap})
    topics = topics or [TOPIC, DLQ_TOPIC]
    existing = set(admin.list_topics(timeout=15).topics)
    new = [NewTopic(t, num_partitions=PARTITIONS, replication_factor=1) for t in topics if t not in existing]
    if not new:
        return
    for t, f in admin.create_topics(new).items():
        f.result()
        print("created topic", t)
