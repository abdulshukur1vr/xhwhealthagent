"""
tests/test_ai.py

Basic AI pipeline test for xhwhealthagent.

This test verifies:

1. SQLiteReader can load telemetry.
2. Feature extraction works.
3. A simple health-score predictor works.

This is intended as the first AI validation before introducing
machine learning models.
"""

from storage.sqlite_reader import SQLiteReader


def extract_features(record):
    """
    Convert a TelemetryRecord into a numerical feature vector.
    """

    return {
        "cpu": record.cpu.get("usage_percent", 0.0),
        "memory": record.memory.get("percent", 0.0),
        "disk_read_errors": record.disk.get("read_errors", 0),
        "disk_write_errors": record.disk.get("write_errors", 0),
        "network_errors_in": record.network.get("errors_in", 0),
        "network_errors_out": record.network.get("errors_out", 0),
    }


def health_score(features):
    """
    Very simple baseline health scoring.

    This is NOT machine learning.
    It simply verifies the AI pipeline.
    """

    score = 100

    if features["cpu"] > 90:
        score -= 20
    elif features["cpu"] > 75:
        score -= 10

    if features["memory"] > 90:
        score -= 20
    elif features["memory"] > 75:
        score -= 10

    score -= features["disk_read_errors"] * 10
    score -= features["disk_write_errors"] * 10

    score -= features["network_errors_in"] * 5
    score -= features["network_errors_out"] * 5

    score = max(score, 0)

    if score >= 90:
        risk = "LOW"
    elif score >= 70:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    return score, risk


def main():

    reader = SQLiteReader()

    records = reader.latest(10)

    print(f"\nLoaded {len(records)} telemetry records.\n")

    if not records:
        print("No telemetry available.")
        return

    for record in records:

        features = extract_features(record)

        score, risk = health_score(features)

        print("=" * 60)
        print(f"Timestamp : {record.timestamp}")
        print(f"Hostname  : {record.hostname}")
        print()

        print("Features")
        for k, v in features.items():
            print(f"  {k:20} {v}")

        print()
        print(f"Health Score : {score}")
        print(f"Risk         : {risk}")


if __name__ == "__main__":
    main()
