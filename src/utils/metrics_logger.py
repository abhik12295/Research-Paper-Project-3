import csv
from pathlib import Path
from datetime import datetime


class MetricsLogger:
    def __init__(self, output_path: str):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self.fieldnames = [
            "timestamp",
            "dataset",
            "method",
            "query_id",
            "k",
            "complexity",
            "retrieval_latency_sec",
            "generation_latency_sec",
            "total_latency_sec",
            "num_retrieved_chunks",
            "qa_confidence",
            "exact_match",
            "f1_score",
            "query_text",
            "generated_answer",
            "reference_answer",
        ]

        if not self.output_path.exists():
            with open(self.output_path, mode="w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, row: dict):
        row["timestamp"] = datetime.utcnow().isoformat()

        safe_row = {field: row.get(field, "") for field in self.fieldnames}

        with open(self.output_path, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.fieldnames)
            writer.writerow(safe_row)