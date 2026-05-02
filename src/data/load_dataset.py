from datasets import load_dataset


def load_squad_subset(limit: int = 100):
    dataset = load_dataset("squad", split=f"train[:{limit}]")

    records = []

    for row in dataset: 
        question = row.get("question", "")
        document = row.get("context", "")
        answers = row.get("answers", {}).get("text", [])

        if question and document:
            records.append({
                "question": question,
                "document": document,
                "answer": answers[0] if answers else ""
            })

    return records