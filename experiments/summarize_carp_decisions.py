import pandas as pd


def summarize_carp_decisions():
    file_path = "results/carp_rag_v2_squad_limit100.csv"
    df = pd.read_csv(file_path)

    print("\n=== CARP-RAG DECISION SUMMARY ===")

    decision_summary = (
        df.groupby(["complexity", "k"])
        .agg(
            query_count=("query_id", "count"),
            avg_latency_sec=("retrieval_latency_sec", "mean"),
            p95_latency_sec=("retrieval_latency_sec", lambda x: x.quantile(0.95)),
        )
        .reset_index()
        .sort_values(["complexity", "k"])
    )

    print(decision_summary.to_string(index=False))

    output_path = "results/carp_rag_v2_decision_summary.csv"
    decision_summary.to_csv(output_path, index=False)

    print(f"\nDecision summary saved to: {output_path}")


if __name__ == "__main__":
    summarize_carp_decisions()