import glob
import pandas as pd


def summarize_results():
    files = glob.glob("results/static_rag_squad_k*_limit*.csv")
    files += glob.glob("results/carp_rag_v1_squad_limit*.csv")
    files += glob.glob("results/carp_rag_v2_squad_limit*.csv")

    if not files:
        raise FileNotFoundError("No result CSV files found.")

    summaries = []

    for file in files:
        df = pd.read_csv(file)

        summaries.append({
            "file": file,
            "dataset": df["dataset"].iloc[0],
            "method": df["method"].iloc[0],
            "queries": len(df),
            "avg_k": df["k"].mean(),
            "min_k": df["k"].min(),
            "max_k": df["k"].max(),
            "avg_latency_sec": df["retrieval_latency_sec"].mean(),
            "min_latency_sec": df["retrieval_latency_sec"].min(),
            "max_latency_sec": df["retrieval_latency_sec"].max(),
            "p50_latency_sec": df["retrieval_latency_sec"].quantile(0.50),
            "p95_latency_sec": df["retrieval_latency_sec"].quantile(0.95),
            "p99_latency_sec": df["retrieval_latency_sec"].quantile(0.99),
        })

    summary_df = pd.DataFrame(summaries)
    summary_df = summary_df.sort_values(["queries", "avg_k", "method"])

    output_path = "results/rag_summary_all.csv"
    summary_df.to_csv(output_path, index=False)

    print("\n=== RAG PERFORMANCE SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\nSummary saved to: {output_path}")


if __name__ == "__main__":
    summarize_results()