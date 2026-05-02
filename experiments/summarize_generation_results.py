import glob
import pandas as pd


def summarize_generation_results():
    files = glob.glob("results/static_rag_squad_generation_k*_limit*.csv")
    #files += glob.glob("results/carp_rag_v2_squad_generation_limit*.csv")
    #files += glob.glob("results/carp_rag_v3_budget_squad_generation_limit*.csv")
    files += glob.glob("results/carp_rag_v3_budget*_squad_generation_limit*.csv")

    if not files:
        raise FileNotFoundError("No generation result files found.")

    summaries = []

    for file in files:
        df = pd.read_csv(file)

        summaries.append({
            "file": file,
            "dataset": df["dataset"].iloc[0],
            "method": df["method"].iloc[0],
            "queries": len(df),
            "avg_k": df["k"].mean(),
            "avg_retrieval_latency_sec": df["retrieval_latency_sec"].mean(),
            "avg_generation_latency_sec": df["generation_latency_sec"].mean(),
            "avg_total_latency_sec": df["total_latency_sec"].mean(),
            "p95_total_latency_sec": df["total_latency_sec"].quantile(0.95),
            "p99_total_latency_sec": df["total_latency_sec"].quantile(0.99),
            "exact_match": df["exact_match"].mean(),
            "f1_score": df["f1_score"].mean(),
        })

    summary_df = pd.DataFrame(summaries)
    summary_df = summary_df.sort_values(["queries", "avg_k", "method"])

    output_path = "results/generation_summary_all.csv"
    summary_df.to_csv(output_path, index=False)

    print("\n=== RAG GENERATION SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\nSummary saved to: {output_path}")


if __name__ == "__main__":
    summarize_generation_results()