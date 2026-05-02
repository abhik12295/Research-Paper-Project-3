from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


RESULTS_PATH = Path("results/generation_summary_all.csv")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_budget_results():
    df = pd.read_csv(RESULTS_PATH)

    budget_df = df[df["method"].str.contains("CARP-RAG-v3-Budget-", na=False)].copy()

    budget_df["budget"] = (
        budget_df["method"]
        .str.extract(r"Budget-(\d+\.\d+)")[0]
        .astype(float)
    )

    budget_df = budget_df.sort_values("budget")
    return budget_df


def format_plot(title, xlabel, ylabel, df):
    plt.title(title, fontsize=14)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(df["budget"])
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def save_latency_vs_budget(df):
    plt.figure(figsize=(7, 5))
    plt.plot(df["budget"], df["avg_total_latency_sec"], marker="o", markersize=7)

    format_plot(
        "CARP-RAG Latency Under Different Budgets",
        "Latency Budget (seconds)",
        "Average Total Latency (seconds)",
        df,
    )

    plt.savefig(FIG_DIR / "latency_vs_budget.png", dpi=300)
    plt.savefig(FIG_DIR / "latency_vs_budget.pdf")
    plt.close()


def save_avg_k_vs_budget(df):
    plt.figure(figsize=(7, 5))
    plt.plot(df["budget"], df["avg_k"], marker="o", markersize=7)

    format_plot(
        "Retrieval Depth Adaptation Under Latency Budgets",
        "Latency Budget (seconds)",
        "Average Retrieval Depth (avg k)",
        df,
    )

    plt.savefig(FIG_DIR / "avg_k_vs_budget.png", dpi=300)
    plt.savefig(FIG_DIR / "avg_k_vs_budget.pdf")
    plt.close()


def save_f1_vs_budget(df):
    plt.figure(figsize=(7, 5))
    plt.plot(df["budget"], df["f1_score"], marker="o", markersize=7)

    format_plot(
        "Answer Quality Under Latency Budgets",
        "Latency Budget (seconds)",
        "F1 Score",
        df,
    )

    plt.savefig(FIG_DIR / "f1_vs_budget.png", dpi=300)
    plt.savefig(FIG_DIR / "f1_vs_budget.pdf")
    plt.close()


def save_pareto_latency_f1(df):
    plt.figure(figsize=(7, 5))
    plt.scatter(df["avg_total_latency_sec"], df["f1_score"], s=90)

    for _, row in df.iterrows():
        plt.annotate(
            f"B={row['budget']:.3f}, k={row['avg_k']:.2f}",
            (row["avg_total_latency_sec"], row["f1_score"]),
            textcoords="offset points",
            xytext=(8, -14),
            fontsize=9,
        )

    y_min = df["f1_score"].min()
    y_max = df["f1_score"].max()
    y_pad = (y_max - y_min) * 0.25 if y_max > y_min else 0.001
    plt.ylim(y_min - y_pad, y_max + y_pad)

    plt.title("Latency–Quality Tradeoff for CARP-RAG", fontsize=14)
    plt.xlabel("Average Total Latency (seconds)", fontsize=12)
    plt.ylabel("F1 Score", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(FIG_DIR / "pareto_latency_f1.png", dpi=300)
    plt.savefig(FIG_DIR / "pareto_latency_f1.pdf")
    plt.close()


def main():
    df = load_budget_results()

    if df.empty:
        raise ValueError("No CARP-RAG v3 budget results found in generation_summary_all.csv")

    save_latency_vs_budget(df)
    save_avg_k_vs_budget(df)
    save_f1_vs_budget(df)
    save_pareto_latency_f1(df)

    print("\nFigures saved to:")
    for name in [
        "latency_vs_budget",
        "avg_k_vs_budget",
        "f1_vs_budget",
        "pareto_latency_f1",
    ]:
        print(FIG_DIR / f"{name}.png")
        print(FIG_DIR / f"{name}.pdf")


if __name__ == "__main__":
    main()