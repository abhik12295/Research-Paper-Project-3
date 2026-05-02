import argparse
import time
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.load_dataset import load_squad_subset
from src.indexing.chunker import chunk_text
from src.indexing.embedder import Embedder
from src.indexing.vector_store import FaissVectorStore
from src.utils.metrics_logger import MetricsLogger
from src.planner.carp_planner import CARPPlanner
from src.rag.generator import QAGenerator
from src.evaluation.quality_metrics import exact_match, f1_score


#def run_carp_rag(limit: int):
def run_carp_rag(limit: int, latency_budget: float):
    print(f"[INFO] Loading SQuAD subset: {limit}")
    records = load_squad_subset(limit)

    if not records:
        raise ValueError("No records loaded. Check dataset loader.")

    all_chunks = []
    questions = []
    reference_answers = []

    for record in records:
        questions.append(record["question"])
        reference_answers.append(record.get("answer", ""))
        chunks = chunk_text(record["document"])
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No chunks created. Check document/context field.")

    print(f"[INFO] Total chunks created: {len(all_chunks)}")

    embedder = Embedder()

    print("[INFO] Creating document embeddings...")
    doc_embeddings = embedder.encode(all_chunks)

    dim = doc_embeddings.shape[1]
    vector_store = FaissVectorStore(dim)
    vector_store.add(doc_embeddings, all_chunks)

    #planner = CARPPlanner()
    #planner = CARPPlanner(latency_budget_sec=0.040)
    planner = CARPPlanner(latency_budget_sec=latency_budget)
    generator = QAGenerator()

    retrieval_latencies = []
    generation_latencies = []
    total_latencies = []
    selected_ks = []
    exact_matches = []
    f1_scores = []

    print("[INFO] Running CARP-RAG v3 with BUDGET-AWARE + quality scoring...")

    #logger = MetricsLogger(
    #   output_path=f"results/carp_rag_v3_budget_squad_generation_limit{limit}.csv"
    #)
    budget_tag = f"{latency_budget:.3f}".replace(".", "")
    logger = MetricsLogger(
        output_path=f"results/carp_rag_v3_budget{budget_tag}_squad_generation_limit{limit}.csv"
        )

    for query_id, question in enumerate(questions):
        reference_answer = reference_answers[query_id]

        complexity = planner.estimate_complexity(question)
        adaptive_k = planner.select_k(complexity)

        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        query_embedding = embedder.encode([question])
        results = vector_store.search(query_embedding, k=adaptive_k)
        retrieval_end = time.perf_counter()

        retrieved_contexts = [item["text"] for item in results]

        generation_result = generator.generate(
            question=question,
            contexts=retrieved_contexts
        )

        total_end = time.perf_counter()

        retrieval_latency = retrieval_end - retrieval_start
        generation_latency = generation_result["generation_latency_sec"]
        total_latency = total_end - total_start

        generated_answer = generation_result["answer"]
        qa_confidence = generation_result["score"]

        em = exact_match(generated_answer, reference_answer)
        f1 = f1_score(generated_answer, reference_answer)

        retrieval_latencies.append(retrieval_latency)
        generation_latencies.append(generation_latency)
        total_latencies.append(total_latency)
        selected_ks.append(adaptive_k)
        exact_matches.append(em)
        f1_scores.append(f1)

        logger.log({
            "dataset": "SQuAD",
            #"method": "CARP-RAG-v2-Generation",
            #"method": "CARP-RAG-v3-Budget",
            "method": f"CARP-RAG-v3-Budget-{latency_budget:.3f}",
            "query_id": query_id,
            "k": adaptive_k,
            "complexity": complexity,
            "retrieval_latency_sec": retrieval_latency,
            "generation_latency_sec": generation_latency,
            "total_latency_sec": total_latency,
            "num_retrieved_chunks": len(results),
            "qa_confidence": qa_confidence,
            "exact_match": em,
            "f1_score": f1,
            "query_text": question,
            "generated_answer": generated_answer,
            "reference_answer": reference_answer,
        })

    avg_retrieval_latency = sum(retrieval_latencies) / len(retrieval_latencies)
    avg_generation_latency = sum(generation_latencies) / len(generation_latencies)
    avg_total_latency = sum(total_latencies) / len(total_latencies)
    avg_k = sum(selected_ks) / len(selected_ks)
    avg_em = sum(exact_matches) / len(exact_matches)
    avg_f1 = sum(f1_scores) / len(f1_scores)

    #print("\n=== CARP-RAG v3 BUDGET-AWARE RESULTS ===")
    print(f"\n=== CARP-RAG v3 (budget={latency_budget:.3f}) RESULTS ===")
    print("Dataset: SQuAD")
    print(f"Queries evaluated: {len(questions)}")
    print(f"Average selected k: {avg_k:.2f}")
    print(f"k=3 count: {selected_ks.count(3)}")
    print(f"k=5 count: {selected_ks.count(5)}")
    print(f"k=10 count: {selected_ks.count(10)}")
    print(f"Average retrieval latency: {avg_retrieval_latency:.4f} seconds")
    print(f"Average generation latency: {avg_generation_latency:.4f} seconds")
    print(f"Average total latency: {avg_total_latency:.4f} seconds")
    print(f"Exact Match: {avg_em:.4f}")
    print(f"F1 Score: {avg_f1:.4f}")
    print(f"Metrics saved to: results/carp_rag_v3_budget_squad_generation_limit{limit}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latency_budget", type=float, default=0.040)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    run_carp_rag(limit=args.limit, latency_budget=args.latency_budget)