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
from src.rag.generator import QAGenerator
from src.evaluation.quality_metrics import exact_match, f1_score


def run_static_rag_generation(limit: int, k: int):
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

    generator = QAGenerator()

    retrieval_latencies = []
    generation_latencies = []
    total_latencies = []
    exact_matches = []
    f1_scores = []

    print(f"[INFO] Running Static RAG-k{k} with generation + quality scoring...")

    logger = MetricsLogger(
        output_path=f"results/static_rag_squad_generation_k{k}_limit{limit}.csv"
    )

    for query_id, question in enumerate(questions):
        reference_answer = reference_answers[query_id]

        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        query_embedding = embedder.encode([question])
        results = vector_store.search(query_embedding, k=k)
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
        exact_matches.append(em)
        f1_scores.append(f1)

        logger.log({
            "dataset": "SQuAD",
            "method": f"Static-RAG-k{k}-Generation",
            "query_id": query_id,
            "k": k,
            "complexity": "static",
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
    avg_em = sum(exact_matches) / len(exact_matches)
    avg_f1 = sum(f1_scores) / len(f1_scores)

    print(f"\n=== STATIC RAG-k{k} GENERATION RESULTS ===")
    print("Dataset: SQuAD")
    print(f"Queries evaluated: {len(questions)}")
    print(f"Retrieval k: {k}")
    print(f"Average retrieval latency: {avg_retrieval_latency:.4f} seconds")
    print(f"Average generation latency: {avg_generation_latency:.4f} seconds")
    print(f"Average total latency: {avg_total_latency:.4f} seconds")
    print(f"Exact Match: {avg_em:.4f}")
    print(f"F1 Score: {avg_f1:.4f}")
    print(f"Metrics saved to: results/static_rag_squad_generation_k{k}_limit{limit}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    run_static_rag_generation(limit=args.limit, k=args.k)