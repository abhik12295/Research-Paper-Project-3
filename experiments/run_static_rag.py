import argparse
from json import load
from pydoc import doc
import time
import sys
from pathlib import Path
from unittest import result

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.data.load_dataset import load_squad_subset
from src.indexing.chunker import chunk_text
from src.indexing.embedder import Embedder
from src.indexing.vector_store import FaissVectorStore
from src.utils.metrics_logger import MetricsLogger

def run_static_rag(limit: int, k:int):
    print(f"[INFO] Loading SQuAD subset: {limit}")
    records = load_squad_subset(limit)

    all_chunks = []
    questions = []

    for record in records:
        questions.append(record["question"])
        chunks = chunk_text(record["document"])
        all_chunks.extend(chunks)

    print(f"[INFO] Total chunks created: {len(all_chunks)}")

    # initialize the embedder and encoding the chunks
    embedder = Embedder()

    print("[INFO]] Creating document embeddings...")
    doc_embeddings = embedder.encode(all_chunks)

    # initialize the vector store and add the document embeddings
    dim = doc_embeddings.shape[1]
    vector_store = FaissVectorStore(dim)
    vector_store.add(doc_embeddings, all_chunks)

    # perform retrieval for each question and measure latency
    retrieval_latencies = []
    print("[INFO] Running Static RAG-k baseline...")

    logger = MetricsLogger(
    output_path=f"results/static_rag_squad_k{k}_limit{limit}.csv"
)
    for query_id, question in enumerate(questions):
        start = time.perf_counter()

        query_embedding = embedder.encode([question])
        results = vector_store.search(query_embedding, k=k)

        end = time.perf_counter()
        latency = end - start
        retrieval_latencies.append(latency)

        logger.log({
            "dataset": "SQuAD",
            "method": f"Static-RAG-k{k}",
            "query_id": query_id,
            "k": k,
            "retrieval_latency_sec": latency,
            "num_retrieved_chunks": len(results),
            "query_text": question,
        })

    avg_latency = sum(retrieval_latencies) / len(retrieval_latencies)

    print("\n=== STATIC RAG BASELINE RESULTS ===")
    print(F"Dataset: SQuAD Questions")
    print(f"Queries evaluated: {len(questions)}")
    print(f"Retrieval k: {k}")
    print(f"Average retrieval latency: {avg_latency:.4f} seconds")
    print(f"Min latency: {min(retrieval_latencies):.4f} seconds")
    print(f"Max latency: {max(retrieval_latencies):.4f} seconds")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    run_static_rag(limit=args.limit, k=args.k)
