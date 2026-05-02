Initial Steps for Static RAG Baseline:
User Question
Load Dataset - load_dataset()
Chunk Documents - chunker.py
Create Embeddings - indexing/embedder.py
Store in FAISS - indexing/vector_store.py
Run static RAG Pipeline: experiments/run_static_rag.py
Retrieve Top-5 Chunks
Generate Answer
Log Latency + Token Count
