import faiss
import numpy as np

"""
FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors. 
It provides a way to store and search large collections of high-dimensional vectors, 
which is particularly useful for tasks like information retrieval, recommendation systems, and 
natural language processing.
In the context of a RAG (Retrieval-Augmented Generation) system, FAISS can be used to store and retrieve
embeddings of text chunks. When a user query is made, the system can encode the query into an embedding and 
use FAISS to quickly find the most relevant text chunks based on cosine similarity or inner product. 
This allows the RAG system to efficiently retrieve relevant information from a large corpus of text,
which can then be used to generate a response.

- functions:
    - add(embeddings, texts): Adds embeddings and their corresponding texts to the FAISS
        - embeddings: means a list of vector representations of text chunks.
    - search(query_embedding, k): Searches for the top-k most similar embeddings to the query_embedding 
    and returns their corresponding texts and similarity scores.
    - IndexFlatIP: This is a specific type of FAISS index that uses inner product (dot product) as the similarity measure.
"""
class FaissVectorStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.texts = []

    def add(self, embeddings, texts):
        embeddings = np.asarray(embeddings).astype("float32")
        self.index.add(embeddings)
        self.texts.extend(texts)

    def search(self, query_embedding, k: int = 5):
        query_embedding = np.asarray(query_embedding).astype("float32")

        scores, indices = self.index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append({
                    "text": self.texts[idx],
                    "score": float(score),
                })

        return results