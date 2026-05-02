from scipy.__config__ import show
from sentence_transformers import SentenceTransformer

class Embedder:
    '''
    uses SentenceTransformer to create embeddings for text chunks.
    Pre-trained model all-MiniLM-L6-v2 is used for generating dense numerical vectors of text
    that capture the semantic meaning of text, crucual for similarity search.

    function encode:
    - input: list of text chunks
    - output: list of corresponding embeddings
    It converts text into numerical embeddings that can be stored in FAISS and used for similarity search during retrieval.
    '''
    def __init__(self, model_name = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )