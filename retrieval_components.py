"""
Core components for document retrieval and processing
- DocumentChunker: Splits documents into chunks
- DocumentEmbedder: Converts text to embeddings
- SimpleVectorStore: Stores and retrieves documents using embeddings
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import List, Tuple


class DocumentChunker:
    """Split documents into chunks for retrieval"""

    def __init__(self, chunk_size: int = 384, overlap: int = 128):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.overlap):
            chunk = text[i:i + self.chunk_size]
            if len(chunk.strip()) > 50:  # Only keep meaningful chunks
                chunks.append(chunk)
        return chunks




class DocumentEmbedder:
    """Convert documents to embeddings for retrieval"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        # Detect if GPU is available, otherwise use CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Download and load the tokenizer: converts text → token IDs (numbers)
        # Example: "Hello world" → [101, 7592, 2088, 102]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Download and load the pre-trained model: converts token IDs → embeddings
        # Then move model to GPU or CPU for fast processing
        self.model = AutoModel.from_pretrained(model_name).to(self.device)

        # Set model to evaluation mode: disables dropout and batch norm updates
        # Needed during inference (not training) to get consistent results
        self.model.eval()

    def encode(self, texts: List[str]) -> np.ndarray:
        """Convert texts to embeddings (vectors for semantic search)

        Process: Text → Token IDs → Embeddings
        Example: "What is AI?" → [101, 2054, 2003, 7592, 102] → [0.1, -0.5, ..., 0.2]

        Token IDs = just numbers/labels (like dictionary indices)
        Embeddings = meaningful vectors where similar concepts are close together
        """
        with torch.no_grad():  # Disable gradients - we're not training
            # Step 1: Tokenize texts - convert text to token IDs (numbers)
            # Token ID example: 7592 = "AI", 2003 = "is", 2054 = "what"
            # - Converts "What is AI?" → token IDs like [101, 2054, 2003, 7592, 102]
            # - padding=True: makes all sequences same length
            # - truncation=True: cuts off sequences longer than 512 tokens
            # - return_tensors="pt": returns PyTorch tensors (not lists)
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=512).to(self.device)

            # Step 2: Pass token IDs through the model
            # Model converts token IDs → meaningful vector representations
            # Returns hidden states for each token (outputs.last_hidden_state)
            outputs = self.model(**inputs)

            # Step 3: Create embeddings by averaging token representations
            # Token IDs alone aren't useful - need to convert to embeddings (semantic vectors)
            # outputs.last_hidden_state shape: (batch_size, sequence_length, 384)
            # mean(dim=1) averages across all tokens → (batch_size, 384)
            # Result: one 384-dimensional embedding per text
            # Now "What is AI?" and "What is artificial intelligence?" have similar embeddings!
            embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        return embeddings


class SimpleVectorStore:
    """In-memory vector store for document retrieval"""

    def __init__(self, device: str = "cpu"):
        self.embeddings = []
        self.documents = []
        self.device = device
        self.scorer = None

    def add_documents(self, docs: List[str], embeddings: np.ndarray):
        """Add documents and their embeddings"""
        self.documents.extend(docs)
        self.embeddings.extend(embeddings)
        self.embeddings = np.array(self.embeddings)

    def set_scorer(self, scorer):
        """Set a trained retrieval scorer for learning-based ranking"""
        self.scorer = scorer
        # drops the training mode here
        self.scorer.eval()

    def retrieve(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Retrieve top-k most similar documents (cosine similarity or learned scorer)"""
        if len(self.embeddings) == 0:
            return []

        if self.scorer is not None:
            return self._retrieve_with_scorer(query_embedding, k)
        else:
            return self._retrieve_cosine(query_embedding, k)

    def _retrieve_cosine(self, query_embedding: np.ndarray, k: int) -> List[Tuple[str, float]]:
        """Retrieve using cosine similarity"""
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding) + 1e-8
        )
        top_indices = np.argsort(similarities)[::-1][:k]
        results = [(self.documents[idx], float(similarities[idx])) for idx in top_indices]
        return results

    def _retrieve_with_scorer(self, query_embedding: np.ndarray, k: int) -> List[Tuple[str, float]]:
        """Retrieve using learned retrieval scorer"""
        with torch.no_grad():
            query_tensor = torch.tensor(query_embedding, dtype=torch.float32).unsqueeze(0).to(self.device)
            # convert to tensors
            doc_tensors = torch.tensor(self.embeddings, dtype=torch.float32).to(self.device)

            scores = []
            for doc_embedding in doc_tensors:
                score = self.scorer(query_tensor, doc_embedding.unsqueeze(0)).item()
                scores.append(score)

        # Convert scores list to NumPy array for efficient sorting
        scores = np.array(scores)
        # Sort by scores in descending order and get top k indices
        # argsort(): get indices in sorted order
        # [::-1]: reverse to get highest scores first
        # [:k]: take only top k results
        top_indices = np.argsort(scores)[::-1][:k]
        # Build result tuples: (document_text, relevance_score)
        results = [(self.documents[idx], float(scores[idx])) for idx in top_indices]
        return results
