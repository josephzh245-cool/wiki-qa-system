"""
Wiki QA System: Reading comprehension + question answering
Uses Retrieval-Augmented Generation (RAG) approach with optional learned retrieval scorer
Part 1 basics

1) Token IDs alone can't compare meaning:

plaintext

"hello" (token ID: 7592)
"hi"    (token ID: 1045)
→ Are they similar? ID doesn't tell us!


2) Embeddings capture similarity:

plaintext

"hello" embedding:  [0.1, -0.5, 0.3, ...]
"hi"    embedding:  [0.09, -0.48, 0.31, ...]
→ Very similar vectors = similar meaning! ✓

HIGH-LEVEL OVERVIEW:
====================

Phase 1: Indexing Documents
  Documents → Split into chunks → Convert to embeddings → Store in vector store

Phase 2: Answering Questions
  Question → Embed → Retrieve top-k similar chunks → Extract answer from chunks

Phase 3: Training Retrieval Scorer (Optional)
  Labeled data → Neural network learns to rank documents by relevance → Better retrieval

COMPONENTS:
===========

1. DocumentChunker
   - Splits large documents into overlapping chunks
   - Keeps meaningful chunks (> 50 chars)

2. DocumentEmbedder
   - Converts text → 384-dimensional embeddings using sentence-transformers
   - Text (token IDs) → Neural network → Semantic vectors

3. SimpleVectorStore
   - Stores chunks + embeddings
   - Retrieves top-k using cosine similarity OR learned scorer

4. RetrievalScorer (Optional)
   - Neural network that learns to score document relevance
   - Input: question embedding + document embedding
   - Output: relevance score (0-1)

5. WikiQASystem
   - Main orchestrator
   - Combines all components for end-to-end Q&A
   - train_scorer(): Train custom retrieval scorer on labeled data
   - answer_question(): Answer questions using retrieval + extraction

EXAMPLE FLOW:
=============

User: "What is artificial intelligence?"
  ↓
System embeds question
  ↓
Retrieves top-3 similar document chunks
  ↓
Passes question + context to QA model
  ↓
QA model extracts answer: "Intelligence demonstrated by machines..."
  ↓
Returns answer with confidence score

KEY INNOVATION: Custom Retrieval Scorer
========================================

Without scorer: Just uses embedding similarity (can confuse similar-looking unrelated docs)
With scorer: Neural network learns patterns of relevance (better at understanding context)

Result: More accurate document retrieval → Better answers
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import pipeline
import numpy as np
from typing import List, Dict
import json
from pathlib import Path

from retrieval_components import DocumentChunker, DocumentEmbedder, SimpleVectorStore



'''
THis is the model that does all the training here 

'''
class RetrievalScorer(nn.Module):
    """Neural network to score relevance of documents to questions"""



    '''
    1) Actiivation fxn:

    Add non-linearity: They bend the math so the network can learn curves, complex boundaries, and intricate patterns instead of just straight lines.

    A document about "Python" is relevant to Q: "Python"
But also relevant to Q: "programming languages"
But NOT relevant to Q: "snakes"

One linear layer can't learn these patterns.


    1) nn.Linear()
    What it does: Takes 768 input numbers and shrinks them into 128 summary numbers using matrix multiplication (weights + bias).

    
    This would still work! But might not learn as well. More layers = more "thinking capacity" but also more risk of overfitting.
    

    2) Relu is for non-linear fxn 
    - 

    Sigmoid: allow us to narrow things down to 1 output here also importatn here 
    '''
    def __init__(self, embedding_dim: int = 384, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1), # compress more here 
            nn.Sigmoid()
        )

    def forward(self, question_embedding: torch.Tensor, doc_embedding: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([question_embedding, doc_embedding], dim=-1)
        return self.network(combined).squeeze(-1)


class RetrievalDataset(Dataset):
    """Dataset for training retrieval scorer"""

    def __init__(self, questions: List[str], documents: List[str], labels: List[int],
                 embedder, device):
        self.questions = questions
        self.documents = documents
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.embedder = embedder
        self.device = device

        # Pre-compute embeddings

        '''
        And then here wehave the stuff
        
        '''
        with torch.no_grad():
            self.question_embeddings = torch.tensor(
                embedder.encode(questions), dtype=torch.float32
            ).to(device)
            self.doc_embeddings = torch.tensor(
                embedder.encode(documents), dtype=torch.float32
            ).to(device)

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        return {
            "question_embedding": self.question_embeddings[idx],
            "doc_embedding": self.doc_embeddings[idx],
            "label": self.labels[idx]
        }




class WikiQASystem:
    """Complete QA system: retrieval + generation with optional learned scorer"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder = DocumentEmbedder(model_name)
        self.vector_store = SimpleVectorStore(device=str(self.device))
        self.chunker = DocumentChunker()
        self.scorer = None

        # For question answering, use a pre-trained QA pipeline
        self.qa_pipeline = pipeline(
            "question-answering",
            model="deepset/roberta-base-squad2",
            device=0 if torch.cuda.is_available() else -1
        )

    def index_documents(self, documents: Dict[str, str]):
        """Index Wiki pages for retrieval

        Args:
            documents: Dict mapping doc_id -> document_text
        """
        all_chunks = []
        all_embeddings = []

        print(f"Indexing {len(documents)} documents...")
        for doc_id, text in documents.items():
            chunks = self.chunker.chunk_text(text)
            all_chunks.extend(chunks)

        # Embed all chunks
        embeddings = self.embedder.encode(all_chunks)
        self.vector_store.add_documents(all_chunks, embeddings)
        print(f"Indexed {len(all_chunks)} chunks")



    # this si where the training happens here 
    def train_scorer(self, questions: List[str], documents: List[str], labels: List[int],
                     epochs: int = 10, batch_size: int = 32, learning_rate: float = 1e-3):
        """Train the retrieval scorer on labeled data

        Args:
            questions: List of question texts
            documents: List of document texts (paired with questions)
            labels: List of relevance labels (1 = relevant, 0 = irrelevant)


            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
        """
        print("Training retrieval scorer...")


        # create and init hte scorer model here , move to gpu if avalialbel here 
        self.scorer = RetrievalScorer(embedding_dim=384).to(self.device)
        dataset = RetrievalDataset(questions, documents, labels, self.embedder, self.device)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Set up optimizer (Adam adjusts weights to minimize loss)
        optimizer = torch.optim.Adam(self.scorer.parameters(), lr=learning_rate)
        # Binary cross-entropy loss: measures error between predicted (0-1) and actual (0 or 1) labels
        criterion = nn.BCELoss()


        '''

        Epoch 1:
        Batch 1: (Q: "What is AI?", Doc: "AI is...", Label: 1)
            ↓
            Forward: Network predicts score = 0.6
            Expected: 1.0
            Error: 0.4 (too low!)
            ↓
            Backward: "Which weights caused this error?"
            ↓
            Update weights to increase future predictions
        '''
        for epoch in range(epochs):
            total_loss = 0
            for batch in loader:
                # Clear accumulated gradients from previous iteration
                optimizer.zero_grad()

                # Forward pass: predict relevance scores for question-document pairs

                '''
                1. self.scorer() is called
                ↓
                2. Calls the forward() method inside RetrievalScorer
                ↓
                3. Data flows through all layers
                ↓
                4. Returns scores

                __call__()
                '''
                scores = self.scorer(batch["question_embedding"], batch["doc_embedding"])
                
                
                # Calculate error: how far off are our predictions from ground truth labels?
                loss = criterion(scores, batch["label"])

                
                # Backward pass: compute gradients (how much each weight contributed to error)
                loss.backward()
                # Update weights in direction that reduces loss
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

        # Save trained scorer to vector store for retrieval operations
        self.vector_store.set_scorer(self.scorer)
        print("Scorer training complete!")

    def save_scorer(self, path: str = "retrieval_scorer.pt"):
        """Save trained scorer to disk"""
        if self.scorer is None:
            print("No scorer to save!")
            return
        torch.save(self.scorer.state_dict(), path)
        print(f"Scorer saved to {path}")

    def load_scorer(self, path: str = "retrieval_scorer.pt"):
        """Load scorer from disk"""
        self.scorer = RetrievalScorer(embedding_dim=384).to(self.device)
        self.scorer.load_state_dict(torch.load(path, map_location=self.device))
        self.scorer.eval()
        self.vector_store.set_scorer(self.scorer)
        print(f"Scorer loaded from {path}")

    def answer_question(self, question: str, top_k: int = 3) -> Dict:
        """Answer a question using retrieved context (Retrieval-Augmented Generation)"""

        # Step 1: Convert question to embedding vector (384 dimensions)
        question_embedding = self.embedder.encode([question])[0]

        # Step 2: Retrieve top-k most relevant documents
        # Uses either cosine similarity or learned retrieval scorer
        retrieved_docs = self.vector_store.retrieve(question_embedding, k=top_k)

        # Handle case where no relevant documents found
        if not retrieved_docs:
            return {"answer": "No relevant documents found", "context": ""}

        # Step 3: Combine all retrieved documents into single context string
        # Format: doc1_text\ndoc2_text\ndoc3_text
        context = "\n".join([doc for doc, _ in retrieved_docs])

        # Step 4: Extract answer from context using pre-trained QA model
        # QA model reads the context and finds the answer span
        try:
            result = self.qa_pipeline(question=question, context=context)
            return {
                "question": question,
                "answer": result["answer"],  # Answer text extracted from context
                "confidence": result["score"],  # Model's confidence (0-1)
                "context_used": retrieved_docs,  # Source documents and scores
            }
        except Exception as e:
            return {"answer": f"Error: {str(e)}", "context": context}


# Example usage
if __name__ == "__main__":
    # Sample Wiki-like documents
    sample_docs = {
        "wiki_1": """
        Artificial Intelligence (AI) is intelligence demonstrated by machines,
        in contrast to the natural intelligence displayed by animals and humans.
        AI has applications in various sectors including healthcare, finance, and education.
        Machine learning is a subset of AI that enables systems to learn from data.
        """,
        "wiki_2": """
        Python is a high-level programming language known for its simplicity and readability.
        It was created by Guido van Rossum in 1991. Python is widely used in data science,
        web development, and automation. Libraries like NumPy and Pandas are popular in data analysis.
        """,
        "wiki_3": """
        Deep Learning is a subset of machine learning based on artificial neural networks.
        It has revolutionized computer vision, natural language processing, and speech recognition.
        PyTorch and TensorFlow are popular frameworks for deep learning.
        """
    }

    # Initialize system
    print("Initializing Wiki QA System...")
    qa_system = WikiQASystem()

    # Index documents
    qa_system.index_documents(sample_docs)

    # Optional: Train a custom retrieval scorer
    print("\n" + "="*50)
    print("TRAINING RETRIEVAL SCORER")
    print("="*50)

    # Training data: (question, document, label)
    # label = 1 if document is relevant to question, 0 otherwise
    training_questions = [
        "What is artificial intelligence?",
        "What is artificial intelligence?",
        "What is artificial intelligence?",
        "When was Python created?",
        "When was Python created?",
        "When was Python created?",
        "What are deep learning frameworks?",
        "What are deep learning frameworks?",
        "What are deep learning frameworks?",
    ]

    training_docs = [
        sample_docs["wiki_1"],  # Relevant to Q1
        sample_docs["wiki_2"],  # Not relevant
        sample_docs["wiki_3"],  # Somewhat relevant (mentions ML)
        sample_docs["wiki_1"],  # Not relevant
        sample_docs["wiki_2"],  # Relevant to Q2
        sample_docs["wiki_3"],  # Not relevant
        sample_docs["wiki_1"],  # Not relevant
        sample_docs["wiki_2"],  # Not relevant
        sample_docs["wiki_3"],  # Relevant to Q3
    ]

    training_labels = [1, 0, 0, 0, 1, 0, 0, 0, 1]  # Relevance labels

    # Train the scorer
    qa_system.train_scorer(training_questions, training_docs, training_labels, epochs=5)

    # Ask questions (now using learned retrieval scorer)
    questions = [
        "What is artificial intelligence?",
        "When was Python created?",
        "What are popular deep learning frameworks?",
    ]

    print("\n" + "="*50)
    print("ANSWERING QUESTIONS WITH LEARNED SCORER")
    print("="*50)

    for question in questions:
        result = qa_system.answer_question(question)
        print(f"\nQ: {result['question']}")
        print(f"A: {result['answer']}")
        print(f"Confidence: {result['confidence']:.2%}")
