# Wiki QA System: Retrieval-Augmented Question Answering

A complete implementation of a **Retrieval-Augmented Generation (RAG)** system for question answering over Wikipedia documents. Features a **learned retrieval scorer** that improves document ranking through neural network training.

## 🎯 Overview

This system answers questions by:
1. **Retrieving** the most relevant documents (using cosine similarity or learned scorer)
2. **Extracting** the answer from retrieved documents using a pre-trained QA model

### Key Innovation: Learned Retrieval Scorer
- Trains a neural network on labeled question-document pairs
- Learns patterns of relevance beyond simple embedding similarity
- Improves retrieval accuracy for better answers

---

## 📁 Project Structure

```
.
├── wiki_qa_model.py              # Main QA system + training
├── retrieval_components.py       # DocumentChunker, Embedder, VectorStore
├── WEIGHTS_EXPLAINED.md          # Guide to neural network weights
├── ARCHITECTURE_EXPLAINED.md     # Network design & hyperparameters
├── SEQUENTIAL_EXPLAINED.md       # nn.Sequential & data flow
├── README.md                     # This file
└── .gitignore                    # Git ignore rules
```

---

## 🔧 Components

### 1. **DocumentChunker**
Splits large documents into overlapping chunks
```python
chunker = DocumentChunker(chunk_size=384, overlap=128)
chunks = chunker.chunk_text(long_document)
```

### 2. **DocumentEmbedder**
Converts text to 384-dimensional embeddings using sentence-transformers
```python
embedder = DocumentEmbedder()
embeddings = embedder.encode(["What is AI?", "Machine learning..."])
```

### 3. **SimpleVectorStore**
Stores documents + embeddings, retrieves using cosine similarity or learned scorer
```python
store = SimpleVectorStore()
store.add_documents(docs, embeddings)
results = store.retrieve(query_embedding, k=5)
```

### 4. **RetrievalScorer**
Neural network that learns to score document relevance
```
Input: Question embedding (384) + Document embedding (384)
   ↓
768 → 128 → 64 → 1  (Neural layers)
   ↓
Output: Relevance score (0-1)
```

### 5. **WikiQASystem**
Main orchestrator combining all components
```python
qa_system = WikiQASystem()
qa_system.index_documents({"wiki_1": "...", "wiki_2": "..."})
answer = qa_system.answer_question("What is AI?", top_k=3)
```

---

## 🚀 Quick Start

### Installation

```bash
pip install torch transformers sentence-transformers
```

### Usage

```python
from wiki_qa_model import WikiQASystem

# Create system
qa_system = WikiQASystem()

# Index documents
documents = {
    "doc1": "Artificial Intelligence is intelligence demonstrated by machines...",
    "doc2": "Machine learning is a subset of AI...",
    "doc3": "Deep learning uses neural networks...",
}
qa_system.index_documents(documents)

# Answer questions
result = qa_system.answer_question("What is machine learning?", top_k=3)
print(result["answer"])
print(result["confidence"])
```

---

## 📚 Training the Retrieval Scorer

Improve retrieval by training on labeled question-document pairs:

```python
# Prepare training data
training_questions = ["What is AI?", "What is AI?", "When was Python created?", ...]
training_docs = ["AI is...", "Python is...", "Python was...", ...]
training_labels = [1, 0, 1, ...]  # 1 = relevant, 0 = not relevant

# Train scorer
qa_system.train_scorer(
    training_questions, 
    training_docs, 
    training_labels,
    epochs=5,
    batch_size=32,
    learning_rate=0.001
)

# Now retrieval uses learned scorer instead of just similarity!
answer = qa_system.answer_question("What is AI?")
```

---

## 📖 Documentation

### Understanding the Code

- **[WEIGHTS_EXPLAINED.md](WEIGHTS_EXPLAINED.md)** - What are neural network weights and how they're updated
- **[ARCHITECTURE_EXPLAINED.md](ARCHITECTURE_EXPLAINED.md)** - Why network has 768→128→64→1 structure
- **[SEQUENTIAL_EXPLAINED.md](SEQUENTIAL_EXPLAINED.md)** - How `nn.Sequential` passes data through layers

### High-Level Concepts

**RAG Pipeline:**
```
User Question
    ↓
Embed question
    ↓
Retrieve top-k docs (cosine or learned scorer)
    ↓
Combine docs as context
    ↓
QA model extracts answer from context
    ↓
Return answer + confidence + sources
```

---

## 🧠 How the Scorer Learns

**Before training:**
- Random weights
- Scores are mostly wrong

**During training (per batch):**
1. Predict relevance scores
2. Compare to ground truth labels
3. Calculate error (BCE Loss)
4. Update weights to reduce error
5. Repeat with more data

**After training:**
- Weights have learned patterns
- Scores are accurate
- Frozen during inference (no updates)

---

## 📊 Key Hyperparameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `embedding_dim` | 384 | Sentence-transformer output size |
| `hidden_dim` | 128 | First hidden layer size |
| `epochs` | 5 | Training iterations |
| `batch_size` | 32 | Samples per batch |
| `learning_rate` | 0.001 | Weight update magnitude |
| `dropout` | 0.1 | Regularization (10% drop) |

---

## 🔄 Training Loop Explained

```python
for epoch in range(epochs):
    for batch in loader:
        # Forward: Predict scores
        scores = scorer(batch["question_emb"], batch["doc_emb"])
        
        # Calculate error
        loss = criterion(scores, batch["label"])
        
        # Backward: Compute gradients
        loss.backward()
        
        # Update: Adjust weights
        optimizer.step()
```

---

## 📝 Example Output

```python
answer = qa_system.answer_question("What is artificial intelligence?", top_k=3)

# Returns:
{
    "question": "What is artificial intelligence?",
    "answer": "intelligence demonstrated by machines",
    "confidence": 0.92,
    "context_used": [
        ("Artificial Intelligence is intelligence...", 0.95),
        ("Machine learning is a subset of AI...", 0.87),
        ("Deep learning uses neural networks...", 0.76)
    ]
}
```

---

## 🛠️ Advanced Usage

### Save/Load Trained Scorer

```python
# Save
qa_system.save_scorer("my_scorer.pt")

# Load
qa_system.load_scorer("my_scorer.pt")
```

### Use Custom Embedding Model

```python
qa_system = WikiQASystem(
    model_name="sentence-transformers/all-mpnet-base-v2"
)
```

### Inspect Network Weights

```python
for name, param in qa_system.scorer.named_parameters():
    print(f"{name}: {param.shape}")
    print(param)
```

---

## 🎓 Learning Path

1. **Start here:** Read [SEQUENTIAL_EXPLAINED.md](SEQUENTIAL_EXPLAINED.md)
2. **Understand architecture:** Read [ARCHITECTURE_EXPLAINED.md](ARCHITECTURE_EXPLAINED.md)
3. **Deep dive:** Read [WEIGHTS_EXPLAINED.md](WEIGHTS_EXPLAINED.md)
4. **Run code:** Try training a scorer
5. **Experiment:** Modify hyperparameters and compare results

---

## 🔗 Resources

- [Sentence Transformers](https://www.sbert.net/) - Embedding models
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html) - Neural networks
- [Hugging Face Transformers](https://huggingface.co/transformers/) - QA models

---

## 📄 License

This project is for educational purposes.

---

## 🤝 Contributing

Questions or improvements? Feel free to modify and experiment!

---

**Last Updated:** 2026-12-06
