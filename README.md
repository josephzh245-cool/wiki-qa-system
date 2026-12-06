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

This basically compresses all the findings and then turns
into the 1 probably like you said here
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

## 🔑 API Reference: Key Functions

### The 4 Main Functions You Need

#### 1. Create System

```python
from wiki_qa_model import WikiQASystem

qa_system = WikiQASystem()
```

**Use:** Initialize the QA system (once at startup)

#### 2. Load Documentation

```python
qa_system.index_documents({
    "Database_Guide": "Troubleshooting database issues...",
    "Deployment_Guide": "How to deploy safely...",
    "Incident_Response": "Steps for handling incidents..."
})
```

**Use:** Load all your wiki/runbook documents (once after creating system)

#### 3. Train on Incidents

```python
qa_system.train_scorer(
    questions=["Database timeout", "API latency high"],
    documents=["Database_Guide", "Performance_Guide"],
    labels=[1, 1],  # 1=relevant, 0=not relevant
    epochs=5,
    learning_rate=0.001
)
```

**Use:** Train on labeled question-document pairs (initial + fine-tuning)

#### 4. Answer Questions

```python
result = qa_system.answer_question("Why is my database slow?", top_k=3)

print(result["answer"])         # The extracted answer
print(result["confidence"])     # Confidence score (0-1)
print(result["context_used"])   # Which docs were used
```

**Use:** Get answers during incidents (called many times)

---

### Save & Load Models

```python
# Save trained model
qa_system.save_scorer("my_model.pt")

# Later: Load previously trained model
qa_system.load_scorer("my_model.pt")
```

---

### All Functions Quick Reference

| Function                            | Purpose              | Returns                           |
| ----------------------------------- | -------------------- | --------------------------------- |
| `WikiQASystem()`                    | Create system        | QA system object                  |
| `index_documents(dict)`             | Load documentation   | Stores internally                 |
| `train_scorer(q, d, l, epochs, lr)` | Train on incidents   | Prints progress                   |
| `answer_question(str, top_k)`       | Answer a question    | Dict: answer, confidence, context |
| `save_scorer(str)`                  | Save trained weights | Saves to disk                     |
| `load_scorer(str)`                  | Load trained weights | Loads from disk                   |

### Component Functions

**DocumentChunker:**

```python
chunker = DocumentChunker(chunk_size=384, overlap=128)
chunks = chunker.chunk_text(large_document)
```

**DocumentEmbedder:**

```python
embedder = DocumentEmbedder()
embeddings = embedder.encode(["text1", "text2"])
```

**SimpleVectorStore:**

```python
store = SimpleVectorStore()
store.add_documents(docs, embeddings)
results = store.retrieve(query_embedding, k=5)
```

---

### Common Workflow Examples

**Initial Setup:**

```python
sys = WikiQASystem()
sys.index_documents(oncall_docs)
sys.train_scorer(q1, d1, l1, epochs=5)
sys.save_scorer("v1.pt")
```

**Use During Incidents:**

```python
sys = WikiQASystem()
sys.index_documents(oncall_docs)
sys.load_scorer("v1.pt")
answer = sys.answer_question("What's wrong?")
```

**Fine-Tune on New Data:**

```python
sys.load_scorer("v1.pt")
sys.train_scorer(
    all_q,  # Old + new questions
    all_d,  # Old + new docs
    all_l,  # Old + new labels
    epochs=2,
    learning_rate=0.0001  # Lower for fine-tuning
)
sys.save_scorer("v2.pt")
```

---

## 📖 Documentation

### Understanding the Code

- **[WEIGHTS_EXPLAINED.md](WEIGHTS_EXPLAINED.md)** - What are neural network weights and how they're updated during training
- **[ARCHITECTURE_EXPLAINED.md](ARCHITECTURE_EXPLAINED.md)** - Why network has 768→128→64→1 structure and hyperparameter choices
- **[SEQUENTIAL_EXPLAINED.md](SEQUENTIAL_EXPLAINED.md)** - How `nn.Sequential` passes data through layers
- **[HOW_MODEL_KNOWS_ACCURACY.md](HOW_MODEL_KNOWS_ACCURACY.md)** - How the model knows if it's accurate through the loss function
- **[CRITERION_LOSS_EXPLAINED.md](CRITERION_LOSS_EXPLAINED.md)** - Detailed explanation of loss functions (BCE, MSE, CrossEntropy) and formulas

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

| Parameter       | Value | Purpose                          |
| --------------- | ----- | -------------------------------- |
| `embedding_dim` | 384   | Sentence-transformer output size |
| `hidden_dim`    | 128   | First hidden layer size          |
| `epochs`        | 5     | Training iterations              |
| `batch_size`    | 32    | Samples per batch                |
| `learning_rate` | 0.001 | Weight update magnitude          |
| `dropout`       | 0.1   | Regularization (10% drop)        |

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
