# Understanding nn.Sequential and self.network()

## What is nn.Sequential?

`nn.Sequential` is a **container that holds multiple layers and passes data through them in order**.

Think of it as a **pipeline** where data flows left to right through each layer.

---

## The RetrievalScorer Network

```python
class RetrievalScorer(nn.Module):
    def __init__(self, embedding_dim: int = 384, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768, 128),    # Layer 1: Compress 768 → 128
            nn.ReLU(),              # Layer 2: Add non-linearity
            nn.Dropout(0.1),        # Layer 3: Prevent overfitting
            nn.Linear(128, 64),     # Layer 4: Compress 128 → 64
            nn.ReLU(),              # Layer 5: Add non-linearity
            nn.Dropout(0.1),        # Layer 6: Prevent overfitting
            nn.Linear(64, 1),       # Layer 7: Output single score
            nn.Sigmoid()            # Layer 8: Normalize to 0-1
        )

    def forward(self, question_embedding, doc_embedding):
        combined = torch.cat([question_embedding, doc_embedding], dim=-1)
        return self.network(combined).squeeze(-1)
```

---

## What Does self.network() Do?

When you call `self.network(combined)`, PyTorch executes all 8 layers **in sequence**:

```python
result = self.network(combined)

# Equivalent to:
result = combined
result = nn.Linear(768, 128)(result)      # Layer 1
result = nn.ReLU()(result)                # Layer 2
result = nn.Dropout(0.1)(result)          # Layer 3
result = nn.Linear(128, 64)(result)       # Layer 4
result = nn.ReLU()(result)                # Layer 5
result = nn.Dropout(0.1)(result)          # Layer 6
result = nn.Linear(64, 1)(result)         # Layer 7
result = nn.Sigmoid()(result)             # Layer 8
# Final result returned
```

**Each layer processes the output of the previous layer!**

---

## Real Example: Data Flow with Numbers

### Input
```
combined embedding: [0.1, -0.5, 0.3, ..., 0.2]  (768 dimensions)
```

### Through Layer 1: nn.Linear(768, 128)
```
Input: 768 values
Multiply by 768×128 weight matrix
Add bias
Output: [0.5, -0.3, 0.8, ..., 0.2]  (128 dimensions)
```

### Through Layer 2: nn.ReLU()
```
Input: [0.5, -0.3, 0.8, ..., 0.2]
Replace all negative values with 0
Output: [0.5, 0.0, 0.8, ..., 0.2]  (128 dimensions)
```

### Through Layer 3: nn.Dropout(0.1)
```
Input: [0.5, 0.0, 0.8, ..., 0.2]
Randomly zero out 10% of values
Output: [0.5, 0.0, 0.8, ..., 0.0]  (128 dimensions, some zeros)
```

### Through Layer 4: nn.Linear(128, 64)
```
Input: 128 values
Multiply by 128×64 weight matrix
Add bias
Output: [0.3, -0.1, 0.6, ..., 0.4]  (64 dimensions)
```

### Through Layer 5: nn.ReLU()
```
Input: [0.3, -0.1, 0.6, ..., 0.4]
Replace negatives with 0
Output: [0.3, 0.0, 0.6, ..., 0.4]  (64 dimensions)
```

### Through Layer 6: nn.Dropout(0.1)
```
Input: [0.3, 0.0, 0.6, ..., 0.4]
Randomly zero out 10%
Output: [0.3, 0.0, 0.6, ..., 0.0]  (64 dimensions)
```

### Through Layer 7: nn.Linear(64, 1)
```
Input: 64 values
Multiply by 64×1 weight matrix (64 weights)
Add bias
Output: [0.87]  (1 dimension!)
```

### Through Layer 8: nn.Sigmoid()
```
Input: [0.87]
Sigmoid function: output = 1 / (1 + e^(-x))
Since 0.87 is already between 0-1, it stays close
Output: [0.87]  (1 dimension, between 0-1)
```

### Final Result
```
Relevance score: 0.87
```

---

## Why Use nn.Sequential?

### Without nn.Sequential

```python
class RetrievalScorerManual(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(768, 128)
        self.linear2 = nn.Linear(128, 64)
        self.linear3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x = self.linear1(x)
        x = F.relu(x)
        x = F.dropout(x, 0.1, training=self.training)
        x = self.linear2(x)
        x = F.relu(x)
        x = F.dropout(x, 0.1, training=self.training)
        x = self.linear3(x)
        x = torch.sigmoid(x)
        return x
```

**Problems:**
- Verbose
- Lots of repetition
- Hard to modify (add/remove layers)
- Easy to make mistakes

### With nn.Sequential

```python
class RetrievalScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)
```

**Benefits:**
- Clean and readable
- Easy to modify
- Less error-prone
- Clearer intent

---

## How PyTorch Calls self.network()

```python
# You write:
return self.network(combined).squeeze(-1)

# PyTorch does:
1. self.network.__call__(combined)  # Calls __call__ method
2. Inside __call__:
   - Runs forward pass
   - Manages training/eval mode
   - Handles autograd
3. Calls self.network.forward(combined)
4. forward() passes data through all 8 layers in sequence
5. Returns result back to you
```

---

## Batch Processing

`nn.Sequential` handles batches automatically:

```python
# Single sample
single = torch.tensor([0.1, -0.5, ..., 0.2])  (768,)
output = self.network(single)                   # (1,)

# Batch of 32 samples
batch = torch.tensor([...])  (32, 768)
output = self.network(batch)  # (32,) ← 32 scores!

# All 32 flow through layers simultaneously
# That's why it's efficient!
```

---

## Visualization of Data Flow

```
Input Batch (32 samples, 768 dims each)
    ↓
[nn.Linear(768, 128)]  → (32, 128)
    ↓
[nn.ReLU()]  → (32, 128)
    ↓
[nn.Dropout(0.1)]  → (32, 128)
    ↓
[nn.Linear(128, 64)]  → (32, 64)
    ↓
[nn.ReLU()]  → (32, 64)
    ↓
[nn.Dropout(0.1)]  → (32, 64)
    ↓
[nn.Linear(64, 1)]  → (32, 1)
    ↓
[nn.Sigmoid()]  → (32, 1)
    ↓
Output Batch (32 scores)
[0.87, 0.23, 0.95, ..., 0.42]
```

---

## In the Training Loop

```python
for batch in loader:
    # Forward pass
    scores = self.scorer(batch["question_embedding"], batch["doc_embedding"])
    # Inside:
    # 1. Concatenate embeddings
    # 2. Call self.network(combined) ← All layers execute here!
    # 3. Squeeze extra dimensions
    # 4. Return 32 scores
    
    # Calculate loss
    loss = criterion(scores, batch["label"])
    
    # Backward pass
    loss.backward()
    
    # Update weights
    optimizer.step()
```

---

## Key Takeaways

1. **nn.Sequential** = Container of layers that execute in order
2. **self.network()** = Passes data through all layers sequentially
3. **Each layer transforms the data** (shape, values, etc.)
4. **Final output** = Relevance score between 0 and 1
5. **Efficient for batches** = All samples flow through simultaneously
6. **Clean syntax** = Much better than writing each layer manually

---

## Comparison: Before vs After

### Without Sequential
```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(768, 128)
        self.l2 = nn.Linear(128, 64)
        self.l3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x = self.l1(x)
        x = F.relu(x)
        x = F.dropout(x, 0.1, self.training)
        x = self.l2(x)
        x = F.relu(x)
        x = F.dropout(x, 0.1, self.training)
        x = self.l3(x)
        return torch.sigmoid(x)
```

### With Sequential
```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)
```

**Much cleaner!** ✨
