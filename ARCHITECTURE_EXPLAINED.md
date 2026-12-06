# Understanding Neural Network Architecture

## What Are Dimensions?

Dimensions represent the **number of values flowing through each layer** of the network.

```
Input → [Layer 1] → [Layer 2] → [Layer 3] → Output
768 dims   128 dims   64 dims   1 dim
```

Each arrow represents a transformation where the data changes shape.

---

## Dimensions vs Hyperparameters

### Fixed Dimensions (Problem Requirements)

```
Input dimension: 768
  Why? Question embedding (384) + Document embedding (384) = 768
  This is NOT a choice - it's determined by the problem!

Output dimension: 1
  Why? We need ONE relevance score (0-1) per document
  This is NOT a choice - it's determined by the task!
```

### Hyperparameters (Designer Choices)

```
Hidden layer 1: 128  ← YOU choose this
Hidden layer 2: 64   ← YOU choose this

Could have been:
  128, 64, 1       (current choice)
  256, 128, 1      (bigger network)
  100, 50, 1       (smaller network)
  512, 256, 128, 1 (deeper network)
  
Different choices = Different learning capacity & results!
```

---

## RetrievalScorer Architecture

### The Actual Code

```python
class RetrievalScorer(nn.Module):
    def __init__(self, embedding_dim: int = 384, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768, 128),    # Layer 1: 768 → 128
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),     # Layer 2: 128 → 64
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),       # Layer 3: 64 → 1
            nn.Sigmoid()
        )
```

### Breaking It Down

| Layer | Input | Output | Why |
|-------|-------|--------|-----|
| `nn.Linear(768, 128)` | 768 | 128 | Compress concatenated embeddings, learn patterns |
| `nn.ReLU()` | 128 | 128 | Add non-linearity (allow curves, not just lines) |
| `nn.Dropout(0.1)` | 128 | 128 | Randomly drop 10% of values to prevent overfitting |
| `nn.Linear(128, 64)` | 128 | 64 | Compress further, learn more abstract patterns |
| `nn.ReLU()` | 64 | 64 | Add more non-linearity |
| `nn.Dropout(0.1)` | 64 | 64 | Prevent overfitting again |
| `nn.Linear(64, 1)` | 64 | 1 | Output single relevance score |
| `nn.Sigmoid()` | 1 | 1 | Squeeze output to 0-1 range (probability) |

---

## Why These Specific Numbers?

### Input: 768

```
Question embedding:   384 dimensions
Document embedding:   384 dimensions
Concatenated:         768 dimensions

This is determined by the embedding model, not a choice!
```

### Output: 1

```
We need exactly 1 score per (question, document) pair
Relevance score between 0 and 1

This is determined by the task, not a choice!
```

### Hidden Layer 1: 128

```
Why 128 instead of other numbers?

Options:
- 64:  Too small - might not learn well
- 128: Good balance (chosen!)
- 256: Bigger capacity but slower training
- 512: Too large for this problem

768 → 128 is roughly a 6x compression
Enough to remove noise, retain important patterns
```

### Hidden Layer 2: 64

```
Why 64?

Pattern: Keep shrinking to focus learning
128 → 64 is 2x compression
Further removes noise, more abstract features

Could have skipped this layer:
  768 → 128 → 1  (fewer layers, simpler)
  768 → 128 → 64 → 1  (current, more capacity)
  768 → 128 → 64 → 32 → 1  (too many, risk overfitting)
```

---

## The "Pyramid" Architecture

```
768 dimensions (lots of info, specific features)
  ↓
128 dimensions (compressed, general patterns)
  ↓
64 dimensions (more compressed, abstract concepts)
  ↓
1 dimension (final decision: relevant or not?)
```

**Analogy: Writing a Summary**

```
Full report: 10 pages (lots of detail)
  ↓ Summarize
Summary: 3 pages (less detail, key points)
  ↓ Summarize more
Brief: 1 paragraph (very condensed)
  ↓ One sentence
Conclusion: "Project is successful" or "Project failed"
```

Each layer filters out noise and focuses on what matters.

---

## Common Architecture Patterns

### Narrow Architecture (Few Parameters)

```
768 → 128 → 1

Pros:
- Fast training
- Less risk of overfitting
- Simpler model

Cons:
- Less learning capacity
- Might not capture complex patterns
```

### Wide Architecture (Many Parameters)

```
768 → 512 → 256 → 128 → 1

Pros:
- More learning capacity
- Can learn complex patterns
- Better for large datasets

Cons:
- Slow training
- High risk of overfitting
- Need more data to avoid overfitting
```

### Medium Architecture (Balanced) - Used Here

```
768 → 128 → 64 → 1

Pros:
- Good learning capacity
- Reasonable training speed
- Moderate overfitting risk
- Good for mid-size datasets

Cons:
- Less capacity than very wide networks
```

---

## How to Experiment

```python
# Current architecture
model1 = RetrievalScorer()
# 768 → 128 → 64 → 1

# Try bigger
class WiderScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768, 256),    # Bigger first layer
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),    # Bigger second layer
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

# Try smaller
class NarrowScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768, 64),     # Smaller first layer
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),       # Skip middle layer entirely
            nn.Sigmoid()
        )

# Train and compare which works best!
```

---

## Rules of Thumb

1. **Input dimension** = Fixed by concatenating embeddings (768 in our case)
2. **Output dimension** = Fixed by task (1 for binary relevance score)
3. **Hidden dimensions** = Your choice, but follow patterns:
   - Each layer should compress somewhat (768 → 128 → 64)
   - Don't compress too much too fast (768 → 1 would be bad)
   - Don't have too many layers (risk of vanishing gradients)

---

## Why Not Direct 768 → 1?

```
Might seem simpler:
nn.Linear(768, 1)

But it doesn't work well because:

768 input dimensions with complex relationships
  ↓
Single linear transformation tries to learn all 768 → 1 mapping at once
  ↓
No "thinking space" to learn patterns

With 768 → 128:
768 → 128 reduces to core patterns
128 → 64 learns more abstract relationships
64 → 1 makes final decision based on learned abstractions

Result: Much better learning!
```

---

## Key Takeaways

1. **Some dimensions are fixed** (input/output by problem definition)
2. **Hidden dimensions are your choice** (hyperparameters)
3. **Architecture affects learning** (wider = more capacity, narrower = simpler)
4. **Pyramid shape works well** (keep shrinking through layers)
5. **Experiment to find best** (try different architectures, compare results)

---

## Real Example: What Happens During Forward Pass

```
Input: Combined embedding [0.5, -0.3, ..., 0.2]  (768 values)

Layer 1 (768 → 128):
  768 input values × weights → 128 output values
  Example: [0.5, -0.3, ...] × weight_matrix → [0.1, 0.4, ..., -0.2]  (128 values)

ReLU:
  Replace negative with 0: [0.1, 0.4, ..., 0.0]  (still 128 values)

Dropout:
  Randomly zero out 10%: [0.1, 0, ..., 0.0]  (still ~128 values)

Layer 2 (128 → 64):
  128 input values × weights → 64 output values
  [0.1, 0, ...] × weight_matrix → [0.3, -0.1, ..., 0.5]  (64 values)

ReLU:
  [0.3, 0.0, ..., 0.5]  (still 64 values)

Dropout:
  [0.3, 0.0, ..., 0.5]  (with ~10% zeroed)

Layer 3 (64 → 1):
  64 input values × weights → 1 output value
  [0.3, 0.0, ..., 0.5] × weight_matrix → 0.87  (1 value!)

Sigmoid:
  Squeeze to 0-1: 0.87  (already in range, stays 0.87)

Final output: 0.87  ← Relevance score!
```

Each layer transforms the data while preserving information about relevance.
