# Understanding Neural Network Weights

## What are Weights?

Weights are **learnable parameters** inside neural network layers that determine how the network transforms inputs into outputs. During training, these weights get adjusted to reduce errors.

**Simple analogy:** Weights are like the "settings" or "knobs" on a guitar that you tune to get the right pitch.

---

## Where Are the Weights?

Weights are hidden inside **`nn.Linear()` layers**:

```python
class RetrievalScorer(nn.Module):
    def __init__(self, embedding_dim: int = 384, hidden_dim: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(768, 128),    # ← Contains 768×128 = 98,304 weights!
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),     # ← Contains 128×64 = 8,192 weights!
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),       # ← Contains 64×1 = 64 weights!
            nn.Sigmoid()
        )
```

**Total weights in this network: ~106,560**

---

## How Do Weights Work?

### Layer 1: `nn.Linear(768, 128)`

```
Input: [768 values from concatenated embeddings]
       [0.1, -0.5, 0.3, ..., 0.2]

Weight Matrix (768 × 128):
       Input1  Input2  Input3  ...  Input768
Out1 [  0.123, -0.456,  0.789, ...   0.234]
Out2 [  0.567,  0.890, -0.123, ...  -0.456]
Out3 [ -0.234,  0.567,  0.891, ...   0.123]
...
Out128 [ 0.890, -0.234,  0.567, ...   0.789]

Each output = SUM(input × weight_row)
Out1 = (0.1 × 0.123) + (-0.5 × -0.456) + (0.3 × 0.789) + ... + (0.2 × 0.234)
     = 0.012 + 0.228 + 0.237 + ... + 0.047
     = 0.524  ← First output

Output: [0.524, ..., 0.891, ...]  (128 values)
```

---

## How Do Weights Get Updated?

### During Training

```python
# Step 1: Clear old gradients
optimizer.zero_grad()

# Step 2: Make prediction
scores = self.scorer(question_embedding, doc_embedding)
# Uses weights to compute: 0.6 (prediction)

# Step 3: Calculate error
loss = criterion(scores, batch["label"])
# Loss = |0.6 - 1.0| = 0.4  (expected 1.0, got 0.6)

# Step 4: Figure out which weights caused the error
loss.backward()
# Computes gradients for each weight:
# "Weight at position (1,1) caused +0.3 of the error"
# "Weight at position (1,2) caused -0.1 of the error"
# etc.

# Step 5: Adjust weights to reduce error
optimizer.step()
# For each weight:
#   new_weight = old_weight - (learning_rate × gradient)
#   
# Example:
#   old: 0.123, gradient: 0.3, learning_rate: 0.001
#   new: 0.123 - (0.001 × 0.3) = 0.1227  ← Slightly decreased
```

### Weight Update Formula

```
new_weight = old_weight - (learning_rate × gradient)

Where:
  old_weight    = Current weight value
  gradient      = How much this weight contributed to the error
  learning_rate = How much to adjust (typically 0.001)
  new_weight    = Updated weight (should reduce future errors)
```

---

## Visualizing Weight Changes Over Time

```
Epoch 1:  Loss = 0.6,  Weights = [0.123, 0.567, ...]
          Error is high, adjust weights significantly

Epoch 2:  Loss = 0.45, Weights = [0.120, 0.564, ...]
          Better! But still adjust

Epoch 3:  Loss = 0.30, Weights = [0.118, 0.561, ...]
          Even better!

Epoch 4:  Loss = 0.15, Weights = [0.117, 0.560, ...]
          Good!

Epoch 5:  Loss = 0.08, Weights = [0.116, 0.559, ...]
          Very good!
```

The weights gradually shift to minimize prediction errors.

---

## Accessing Weights in Code

```python
# After training the scorer
qa_system.train_scorer(training_questions, training_docs, training_labels)

# Access all weights
for name, param in qa_system.scorer.named_parameters():
    print(f"{name}: {param.shape}")
    print(param)

# Output example:
# network.0.weight: torch.Size([128, 768])
# tensor([[ 0.1234, -0.4567,  0.7891, ...],
#         [ 0.5678,  0.8901, -0.1234, ...],
#         ...])
#
# network.0.bias: torch.Size([128])
# tensor([ 0.0123, -0.0456,  0.0789, ...])
#
# network.3.weight: torch.Size([64, 128])
# ...
```

---

## Key Points

1. **Weights are automatically created** - You don't manually write them, PyTorch creates them when you create `nn.Linear()` layers

2. **Weights start random** - Before training, weights have random values

3. **Training updates weights** - Each `optimizer.step()` adjusts all weights slightly

4. **More epochs = more updates** - After 5 epochs, weights have been adjusted 5 times

5. **Frozen after training** - During prediction (inference), weights don't change

---

## Real-World Analogy: Tuning a Radio

```
Radio has knobs (weights) that control the frequency.

Initial state: Knobs set randomly
  → Tuned to wrong station (lots of static)
  → Error is high

Adjustment 1: Turn knobs based on what you hear
  → Getting closer to the station
  → Error is smaller

Adjustment 2: Fine-tune knobs more
  → Almost there
  → Error is even smaller

After many adjustments:
  → Perfect signal!
  → Error is zero
  → Knobs are now set correctly
```

Similarly, neural network weights start random and get adjusted during training until they produce correct predictions.
