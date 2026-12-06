# Understanding Loss Functions (Criterion) in PyTorch

## What is Criterion?

**Criterion** = **Loss Function** = A mathematical formula that measures how wrong your model's predictions are.

```python
import torch.nn as nn

criterion = nn.BCELoss()  # We use this for our on-call system
loss = criterion(predicted, ground_truth)
```

---

## The Three Most Common Loss Functions

### 1. Mean Squared Error (MSE) - For Continuous Numbers

**Used when:** Predicting a continuous number (price, temperature, distance)

**Formula:**
```
Loss = (1/N) × Σ(y - ŷ)²

Where:
  N = number of samples
  y = actual target value
  ŷ = model's prediction
```

**Example:**
```python
import torch
import torch.nn as nn

criterion = nn.MSELoss()

# Predicting house prices
predicted_prices = torch.tensor([250000.0, 320000.0, 180000.0])
actual_prices = torch.tensor([240000.0, 330000.0, 175000.0])

loss = criterion(predicted_prices, actual_prices)
# Loss = average of squared differences
```

**When to use:**
- Predicting exact quantities
- Errors matter on a scale (off by 10 worse than off by 2)
- ❌ NOT for yes/no classification

---

### 2. Binary Cross-Entropy (BCE) - For Yes/No Decisions

**Used when:** Predicting one of two choices (relevant/not relevant, 1/0)

**Formula:**
```
Loss = -(1/N) × Σ[y·log(p) + (1-y)·log(1-p)]

Where:
  y = ground truth (0 or 1)
  p = predicted probability (0 to 1)
  log = natural logarithm
```

**Example:**
```python
import torch
import torch.nn as nn

criterion = nn.BCELoss()

# Is this document relevant? (1 = yes, 0 = no)
predicted_scores = torch.tensor([0.95, 0.3, 0.1, 0.8])
ground_truth = torch.tensor([1.0, 0.0, 0.0, 1.0])

loss = criterion(predicted_scores, ground_truth)

# Breakdown:
# pred=0.95, truth=1.0: loss = -log(0.95) ≈ 0.05  ✓ Good!
# pred=0.3,  truth=0.0: loss = -log(1-0.3) ≈ 0.36 ✗ Bad
# pred=0.1,  truth=0.0: loss = -log(1-0.1) ≈ 0.11 ✓ Good!
# pred=0.8,  truth=1.0: loss = -log(0.8) ≈ 0.22  ~ Okay
```

**When to use:**
- Binary classification (yes/no, relevant/not relevant)
- Multi-label classification (multiple independent yes/no decisions)
- ✅ **This is what we use in our on-call system!**

---

### 3. Cross-Entropy Loss - For Multiple Categories

**Used when:** Choosing one category from 3+ options

**Formula:**
```
Loss = -(1/N) × Σ log(e^z_c / Σe^z_j)

Where:
  z_c = model's raw score for correct class
  z_j = model's raw score for all classes
```

**Example:**
```python
import torch
import torch.nn as nn

criterion = nn.CrossEntropyLoss()

# Classify ticket into 3 categories: [Billing, Technical, Shipping]
# Output from model: 3 raw scores per ticket
predictions = torch.tensor([
    [2.0, 0.5, -1.0],   # Ticket 1 (probably Billing)
    [-0.5, 3.2, 0.1],   # Ticket 2 (probably Technical)
    [0.1, 0.2, 2.5]     # Ticket 3 (probably Shipping)
])

# Ground truth: which category is it really?
# 0=Billing, 1=Technical, 2=Shipping
ground_truth = torch.tensor([0, 1, 2])

loss = criterion(predictions, ground_truth)
```

**When to use:**
- Choosing ONE category from many (not multiple at once)
- Language modeling (pick 1 word from vocabulary)
- Ticket classification (pick 1 type)
- ❌ NOT for independent yes/no decisions

---

## Quick Decision Guide: Which Loss Function?

| Predicting... | Use This | Model Output | Target Format | Example |
|---|---|---|---|---|
| **Continuous number** | `nn.MSELoss()` | 1 number | Float | Temperature: 72.5°F |
| **Single yes/no** | `nn.BCELoss()` | 1 probability (0-1) | 0.0 or 1.0 | Relevant? Yes/No |
| **Multiple yes/no** | `nn.BCELoss()` | C probabilities | Multi-hot vector | Tags: ["urgent", "bug"] |
| **One of many** | `nn.CrossEntropyLoss()` | C raw scores | Class index | Ticket type: 2 (Technical) |

---

## For Your On-Call System: Why BCELoss?

```python
# Your problem:
# "Is this document relevant to this incident question?"
# Answer: YES (1) or NO (0)

# That's binary classification → Use BCELoss!

criterion = nn.BCELoss()

# During training:
for batch in loader:
    # Model outputs probabilities (0-1)
    predictions = model(questions, documents)  # [0.95, 0.2, 0.8, ...]
    
    # Ground truth labels
    labels = batch["label"]  # [1, 0, 1, ...]
    
    # Calculate how wrong we were
    loss = criterion(predictions, labels)
    
    # Update model based on loss
    loss.backward()
    optimizer.step()
```

---

## Understanding BCE Loss Formula in Detail

### Case 1: Truth is 1 (Document IS Relevant)

```
Loss = -log(predicted_probability)

If predicted = 0.95:  loss = -log(0.95) ≈ 0.051  ✓ Low loss = good!
If predicted = 0.70:  loss = -log(0.70) ≈ 0.357  ~ Okay
If predicted = 0.50:  loss = -log(0.50) ≈ 0.693  ✗ Bad
If predicted = 0.10:  loss = -log(0.10) ≈ 2.303  ✗✗ Very bad!
If predicted = 0.01:  loss = -log(0.01) ≈ 4.605  ✗✗✗ Terrible!
```

**Key insight:** As your prediction gets further from 1, loss increases exponentially!

### Case 2: Truth is 0 (Document is NOT Relevant)

```
Loss = -log(1 - predicted_probability)

If predicted = 0.05:  loss = -log(0.95) ≈ 0.051  ✓ Low loss = good!
If predicted = 0.30:  loss = -log(0.70) ≈ 0.357  ~ Okay
If predicted = 0.50:  loss = -log(0.50) ≈ 0.693  ✗ Bad
If predicted = 0.90:  loss = -log(0.10) ≈ 2.303  ✗✗ Very bad!
If predicted = 0.99:  loss = -log(0.01) ≈ 4.605  ✗✗✗ Terrible!
```

**Key insight:** Confident wrong predictions are heavily penalized!

---

## Why BCE is Better Than Simple Subtraction

```python
import torch
import torch.nn as nn

criterion = nn.BCELoss()

print("Predicted | Truth | Simple |  BCE  | Which Penalizes More?")
print("          |       | Subtract| Loss  |")
print("─" * 60)

predictions = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]

for pred in predictions:
    truth = 1.0
    
    # Simple subtraction
    simple = abs(pred - truth)
    
    # BCELoss
    pred_t = torch.tensor([pred])
    truth_t = torch.tensor([truth])
    bce = criterion(pred_t, truth_t).item()
    
    print(f"  {pred:.2f}    |  {truth} | {simple:.4f}   | {bce:.4f} | {'BCE' if bce > simple else 'Simple'}")

# Output:
# Predicted | Truth | Simple | BCE  | Which Penalizes More?
# ─────────────────────────────────────────────────────────
#   0.10    |  1.0  | 0.9000 | 2.3026 | BCE
#   0.30    |  1.0  | 0.7000 | 1.2040 | BCE
#   0.50    |  1.0  | 0.5000 | 0.6931 | BCE
#   0.70    |  1.0  | 0.3000 | 0.3567 | BCE
#   0.90    |  1.0  | 0.1000 | 0.1054 | BCE
#   0.99    |  1.0  | 0.0100 | 0.0100 | Simple

print("\nNotice:")
print("BCE heavily penalizes extreme errors (0.1 vs 1.0)")
print("Simple subtraction treats all errors linearly")
print("BCE forces model to be CONFIDENT when right!")
```

---

## Real Numbers: Training Your Scorer

```python
import torch
import torch.nn as nn

criterion = nn.BCELoss()

print("Training Progress (BCE Loss Decreasing):\n")
print("Epoch | Pred1 | Pred2 | Pred3 | Pred4 | Average Loss")
print("─" * 55)

# Simulate 5 training epochs
for epoch in range(1, 6):
    # Simulated predictions getting better each epoch
    predictions = torch.tensor([
        0.3 + (epoch * 0.15),   # Getting closer to 1.0
        0.2 + (epoch * 0.08),   # Getting closer to 0.0
        0.1 + (epoch * 0.18),   # Getting closer to 1.0
        0.6 + (epoch * 0.08),   # Getting closer to 1.0
    ])
    
    ground_truth = torch.tensor([1.0, 0.0, 1.0, 1.0])
    
    loss = criterion(predictions, ground_truth)
    avg_loss = loss.item()
    
    preds = predictions.tolist()
    print(f"{epoch:5} | {preds[0]:.2f}  | {preds[1]:.2f}  | {preds[2]:.2f}  | {preds[3]:.2f}  | {avg_loss:.4f}")

# Output shows loss DECREASING = model LEARNING ✓
```

---

## Common Mistakes

### ❌ Mistake 1: Using Wrong Loss for Your Task

```python
# Wrong: Predicting yes/no, using MSELoss
predicted = torch.tensor([0.8])  # Probability
truth = torch.tensor([1.0])      # 0 or 1
loss = nn.MSELoss()(predicted, truth)
# This works technically, but BCE is better for this!

# Right: Using BCELoss for yes/no
loss = nn.BCELoss()(predicted, truth)
# Designed for this exact problem
```

### ❌ Mistake 2: Double Sigmoid

```python
# Wrong: If using BCEWithLogitsLoss, model shouldn't have Sigmoid!
model = nn.Sequential(
    nn.Linear(768, 128),
    nn.ReLU(),
    nn.Linear(128, 1),
    nn.Sigmoid()  # ❌ Don't do this!
)

criterion = nn.BCEWithLogitsLoss()  # Already has Sigmoid inside!

# Right: Use raw logits with BCEWithLogitsLoss
model = nn.Sequential(
    nn.Linear(768, 128),
    nn.ReLU(),
    nn.Linear(128, 1)  # ✓ No Sigmoid
)

criterion = nn.BCEWithLogitsLoss()  # Sigmoid is built in
```

### ❌ Mistake 3: Wrong Target Format

```python
# Wrong: One-hot encoding with CrossEntropyLoss
targets = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # One-hot
loss = nn.CrossEntropyLoss()(logits, targets)
# CrossEntropyLoss expects class indices, not one-hot!

# Right: Pass class indices directly
targets = torch.tensor([0, 1, 2])  # 0, 1, or 2
loss = nn.CrossEntropyLoss()(logits, targets)
```

---

## Decision Flowchart

```
What is your model predicting?
│
├─→ A continuous number (temperature, price)?
│   └─→ Use nn.MSELoss()
│
├─→ Yes/No or multiple independent yes/no tags?
│   └─→ Use nn.BCELoss()  ← We use this!
│
└─→ One category from many (mutually exclusive)?
    └─→ Use nn.CrossEntropyLoss()
```

---

## For Your On-Call System

```python
from wiki_qa_model import WikiQASystem
import torch.nn as nn

# Your system
qa_system = WikiQASystem()

# Your loss function (defined internally)
# criterion = nn.BCELoss()  # This is used in training_scorer()

# Why BCE?
# - Question: "Is this doc relevant?"
# - Answer: YES (1) or NO (0)
# - That's binary → BCE is perfect!

# Training
qa_system.train_scorer(
    questions=[...],
    documents=[...],
    labels=[1, 0, 1, ...],  # Binary labels
    epochs=5
)
# Internally: criterion = nn.BCELoss()
#            loss = criterion(predictions, labels)
#            loss.backward()  # Update weights
```

---

## Summary

| Concept | Meaning |
|---------|---------|
| **Criterion** | Loss function that measures prediction error |
| **Loss Value** | Number showing how wrong predictions are (lower = better) |
| **nn.MSELoss()** | For continuous numbers (temperature, price) |
| **nn.BCELoss()** | For yes/no decisions (relevant/not relevant) ✅ We use this |
| **nn.CrossEntropyLoss()** | For one of many categories |
| **Loss decreasing** | Model is learning ✓ |
| **Loss high** | Model is very wrong ✗ |

**Simple version:** Choose your loss function based on what yes/no question you're answering. For "Is this relevant?" → Use BCELoss. 🎯
