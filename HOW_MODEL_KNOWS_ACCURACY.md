# How Does the Model Know If It's Accurate?

## The Answer: Loss Function

The model knows if it's accurate through the **loss function**. The loss is a **number that tells the model how wrong it was**.

```
Loss = Feedback Signal

Low loss (0.05)   → "You were right!"     ✓ Accurate
Medium loss (0.5) → "You were okay"       ~ Somewhat accurate
High loss (0.9)   → "You were very wrong" ✗ Inaccurate
```

---

## Understanding Loss with Real Numbers

### Example 1: Perfect Prediction

```python
predicted_score = 0.95  (model thinks: 95% relevant)
true_label = 1.0        (ground truth: IS relevant)

loss = criterion(predicted_score, true_label)
# Loss ≈ 0.05  ← Very low = Model was RIGHT
```

### Example 2: Bad Prediction

```python
predicted_score = 0.3   (model thinks: 30% relevant)
true_label = 1.0        (ground truth: IS relevant)

loss = criterion(predicted_score, true_label)
# Loss ≈ 0.92  ← High = Model was WRONG
```

### Example 3: Opposite Prediction

```python
predicted_score = 0.1   (model thinks: 10% relevant)
true_label = 0.0        (ground truth: NOT relevant)

loss = criterion(predicted_score, true_label)
# Loss ≈ 0.1   ← Low = Model was RIGHT (but barely)
```

---

## Loss Function in Code

### Binary Cross-Entropy Loss (Used in RetrievalScorer)

```python
import torch
import torch.nn as nn

criterion = nn.BCELoss()  # Binary Cross-Entropy

# Scenario: One question-document pair
predicted = torch.tensor([0.4])  # Model predicts: 40% relevant
truth = torch.tensor([1.0])      # Ground truth: IS relevant (100%)

loss = criterion(predicted, truth)
print(f"Loss: {loss:.4f}")  # 0.9163

# Interpretation:
# - Predicted 0.4 when truth was 1.0
# - Loss of 0.92 says "you were very wrong"
# - Model needs to increase its prediction next time
```

---

## How the Model Uses Loss to Learn

### The Training Loop: Step by Step

```
Epoch 1:
  Prediction: 0.4
  Truth: 1.0
  Loss: 0.92
  Action: "I was way off! Increase my weights"

Epoch 2:
  Prediction: 0.6  (better!)
  Truth: 1.0
  Loss: 0.72
  Action: "Still too low. Increase more"

Epoch 3:
  Prediction: 0.8  (even better!)
  Truth: 1.0
  Loss: 0.36
  Action: "Getting close. Keep going"

Epoch 4:
  Prediction: 0.9  (almost there!)
  Truth: 1.0
  Loss: 0.11
  Action: "Very close now"

Epoch 5:
  Prediction: 0.98  (nearly perfect!)
  Truth: 1.0
  Loss: 0.02
  Action: "Done!"
```

**Notice:** Loss decreases each time the model improves!

---

## Real Training Example

### A Complete Training Session

```python
import torch
import torch.nn as nn
from torch.optim import Adam

# Create a simple network
network = nn.Sequential(
    nn.Linear(768, 128),
    nn.ReLU(),
    nn.Linear(128, 1),
    nn.Sigmoid()
)

optimizer = Adam(network.parameters(), lr=0.001)
criterion = nn.BCELoss()

print("Training Progress:\n")
print("Epoch | Pred1 | Pred2 | Pred3 | Pred4 | Loss")
print("------|-------|-------|-------|-------|-------")

for epoch in range(5):
    # Create batch of 4 samples
    input_data = torch.randn(4, 768)
    true_labels = torch.tensor([1.0, 0.0, 1.0, 0.0])  # Ground truth

    # Forward pass: make predictions
    predicted = network(input_data).squeeze()

    # Calculate loss: how wrong were we?
    loss = criterion(predicted, true_labels)

    # Print progress
    preds = predicted.detach().numpy()
    print(f"{epoch+1:5} | {preds[0]:.3f} | {preds[1]:.3f} | {preds[2]:.3f} | {preds[3]:.3f} | {loss:.4f}")

    # Backward pass: calculate gradients
    optimizer.zero_grad()
    loss.backward()

    # Update: adjust weights based on loss
    optimizer.step()

print("\n✓ Loss decreased - Model learned!")
```

**Output would look like:**

```
Epoch | Pred1 | Pred2 | Pred3 | Pred4 | Loss
------|-------|-------|-------|-------|-------
    1 | 0.523 | 0.481 | 0.512 | 0.489 | 0.7234
    2 | 0.634 | 0.371 | 0.628 | 0.389 | 0.6821
    3 | 0.743 | 0.291 | 0.745 | 0.298 | 0.5932
    4 | 0.821 | 0.213 | 0.834 | 0.209 | 0.4521
    5 | 0.892 | 0.142 | 0.901 | 0.138 | 0.3104

✓ Loss decreased - Model learned!
```

Notice:

- **Pred1 and Pred3** (should be 1.0) → Increasing: 0.52 → 0.89 ✓
- **Pred2 and Pred4** (should be 0.0) → Decreasing: 0.48 → 0.14 ✓
- **Loss** (accuracy metric) → Decreasing: 0.72 → 0.31 ✓

---

## In Your RetrievalScorer Training

### The Complete Training Loop

```python
# From wiki_qa_model.py

for epoch in range(epochs):  # Train multiple times through data
    total_loss = 0

    for batch in loader:  # Process each batch
        optimizer.zero_grad()

        # STEP 1: Make predictions
        scores = self.scorer(batch["question_embedding"], batch["doc_embedding"])
        # scores: [0.6, 0.3, 0.8, 0.2, ...]
        # What the model thinks (0-1 relevance)

        # STEP 2: Compare to ground truth
        loss = criterion(scores, batch["label"])
        # batch["label"]: [1, 0, 1, 0, ...]
        # What's actually true
        #
        # loss tells us: "How different are predictions from truth?"
        # - Low loss: predictions match truth ✓
        # - High loss: predictions don't match truth ✗

        # STEP 3: Calculate how to improve
        loss.backward()  # "Which weights caused this error?"

        # STEP 4: Adjust weights based on loss
        optimizer.step()  # "Change weights to reduce loss"

        total_loss += loss.item()

    # Print progress
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

# Expected output:
# Epoch 1/5 - Loss: 0.6234  ← High loss, model not trained
# Epoch 2/5 - Loss: 0.5103  ← Better!
# Epoch 3/5 - Loss: 0.3921  ← Better!
# Epoch 4/5 - Loss: 0.2456  ← Better!
# Epoch 5/5 - Loss: 0.1234  ← Much better!
```

**Key Points:**

1. **Loss is calculated** using ground truth labels
2. **Loss tells the model** how wrong it was
3. **Gradients are computed** from loss
4. **Weights are updated** to reduce loss
5. **Lower loss = Model learning correctly**

---

## Loss vs Accuracy

### They're Different Things

**Loss (Training):**

- Measured during training
- Used to update weights
- Specific number: 0.45
- Lower is better

**Accuracy (Testing):**

- Measured on new data
- Shows real-world performance
- Percentage: 92%
- Higher is better

```python
# During training
loss = 0.35  # Loss on training data

# During testing (on new data)
accuracy = 0.92  # 92% of predictions correct
```

---

## Why Loss Decreases

### The Mathematics Behind It

```
Prediction: P = 0.4
Ground Truth: T = 1.0
Error: E = P - T = -0.6

Loss = Binary Cross-Entropy
     = -(T * log(P) + (1-T) * log(1-P))
     = -(1 * log(0.4) + 0 * log(0.6))
     = -log(0.4)
     = 0.92

Gradient tells us:
"To reduce loss, increase P"

After update:
Prediction: P = 0.6
Loss = 0.72  ← Lower than before!
```

Each update **reduces loss** until model converges.

---

## Real World Example: On-Call Agent

### Training on Incident Data

```python
# Training data for on-call agent
incidents = [
    {
        "question": "Database timeout",
        "doc": "Database Administration Guide",
        "label": 1  # Relevant
    },
    {
        "question": "Database timeout",
        "doc": "Python Programming",
        "label": 0  # Not relevant
    },
]

# Training process
for epoch in range(5):
    for incident in incidents:
        # Model predicts relevance
        pred = model(incident["question"], incident["doc"])

        # Compare to ground truth
        loss = criterion(pred, incident["label"])

        print(f"Incident: {incident['question']}")
        print(f"  Predicted: {pred:.2f}")
        print(f"  Truth: {incident['label']}")
        print(f"  Loss: {loss:.4f}")

        # Update weights
        loss.backward()
        optimizer.step()

# Output:
# Epoch 1: Loss: 0.65 → "Model doesn't know yet"
# Epoch 2: Loss: 0.52 → "Learning..."
# Epoch 3: Loss: 0.38 → "Getting better..."
# Epoch 4: Loss: 0.21 → "Almost there..."
# Epoch 5: Loss: 0.08 → "Model learned!"

# Now when asked "Database timeout", model correctly identifies
# relevant docs because it learned from loss signal
```

---

## Visualizing Loss Over Time

### What Healthy Training Looks Like

```
Loss
^
|     ●  Epoch 1
|      ●●
|        ●●
|          ●●
|            ●●
|              ●●
|                ●●
|                  ●●
|                    ●●
|                      ●●
|                        ● ← Epoch 5 (Converged!)
+----------------------------> Epochs

Loss decreases = Model learning correctly
```

### Bad Training (Loss Not Decreasing)

```
Loss
^
|     ●●●●●●●●●●●
|  ← Stuck at same loss = Not learning
|     (Problem with learning rate or data)
+----------------------------> Epochs
```

---

## Key Concepts

### 1. Loss is Feedback

```python
# Loss is like a report card
Loss 0.05  → A+ grade (nearly perfect)
Loss 0.20  → B grade (good)
Loss 0.50  → C grade (okay)
Loss 0.80  → F grade (bad)
```

### 2. Gradients Come From Loss

```python
loss.backward()  # Uses calculus to find:
                 # "Which weights caused this loss?"
                 # "How much should we change each weight?"
```

### 3. Optimizer Uses Gradients

```python
optimizer.step()  # Adjusts weights to reduce loss
                  # new_weight = old_weight - (learning_rate × gradient)
```

### 4. Training = Loss Minimization

```python
# The entire goal of training is to minimize loss
# Lower loss = Model is more accurate
# Loss ≈ 0 = Model is perfect
```

---

## Checklist: Signs of Good Training

✅ **Loss decreases each epoch** - Model is learning
✅ **Loss plateaus eventually** - Model has converged
✅ **Loss stays positive** - Normal behavior
✅ **Loss doesn't spike up** - Training is stable

❌ **Loss stays constant** - Not learning
❌ **Loss increases** - Learning rate too high
❌ **Loss goes to NaN** - Numerical instability

---

## Summary

| Concept             | Meaning                                  |
| ------------------- | ---------------------------------------- |
| **Loss**            | Number measuring how wrong the model was |
| **Low Loss**        | Model made good predictions              |
| **High Loss**       | Model made bad predictions               |
| **Decreasing Loss** | Model is learning                        |
| **Loss Function**   | Calculates how accurate the model is     |
| **Gradient**        | Direction to adjust weights (from loss)  |
| **Optimizer**       | Uses gradients to update weights         |

---

## The Big Picture

```
1. Model makes prediction
         ↓
2. Compare to ground truth
         ↓
3. Calculate loss (error)
         ↓
4. Loss tells us: "Here's how wrong you were"
         ↓
5. Use loss to calculate gradients
         ↓
6. Use gradients to update weights
         ↓
7. Next iteration: Loss is lower = Model improved!
         ↓
Repeat until loss is very small = Model is accurate!
```

**The model doesn't "think" it's accurate. It MEASURES accuracy through loss, then adjusts to reduce loss.**

That's how it learns! 🎯
