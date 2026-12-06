"""
Examples of torch.tensor usage
Demonstrates how to create and work with PyTorch tensors
"""

import torch
import numpy as np

print("=" * 60)
print("TORCH.TENSOR EXAMPLES")
print("=" * 60)

# ============================================================================
# Example 1: Convert Python List to Tensor
# ============================================================================
print("\n1. CONVERT PYTHON LIST TO TENSOR")
print("-" * 60)

my_list = [1, 2, 3, 4, 5]
tensor_1d = torch.tensor(my_list)
print(f"List: {my_list}")
print(f"Tensor: {tensor_1d}")
print(f"Shape: {tensor_1d.shape}")
print(f"Data type: {tensor_1d.dtype}")


# ============================================================================
# Example 2: Create 2D Tensor (Matrix)
# ============================================================================
print("\n2. CREATE 2D TENSOR (MATRIX)")
print("-" * 60)

matrix_data = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
tensor_2d = torch.tensor(matrix_data)
print(f"Data:\n{matrix_data}")
print(f"Tensor:\n{tensor_2d}")
print(f"Shape: {tensor_2d.shape}")  # (3, 3)


# ============================================================================
# Example 3: Specify Data Type
# ============================================================================
print("\n3. SPECIFY DATA TYPE")
print("-" * 60)

# Float 32 (most common for neural networks)
float_tensor = torch.tensor([1.5, 2.3, 3.7], dtype=torch.float32)
print(f"Float32 tensor: {float_tensor}")
print(f"Type: {float_tensor.dtype}")

# Integer
int_tensor = torch.tensor([1, 2, 3], dtype=torch.int64)
print(f"\nInt64 tensor: {int_tensor}")
print(f"Type: {int_tensor.dtype}")

# Float 64 (double precision)
double_tensor = torch.tensor([1.5, 2.3, 3.7], dtype=torch.float64)
print(f"\nFloat64 tensor: {double_tensor}")
print(f"Type: {double_tensor.dtype}")


# ============================================================================
# Example 4: Convert NumPy Array to Tensor
# ============================================================================
print("\n4. CONVERT NUMPY ARRAY TO TENSOR")
print("-" * 60)

numpy_array = np.array([[1, 2, 3], [4, 5, 6]])
tensor_from_numpy = torch.tensor(numpy_array, dtype=torch.float32)
print(f"NumPy array:\n{numpy_array}")
print(f"PyTorch tensor:\n{tensor_from_numpy}")


# ============================================================================
# Example 5: Move Tensor to GPU or CPU
# ============================================================================
print("\n5. MOVE TENSOR TO DEVICE (GPU/CPU)")
print("-" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Available device: {device}")

data = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
print(f"Tensor on CPU: {data.device}")

# Move to device (GPU if available, otherwise CPU)
data_on_device = data.to(device)
print(f"Tensor moved to: {data_on_device.device}")


# ============================================================================
# Example 6: Embedding Scenario (like in your code)
# ============================================================================
print("\n6. EMBEDDING SCENARIO (YOUR USE CASE)")
print("-" * 60)

# Simulating embeddings (like in RetrievalDataset)
embedding_1 = [0.1, 0.2, 0.3, 0.4]  # Question embedding (384 dims in real code)
embedding_2 = [0.5, 0.6, 0.7, 0.8]  # Document embedding

# Convert to tensor
emb1_tensor = torch.tensor(embedding_1, dtype=torch.float32)
emb2_tensor = torch.tensor(embedding_2, dtype=torch.float32)

print(f"Question embedding: {emb1_tensor}")
print(f"Document embedding: {emb2_tensor}")

# Concatenate them (like combining question + document)
combined = torch.cat([emb1_tensor, emb2_tensor], dim=-1)
print(f"Combined (concatenated): {combined}")
print(f"Combined shape: {combined.shape}")  # (8,) instead of (4,)


# ============================================================================
# Example 7: Labels for Training (Binary Classification)
# ============================================================================
print("\n7. LABELS FOR TRAINING")
print("-" * 60)

# Relevance labels: 1 = relevant, 0 = not relevant
labels = [1, 0, 1, 1, 0]
label_tensor = torch.tensor(labels, dtype=torch.float32)
print(f"Labels list: {labels}")
print(f"Labels tensor: {label_tensor}")
print(f"Type: {label_tensor.dtype}")


# ============================================================================
# Example 8: Batch Processing
# ============================================================================
print("\n8. BATCH PROCESSING (MULTIPLE SAMPLES)")
print("-" * 60)

# Multiple embeddings (like a batch)
batch_embeddings = [
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9]
]

batch_tensor = torch.tensor(batch_embeddings, dtype=torch.float32)
print(f"Batch embeddings:\n{batch_tensor}")
print(f"Shape: {batch_tensor.shape}")  # (3, 3) = 3 samples of 3 dims each
print(f"First sample: {batch_tensor[0]}")
print(f"Second sample: {batch_tensor[1]}")


# ============================================================================
# Example 9: Operations on Tensors (Fast)
# ============================================================================
print("\n9. OPERATIONS ON TENSORS (VECTORIZED)")
print("-" * 60)

tensor_a = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
tensor_b = torch.tensor([5, 6, 7, 8], dtype=torch.float32)

# Element-wise multiplication
product = tensor_a * tensor_b
print(f"Tensor A: {tensor_a}")
print(f"Tensor B: {tensor_b}")
print(f"A * B: {product}")

# Element-wise addition
sum_result = tensor_a + tensor_b
print(f"A + B: {sum_result}")

# Dot product (like cosine similarity calculation)
dot = torch.dot(tensor_a, tensor_b)
print(f"Dot product: {dot}")


# ============================================================================
# Example 10: Common PyTorch Operations
# ============================================================================
print("\n10. COMMON OPERATIONS")
print("-" * 60)

t = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32)

print(f"Tensor: {t}")
print(f"Sum: {t.sum()}")
print(f"Mean: {t.mean()}")
print(f"Max: {t.max()}")
print(f"Min: {t.min()}")
print(f"Norm (magnitude): {torch.norm(t)}")


# ============================================================================
# Example 11: Unsqueeze (Add Dimension)
# ============================================================================
print("\n11. UNSQUEEZE (ADD BATCH DIMENSION)")
print("-" * 60)

embedding = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
print(f"Original embedding shape: {embedding.shape}")  # (3,)

# Add batch dimension
batch_embedding = embedding.unsqueeze(0)
print(f"After unsqueeze(0) shape: {batch_embedding.shape}")  # (1, 3)
print(f"Value: {batch_embedding}")


# ============================================================================
# Example 12: No Gradients (torch.no_grad)
# ============================================================================
print("\n12. NO GRADIENTS CONTEXT")
print("-" * 60)

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
print(f"X with gradients: requires_grad={x.requires_grad}")

# Inside no_grad, PyTorch doesn't compute gradients (faster, less memory)
with torch.no_grad():
    y = x * 2
    print(f"Y (inside no_grad): requires_grad={y.requires_grad}")

print(f"Y (outside no_grad): {y}")

print("\n" + "=" * 60)
print("All examples completed!")
print("=" * 60)
