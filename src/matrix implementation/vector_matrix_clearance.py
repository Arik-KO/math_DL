"""
In math normally vectors are considered as a column matrix where Nc = 1 and Nr > 1.
But in programming language, we have several options to represent vector.
If 1D array then context will be different, for 2D array it will be different.
We will be testing and checking these concepts in this script.

"""

import torch

# vectors inner and outer product implementation

vector_A = torch.tensor([
    [2], [-4], [6]
], dtype = torch.float32)
print(f"size of vector A is : {vector_A.shape}")

vector_B = torch.rand_like(vector_A)
print(f"size of vector B is: {vector_B.shape}")

# a inner b = a.T @ b
# a outer b = a @ b.T

inner_product = vector_A.t() @ vector_B
print(f"the size of inner product is: {inner_product.squeeze().shape}")

outer_product = vector_A @ vector_B.t()
print(f"the size of outer product is: {outer_product.shape}")

# what if we used 1D array
vec_A = torch.tensor([2,4,-6], dtype = torch.float32)
vec_B = torch.tensor([5,65,-7], dtype = torch.float32)

print(f"size of vec_A represented as 1D array is: {vec_A.shape}")
print(f"size of vec_B represented as 1D array is : {vec_B.shape}")

new_inner = torch.dot(vec_A, vec_B)
print(f"size of the inner product of array represented vector is: {new_inner.shape}")
print(new_inner)

# for outer product calculation we need to use unsqueeze method or reshape to calculate

new_outer = torch.matmul(vec_A.unsqueeze(1), vec_B.unsqueeze(0) )
print(f"size of the outer product of array represented vector is: {new_outer.shape}")
print(new_outer)