"""
The matrix property is that the transpose of a matrix product has a simpler form where A and B
is a matrix then (A*B).T = B.T * A.T
We will verify this using both square and non-square matrix
Because based on this property vector dot product is commutative

"""
import torch

# for square matrix
square_mat = torch.randint(1, 15, (3,3), dtype =torch.int64)
print(square_mat)

A = torch.randint_like(square_mat, 10, 100, dtype = torch.int64)
B = torch.randint_like(square_mat, 1, 9, dtype = torch.int64)

print("check if the matrix property is correct for square matrix: ")
print(torch.equal(torch.matmul(A, B).T, torch.matmul(B.T,A.T)))


# for non-square matrix but of course matrix that can be multiplied
new_A = torch.randint(1,100,(3,4))
new_B = torch.randint(1,20,(4,3))
print("check if the matrix property is correct for non-square matrix: ")
print( torch.equal((new_A @ new_B).T, (new_B.T @ new_A.T)) )