import torch
import math
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def valid_convolution(image_matrix : torch.Tensor, kernel_mat : torch.Tensor, s:int, p:int) -> torch.Tensor:
    h, w = image_matrix.shape
    k = kernel_mat.shape[-1]

    row = 0
    col = 0
    conv_matrix = torch.zeros(
        math.floor( (h - k+ (2*p))/s) + 1, math.floor( (w - k + (2*p))/s) + 1, dtype = torch.float32, device = DEVICE
    )

    while True:
        if row+k <= h:
            if col + k <= w:
                conv_matrix[row,col] = torch.sum(image_matrix[row: row+k, col:col+k] * kernel_mat)
                col += s
            else:
                row += s
                col = 0


        if row + k > h:
            return conv_matrix

