import torch


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def vertical_edge_filter()-> torch.Tensor:
    return torch.tensor(
        [ [1, 0 , -1],
        [1, 0, -1],
        [1,0,-1] ], dtype = torch.float32, device = DEVICE
    )

def horizontal_edge_filter() -> torch.Tensor:
    vertical_kernel = vertical_edge_filter()
    return vertical_kernel.t()

def sobel_filter() -> torch.Tensor:
    return torch.tensor(
        [[1, 0, -1],
         [2, 0, -2],
         [1, 0, -1]], dtype=torch.float32, device=DEVICE
    )
def scharr_filter() -> torch.Tensor:
    return torch.tensor(
        [[3, 0, -3],
         [10, 0, -10],
         [3, 0, -3]], dtype=torch.float32, device=DEVICE
    )
