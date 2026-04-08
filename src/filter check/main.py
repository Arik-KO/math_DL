from kernal import *
from valid_conv_operation import valid_convolution



def main():
    ver_kernel = vertical_edge_filter()

    hor_kernel = horizontal_edge_filter()

    schar = scharr_filter()

    sobel = sobel_filter()

    random_mat = torch.rand( (8, 8), dtype = torch.float32, device = DEVICE)

    print(f"checking the result of using vertical kernal on a random matrix:"
          f"{valid_convolution(random_mat, ver_kernel, s = 1, p = 0)}")

if __name__ == "__main__":
    main()