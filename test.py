import torch

if __name__ == '__main__':
    # Check PyTorch version
    pytorch_version = torch.__version__
    print(f"PyTorch version: {pytorch_version}")

    # Check CUDA version
    cuda_version = torch.version.cuda
    print(f"CUDA version: {cuda_version}")

    # Check if CUDA is available and the CUDA device being used
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        cuda_device = torch.cuda.get_device_name(0)
        print(f"CUDA device: {cuda_device}")