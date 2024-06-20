import torch
import sys

# Check if CUDA is available and print the CUDA version
print("CUDA is available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
else:
    print("CUDA not found")

# Print the installation path of PyTorch
print("PyTorch installation path:", torch.__path__)

# Print the Python version
print("Python version:", sys.version)
