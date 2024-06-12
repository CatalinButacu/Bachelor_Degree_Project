import os

import torch
import numpy as np
from PIL import Image

def sys_info():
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

if __name__ == '__main__':
    #joints = np.load(r'D:\Facultate\Diploma\samples\npy\joint.npy', allow_pickle=True)
    #np.savetxt(r'D:\Facultate\Diploma\samples\joint.txt', joints, fmt='%.0f')
    depth_path = r"E:\Licentza\RH20T\UR5\RH20T_cfg4\task_0001_user_0010_scene_0001_cfg_0004\cam_104122062823\depth_1631341193866.jpg"
    depth = np.array(Image.open(depth_path).convert("L"), dtype=np.float32)
    color_path = r"E:\Licentza\RH20T\UR5\RH20T_cfg4\task_0001_user_0010_scene_0001_cfg_0004\cam_104122062823\color_1631341193866.jpg"
    color = np.array(Image.open(color_path), dtype=np.float32)

    depth = np.expand_dims(depth, axis=2)

    #assert color.shape[:2] == depth.shape
    # crop
    infra = depth[:360, :, :]
    depth = depth[360:, :, :]

    assert color.shape[:1] == infra.shape[:1]
    assert color.shape[:1] == depth.shape[:1]

    image = np.concatenate((color, depth, infra), axis=2)

    print(image.shape)

