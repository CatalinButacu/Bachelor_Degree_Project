from torchviz import make_dot
from models.policy import ACTPolicy
import torch
import numpy as np

# Function to generate random tensor data
def generate_random_data():
    data = {
        'input_frame_list': torch.rand(24, 1, 3, 640, 360),
        'input_frame_tcp_list': [np.random.rand(8) for _ in range(24)],
        'input_frame_tcp_normalized': torch.rand(24, 8),
        'target_frame_tcp_list': [np.random.rand(20, 8) for _ in range(24)],
        'target_frame_tcp_normalized': torch.rand(24, 20, 8),
        'padding_mask': torch.rand(24, 20),
        'task_id': [np.random.randint(1000) for _ in range(24)],
        'target_frame_ids': [np.random.randint(1000) for _ in range(24)],
        'cam_id': [np.random.randint(1000) for _ in range(24)]
    }
    return data

if __name__ == "__main__":
    random_data = generate_random_data()
    model = ACTPolicy()
    y = model(random_data)
    #make_dot(y.mean(), params=dict(model.named_parameters()), show_attrs=True, show_saved=True)

