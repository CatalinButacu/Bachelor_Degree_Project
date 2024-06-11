import torch
import torch.nn as nn
from torchsummary import summary


# Define your model
class YourModel(nn.Module):
    def __init__(self):
        super(YourModel, self).__init__()
        # Define your layers here
        self.conv1 = nn.Conv2d(3, 32, 3)  # Example layer
        self.fc1 = nn.Linear(32 * 638 * 358, 10)  # Example layer

    def forward(self, data):
        x = data['input_frame_list']
        x = self.conv1(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x


# Create a custom summary function for dictionary input
def summary_dict_input(model, input_dict):
    input_sizes = [v.shape[1:] for v in input_dict.values()]
    input_tensors = {k: torch.randn(1, *tuple(v.shape[1:])).to(next(model.parameters()).device) for k, v in
                     input_dict.items()}

    # Function to handle dictionary inputs in forward pass
    def forward_with_dict(*input_sizes):
        inputs = {k: torch.randn(1, *tuple(size)).to(next(model.parameters()).device) for k, size in
                  zip(input_dict.keys(), input_sizes)}
        return model(inputs)

    # Print summary
    model.forward = forward_with_dict
    summary(model, input_sizes)


if __name__ == "__main__":
    # Create the model instance
    model = YourModel()

    # Define your input shapes in a dictionary
    input_shapes = {
        'input_frame_list': torch.randn(24, 1, 3, 640, 360),
        'input_frame_tcp_list': torch.randn(24, 8),
        'input_frame_tcp_normalized': torch.randn(24, 8),
        'target_frame_tcp_list': torch.randn(24, 20, 8),
        'target_frame_tcp_normalized': torch.randn(24, 20, 8),
        'padding_mask': torch.randn(24, 20),
        'task_id': torch.randint(0, 10, (24,)),
        'target_frame_ids': torch.randint(0, 10, (24,)),
        'cam_id': torch.randint(0, 10, (24,))
    }

    # Print the summary
    summary_dict_input(model, input_shapes)

