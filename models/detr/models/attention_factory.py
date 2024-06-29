import torch.nn as nn
from torch.nn import MultiheadAttention
from models.detr.models.position_encoding import RotaryAttention  # Adjust import path as needed

class AttentionFactory:
    @staticmethod
    def get_attention(attention_type, *args, **kwargs):
        if attention_type == 'rotary':
            return RotaryAttention(*args, **kwargs)
        elif attention_type == 'multihead':
            return MultiheadAttention(*args, **kwargs)
        else:
            raise ValueError(f"Unsupported attention type: {attention_type}")