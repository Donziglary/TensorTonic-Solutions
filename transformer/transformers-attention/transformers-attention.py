import torch
import math

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    with torch.autocast(device_type=device, dtype=torch.float32):
        attn_weights = torch.softmax((Q @ K.transpose(-2, -1)) / math.sqrt(Q.size(-1)), dim=-1)
        output = attn_weights @ V
        
    return output