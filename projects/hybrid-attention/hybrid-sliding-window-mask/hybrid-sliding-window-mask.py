import math
import torch


def sliding_window_mask(seq_len: int, window: int) -> torch.Tensor:
    """
    Returns a seq_len by seq_len boolean mask: True where query i may see key j.
    """
    mask = torch.zeros((seq_len, seq_len), dtype=bool)
    for i in range(seq_len):
        for j in range(seq_len):
            if (j <= i) and (i - j < window):
                mask[i][j] = True
            else:
                mask[i][j] = False

    return mask
    
