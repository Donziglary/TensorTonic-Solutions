import math

def label_smoothing_loss(predictions: list, target: int, epsilon: float) -> float:
    """
    Returns cross-entropy loss for the smoothed target distribution.
    """    
    k = len(predictions)
    smoothed_list = [0.0] * k
    for i in range(k):
        
        if i == target:
            smoothed_list[i] = (1 - epsilon) + epsilon / k
        else:
            smoothed_list[i] = epsilon / k
            
    return -1 * sum([q * math.log(p) for q, p in zip(smoothed_list, predictions)])