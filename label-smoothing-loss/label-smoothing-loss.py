import math

def label_smoothing_loss(predictions: list, target: int, epsilon: float) -> float:
    """
    Returns cross-entropy loss for the smoothed target distribution.
    """    
    k = len(predictions)
    smoothed_list = [0.0] * k
    smoothed_list = [(1 - epsilon) + epsilon / k if i == target else epsilon / k for i in range(k)]
    return -1 * sum([q * math.log(p) for q, p in zip(smoothed_list, predictions)])