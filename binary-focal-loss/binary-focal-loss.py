from math import log

def binary_focal_loss(predictions: list, targets: list, alpha: float, gamma: float) -> float:
    """
    Returns the mean binary focal loss as a float.
    """
    length = len(predictions)
    pt = [0.0] * length
    pt = [p if y == 1 else 1 - p for p, y in zip(predictions, targets)]

    return sum([-alpha * ((1 - pn) ** gamma) * log(pn) for pn in pt] ) / length