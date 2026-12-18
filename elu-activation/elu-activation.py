from math import exp

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    return [num if num > 0 else alpha * (exp(num) - 1) for num in x]
