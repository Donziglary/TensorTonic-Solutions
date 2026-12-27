def exponential_moving_average(values: list, alpha: float) -> list:
    """
    Returns the exponential moving average at every position.
    """
    # Write code here
    output = []
    for value in values:
        if len(output) == 0:
            result = value
        else:
            result = alpha * value + (1 - alpha) * output[-1]
        output.append(result)

    return output