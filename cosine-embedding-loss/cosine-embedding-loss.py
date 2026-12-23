import math

def cosine_embedding_loss(x1: list, x2: list, label: int, margin: float) -> float:
    dot_product = 0.0
    norm1 = 0.0
    norm2 = 0.0

    for a, b in zip(x1, x2):
        dot_product += a * b
        norm1 += a * a
        norm2 += b * b

    if norm1 == 0.0 or norm2 == 0.0:
        cosine_similarity = 0.0
    else:
        cosine_similarity = dot_product / math.sqrt(norm1 * norm2)

    if label == 1:
        return 1.0 - cosine_similarity

    return max(0.0, cosine_similarity - margin)
