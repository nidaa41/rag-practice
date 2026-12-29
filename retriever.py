import math

def length(a):
    total = 0
    for x in a:
        total = total + x * x
    return math.sqrt(total)

print(length([3, 4]))

def cosine_similarity(a, b):
    dot = 0
    for x, y in zip(a, b):
        dot = dot + x * y
    return dot / (length(a) * length(b))

print(cosine_similarity([2, 3], [4, 5]))