import math

index = [
    ("Cats sleep most of the day.",         [0.9, 0.1, 0.0]),
    ("Pizza is baked in a very hot oven.",  [0.0, 0.9, 0.1]),
    ("Laptops need regular updates.",       [0.0, 0.1, 0.9]),
    ("Dogs love eating chicken.",           [0.7, 0.6, 0.0]),
]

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

def retrieve(question_vector, k):
    scores = []
    for text, vector in index:
        score = cosine_similarity(question_vector, vector)
        scores.append((score, text))
    ordered = sorted(scores, reverse=True)
    return ordered[:k]

print(retrieve([1.0, 0.0, 0.0], k=2))  # What do pets do?
print(retrieve([0.7, 0.7, 0.0], k=1))  # What do animals eat?

def build_prompt(question, results):
    context = ""
    for score, text in results:
        context = context + text + "\n"
    return f"""Answer using only this context. If the answer isn't there, say "I don't know".

Context:
{context}
Question: {"What do animals eat?"}"""

results = retrieve([0.7, 0.7, 0.0], k=2)
print(build_prompt("What do animals eat?", results))