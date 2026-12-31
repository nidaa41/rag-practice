import json
import math
import urllib.request

CHUNKS = [
    "Cats sleep most of the day.",
    "Pizza is baked in a very hot oven.",
    "Laptops need regular updates.",
    "Dogs love eating chicken.",
]
CUTOFF = 0.6  # below this score, we say "I don't know"


# ---------- Talking to Ollama ----------
def call_ollama(path, data):
    request = urllib.request.Request(
        "http://localhost:11434/api/" + path,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def embed(text):
    data = {"model": "nomic-embed-text", "input": text}
    return call_ollama("embed", data)["embeddings"][0]


def ask_llm(prompt):
    data = {
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }
    return call_ollama("generate", data)["response"]


# ---------- Cosine similarity ----------
def length(a):
    total = 0
    for x in a:
        total = total + x * x
    return math.sqrt(total)


def cosine_similarity(a, b):
    dot = 0
    for x, y in zip(a, b):
        dot = dot + x * y
    return dot / (length(a) * length(b))


# ---------- RAG ----------
def retrieve(question, k):
    question_vector = embed("search_query: " + question)
    scores = []
    for text, vector in index:
        scores.append((cosine_similarity(question_vector, vector), text))
    return sorted(scores, reverse=True)[:k]


def build_prompt(question, results):
    context = ""
    for score, text in results:
        context = context + text + "\n"
    return f"""Answer the question using only the context.

Context:
{context}
Question: {question}"""


def rag(question):
    results = retrieve(question, k=2)
    print("\nQuestion:", question)
    for score, text in results:
        print(round(score, 2), text)
    if results[0][0] < CUTOFF:
        return "I don't know"
    return ask_llm(build_prompt(question, results))


# ---------- Run it ----------
index = []
for text in CHUNKS:
    index.append((text, embed("search_document: " + text)))

for question in ["What do dogs love eating?", "What is the capital of France?"]:
    print("Answer:", rag(question))