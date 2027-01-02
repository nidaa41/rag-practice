from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

QUESTION = "How does it remember things?"
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# ---------- Open the index saved by multi_query.py ----------
vectorstore = Chroma(
    collection_name="agent_blog",
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
    persist_directory="chroma_db",
)
if not vectorstore.get()["ids"]:
    raise SystemExit("No saved index found. Run multi_query.py first.")
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ---------- Rewrite the question ----------
rewrite_prompt = ChatPromptTemplate.from_template(
    """The document is a blog post about AI agents powered by language models.
Write 3 different versions of this question to help search it.
Use different key words in each version.
Put each version on its own line. Do not number them or write anything else.

Question: {question}"""
)
rewrite_chain = rewrite_prompt | llm | StrOutputParser()
lines = rewrite_chain.invoke({"question": QUESTION}).split("\n")
queries = [QUESTION] + [line.strip() for line in lines if line.strip()]


# ---------- Reciprocal Rank Fusion ----------
def fuse(result_lists, k=60):
    points = {}
    for results in result_lists:
        for position, doc in enumerate(results):
            text = doc.page_content
            points[text] = points.get(text, 0) + 1 / (k + position)
    return sorted(points.items(), key=lambda item: item[1], reverse=True)


result_lists = []
for query in queries:
    print("Searching:", query)
    result_lists.append(retriever.invoke(query))

ranked = fuse(result_lists)
print("\nRanking:")
for text, score in ranked:
    print(round(score, 4), text[:70].replace("\n", " "))

# ---------- Answer using the best 3 chunks ----------
answer_prompt = ChatPromptTemplate.from_template(
    """Answer the question using only the context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}"""
)
answer_chain = answer_prompt | llm | StrOutputParser()
context = "\n\n".join(text for text, score in ranked[:3])
print("\nAnswer:", answer_chain.invoke({"context": context, "question": QUESTION}))