from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

QUESTION = "What are the main parts of an AI agent, and how do they work together?"
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# ---------- Open the saved index ----------
vectorstore = Chroma(
    collection_name="agent_blog",
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
    persist_directory="chroma_db",
)
if not vectorstore.get()["ids"]:
    raise SystemExit("No saved index found. Run multi_query.py first.")
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# ---------- 1. Break the big question into small ones ----------
split_prompt = ChatPromptTemplate.from_template(
    """The document is a blog post about AI agents powered by language models.
Break this question into 3 smaller questions that can each be answered alone.
Put each one on its own line. Do not number them or write anything else.

Question: {question}"""
)
split_chain = split_prompt | llm | StrOutputParser()
lines = split_chain.invoke({"question": QUESTION}).split("\n")
sub_questions = [line.strip() for line in lines if line.strip()][:3]

# ---------- 2. Find chunks for each small question ----------
contexts = []
for sub_question in sub_questions:
    print("Searching:", sub_question)
    docs = retriever.invoke(sub_question)
    contexts.append("\n\n".join(doc.page_content for doc in docs))

# ---------- 3. Answer them in order, using the earlier answers too ----------
answer_prompt = ChatPromptTemplate.from_template(
    """Answer the question in 2 or 3 sentences, using only the information below.
If the answer is not there, say "I don't know".

Earlier questions and answers:
{earlier}

Context:
{context}

Question: {question}"""
)
answer_chain = answer_prompt | llm | StrOutputParser()

earlier = ""
for sub_question, context in zip(sub_questions, contexts):
    answer = answer_chain.invoke(
        {"earlier": earlier or "None", "context": context, "question": sub_question}
    )
    print("\nQ:", sub_question)
    print("A:", answer)
    earlier += f"Q: {sub_question}\nA: {answer}\n\n"

# ---------- 4. Combine everything into one answer ----------
final_prompt = ChatPromptTemplate.from_template(
    """Use only these questions and answers to answer the main question.

{earlier}
Main question: {question}"""
)
final_chain = final_prompt | llm | StrOutputParser()
print("\nFINAL ANSWER:", final_chain.invoke({"earlier": earlier, "question": QUESTION}))