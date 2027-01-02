import bs4
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

QUESTION = "How does it remember things?"
llm = ChatOllama(model="llama3.2:3b", temperature=0)

# ---------- INDEXING (slow the first time, then saved in chroma_db) ----------
vectorstore = Chroma(
    collection_name="agent_blog",
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
    persist_directory="chroma_db",
)
if not vectorstore.get()["ids"]:
    print("Building the index, this takes a few minutes...")
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs={
            "parse_only": bs4.SoupStrainer(
                class_=("post-content", "post-title", "post-header")
            )
        },
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    vectorstore.add_documents(splitter.split_documents(loader.load()))

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# ---------- MULTI QUERY: rewrite the question ----------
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

# ---------- RETRIEVAL: search with every version, skip repeats ----------
chunks = []
for query in queries:
    new = 0
    for doc in retriever.invoke(query):
        if doc.page_content not in chunks:
            chunks.append(doc.page_content)
            new += 1
    print(f"{new} new chunks from: {query}")

# ---------- GENERATION ----------
answer_prompt = ChatPromptTemplate.from_template(
    """Answer the question using only the context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}"""
)
answer_chain = answer_prompt | llm | StrOutputParser()
print("\nAnswer:", answer_chain.invoke(
    {"context": "\n\n".join(chunks), "question": QUESTION}
))