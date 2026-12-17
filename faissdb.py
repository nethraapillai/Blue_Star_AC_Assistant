from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from faiss_index.ingest import build_index

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "faiss_db"

build_index()

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# STEP 1: Load the saved FAISS index (same embedding model as build_faiss.py)
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = FAISS.load_local(str(DB_PATH), embeddings,
                      allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 4})
print("Chunks in database:", db.index.ntotal)

# STEP 2: The LLM and the prompt
llm = ChatOllama(model="llama3.2", temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a Blue Star AC manual assistant.
Answer using ONLY the context below. Do not invent specifications or instructions.
If the information is not present, say you could not find it in the manual.

Context:
{context}

Question: {question}
""")

chain = prompt | llm | StrOutputParser()

# STEP 3: Chat loop
print("\nCollege chatbot ready! Type 'exit' to stop.\n")

while True:
    question = input("You: ")
    if question.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break

    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    answer = chain.invoke({"context": context, "question": question})
    print("Bot:", answer)

    print("Sources:", ", ".join(f"{d.metadata['source']} (page {d.metadata['page']})" for d in docs))
    print()