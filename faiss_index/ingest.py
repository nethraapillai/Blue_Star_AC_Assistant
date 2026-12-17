
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_FOLDER = PROJECT_DIR / "pdfs"
DB_PATH = PROJECT_DIR / "faiss_db"

documents = []

# Load PDF
for pdf_path in sorted(PDF_FOLDER.glob("*.pdf")):
    print("Loading:", pdf_path.name)

    loader = PyPDFLoader(str(pdf_path))
    pdf_documents = loader.load()
    for document in pdf_documents:
        document.metadata["source"] = pdf_path.name
        document.metadata["page"] = document.metadata.get("page", 0) + 1
    documents.extend(pdf_documents)

if not documents:
    print("No PDF found!")
    raise SystemExit

print("Pages loaded:", len(documents))

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = splitter.split_documents(documents)

print("Chunks created:", len(chunks))

# Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Create FAISS database
db = FAISS.from_documents(chunks, embeddings)

db.save_local(str(DB_PATH))

print("Blue Star AC knowledge base created successfully!")
