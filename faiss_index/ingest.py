
import shutil
import subprocess
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from PIL import Image
import pytesseract

PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_FOLDER = PROJECT_DIR / "pdfs"
DB_PATH = PROJECT_DIR / "faiss_db"
MIN_NATIVE_TEXT_LENGTH = 250


def load_pdf_pages(pdf_path):
    pages = PyPDFLoader(str(pdf_path)).load()
    pages_needing_ocr = [
        page_number
        for page_number, document in enumerate(pages, start=1)
        if len(document.page_content.strip()) < MIN_NATIVE_TEXT_LENGTH
    ]

    if pages_needing_ocr and not shutil.which("tesseract"):
        raise RuntimeError(
            "OCR is needed for scanned manual pages. Install the Tesseract "
            "OCR engine (system package: tesseract-ocr), then rerun ingestion."
        )
    if pages_needing_ocr and not shutil.which("pdftoppm"):
        raise RuntimeError(
            "OCR is needed for scanned manual pages. Install Poppler "
            "(system package: poppler-utils), then rerun ingestion."
        )

    with tempfile.TemporaryDirectory(prefix="blue-star-ocr-") as temp_dir:
        for page_number in pages_needing_ocr:
            image_prefix = Path(temp_dir) / f"page-{page_number}"
            subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(page_number),
                    "-l",
                    str(page_number),
                    "-r",
                    "500",
                    "-png",
                    "-singlefile",
                    str(pdf_path),
                    str(image_prefix),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            with Image.open(image_prefix.with_suffix(".png")) as page_image:
                page_text = pytesseract.image_to_string(
                    page_image,
                    config="--psm 6",
                ).strip()
                table_text = pytesseract.image_to_string(
                    page_image.crop(
                        (0, int(page_image.height * 0.62), page_image.width, page_image.height)
                    ),
                    config="--psm 6",
                ).strip()
                ocr_text = "\n".join(part for part in (page_text, table_text) if part)

            if ocr_text:
                page = pages[page_number - 1]
                page.page_content = "\n".join(
                    part for part in (page.page_content.strip(), ocr_text) if part
                )
            print(f"OCR page {page_number}: {len(ocr_text)} characters")

    for document in pages:
        document.metadata["source"] = pdf_path.name
        document.metadata["page"] = document.metadata.get("page", 0) + 1
    return pages

def build_index():
    documents = []

    for pdf_path in sorted(PDF_FOLDER.glob("*.pdf")):
        print("Loading:", pdf_path.name)
        documents.extend(load_pdf_pages(pdf_path))

    if not documents:
        raise FileNotFoundError(f"No PDF manuals found in {PDF_FOLDER}")

    print("Pages loaded:", len(documents))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(documents)
    print("Chunks created:", len(chunks))

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(str(DB_PATH))

    print("Blue Star AC knowledge base created successfully!")
    return db


if __name__ == "__main__":
    build_index()
