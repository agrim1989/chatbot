"""Split documents into chunks and store one FAISS index per document."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOC_DIR = Path("doc")
INDEX_DIR = Path("faiss_index")
LOADERS = {".pdf": PyPDFLoader, ".txt": TextLoader}


def get_embeddings():
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
    return GoogleGenerativeAIEmbeddings(model=model)


def list_documents(folder=DOC_DIR):
    """Return the supported files in a folder, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in LOADERS)


def load_and_split(path):
    documents = LOADERS[path.suffix.lower()](str(path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_documents(documents)


def get_index(path, embeddings, index_dir=INDEX_DIR):
    """Load a document's index, building it if it is missing or out of date."""
    path = Path(path)
    target = Path(index_dir) / path.name
    index_file = target / "index.faiss"
    if index_file.exists() and index_file.stat().st_mtime >= path.stat().st_mtime:
        # Safe here because the index was written by this app, not downloaded.
        return FAISS.load_local(str(target), embeddings, allow_dangerous_deserialization=True)

    chunks = load_and_split(path)
    if not chunks:
        raise ValueError(f"No text found in {path.name}.")
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(target))
    return store


def main():
    documents = list_documents()
    if not documents:
        print(f"Add PDF or TXT files to {DOC_DIR}/ first.")
        return
    embeddings = get_embeddings()
    for path in documents:
        get_index(path, embeddings)
        print(f"Indexed {path.name}")


if __name__ == "__main__":
    main()
