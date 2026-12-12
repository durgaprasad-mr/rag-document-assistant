from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

from fastapi import UploadFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def ingest_pdf(file: UploadFile, filename: str) -> list[Document]:
    """Extract chunks from a request-local copy of the PDF."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "document.pdf"
        with path.open("wb") as output:
            copyfileobj(file.file, output)
        documents = PyPDFLoader(str(path)).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("The PDF contained no readable text.")

    for chunk in chunks:
        chunk.metadata["source"] = filename
        chunk.metadata["document_name"] = filename
    return chunks
