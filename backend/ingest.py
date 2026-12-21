import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import UploadFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

COPY_CHUNK_BYTES = 1024 * 1024


class UploadTooLargeError(ValueError):
    """Raised when an uploaded PDF exceeds the configured size limit."""


def ingest_pdf(
    file: UploadFile, filename: str, max_bytes: int | None = None
) -> list[Document]:
    """Extract chunks from a request-local copy of the PDF.

    The copy is streamed and counted so an oversized upload is rejected
    while it is being read, not after it has filled the disk.
    """
    with TemporaryDirectory() as directory:
        path = Path(directory) / "document.pdf"
        written = 0
        with path.open("wb") as output:
            while chunk := file.file.read(COPY_CHUNK_BYTES):
                written += len(chunk)
                if max_bytes is not None and written > max_bytes:
                    raise UploadTooLargeError(
                        f"PDF exceeds the {max_bytes}-byte upload limit."
                    )
                output.write(chunk)
        documents = PyPDFLoader(str(path)).load()

    # Sentence-aware separators: prefer breaking at paragraph, line, then
    # sentence boundaries so a chunk rarely starts mid-sentence, which
    # keeps both embeddings and quoted snippets coherent.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = _clean_chunks(splitter.split_documents(documents))
    if not chunks:
        raise ValueError("The PDF contained no readable text.")

    for chunk in chunks:
        chunk.metadata["source"] = filename
        chunk.metadata["document_name"] = filename
    return chunks


def _clean_chunks(chunks: list[Document]) -> list[Document]:
    """Drop whitespace-only and exact-duplicate chunks.

    Repeated headers/footers and boilerplate pages otherwise index the
    same text many times, crowding retrieval with copies of one chunk.
    The first occurrence is kept, so its page number is the one cited.
    """
    seen: set[str] = set()
    cleaned = []
    for chunk in chunks:
        normalised = re.sub(r"\s+", " ", chunk.page_content).strip().lower()
        if not normalised:
            continue
        digest = hashlib.sha256(normalised.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        cleaned.append(chunk)
    return cleaned
