from typing import List, Tuple
from PyPDF2 import PdfReader
import os

class PDFProcessor:
    """Simple PDF loader and text chunker."""
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load(self, file_path: str) -> str:
        reader = PdfReader(file_path)
        texts = []
        for p in reader.pages:
            try:
                texts.append(p.extract_text() or "")
            except Exception:
                texts.append("")
        return "\n\n".join(texts)

    def chunk_text(self, text: str) -> List[Tuple[str, dict]]:
        """Return list of (chunk_text, metadata) pairs."""
        tokens = text.split()
        chunks = []
        i = 0
        doc_id = os.urandom(6).hex()
        while i < len(tokens):
            chunk_tokens = tokens[i:i+self.chunk_size]
            chunk = " ".join(chunk_tokens)
            metadata = {"doc_id": doc_id, "start": i, "end": i+len(chunk_tokens)}
            chunks.append((chunk, metadata))
            i += self.chunk_size - self.chunk_overlap
        return chunks
