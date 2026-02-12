"""Document Ingestion Pipeline — parse documents into chunks for vector search.

Supports: TXT, CSV, PDF (text-based), Markdown.
Chunks documents into overlapping segments for optimal retrieval.
"""

from __future__ import annotations

import csv
import io
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentbreeding.knowledge.vector_store import VectorStore
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.knowledge.ingest")


@dataclass
class IngestResult:
    """Result of a document ingestion operation."""

    file_name: str
    chunks_created: int
    total_chars: int
    success: bool
    error: str | None = None


class DocumentIngestor:
    """Parses documents into chunks and ingests into a vector store."""

    def __init__(
        self,
        vector_store: VectorStore,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self._store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    async def ingest_file(self, path: str | Path) -> IngestResult:
        """Ingest a single file into the vector store.

        Supported formats: .txt, .md, .csv, .pdf

        Args:
            path: Path to the document file.

        Returns:
            IngestResult with chunk count and status.
        """
        path = Path(path)
        if not path.exists():
            return IngestResult(file_name=path.name, chunks_created=0, total_chars=0,
                                success=False, error=f"File not found: {path}")

        ext = path.suffix.lower()
        try:
            if ext in (".txt", ".md"):
                text = path.read_text(encoding="utf-8")
            elif ext == ".csv":
                text = self._parse_csv(path)
            elif ext == ".pdf":
                text = self._parse_pdf(path)
            else:
                return IngestResult(file_name=path.name, chunks_created=0, total_chars=0,
                                    success=False, error=f"Unsupported format: {ext}")
        except Exception as e:
            return IngestResult(file_name=path.name, chunks_created=0, total_chars=0,
                                success=False, error=str(e))

        chunks = self._chunk_text(text)
        documents = []
        for i, chunk in enumerate(chunks):
            documents.append({
                "id": f"{path.stem}_{i:04d}_{uuid.uuid4().hex[:6]}",
                "content": chunk,
                "metadata": {
                    "source_file": path.name,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                },
                "source": str(path),
            })

        count = await self._store.add_batch(documents)
        logger.info(f"Ingested {count} chunks from {path.name}")

        return IngestResult(
            file_name=path.name,
            chunks_created=count,
            total_chars=len(text),
            success=True,
        )

    async def ingest_directory(self, directory: str | Path) -> list[IngestResult]:
        """Ingest all supported files in a directory."""
        directory = Path(directory)
        results: list[IngestResult] = []

        supported = {".txt", ".md", ".csv", ".pdf"}
        for file_path in sorted(directory.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in supported:
                result = await self.ingest_file(file_path)
                results.append(result)

        return results

    async def ingest_text(
        self,
        text: str,
        source: str = "direct_input",
        metadata: dict[str, Any] | None = None,
    ) -> IngestResult:
        """Ingest raw text directly (not from a file)."""
        chunks = self._chunk_text(text)
        documents = []
        for i, chunk in enumerate(chunks):
            documents.append({
                "id": f"text_{uuid.uuid4().hex[:8]}_{i:04d}",
                "content": chunk,
                "metadata": {**(metadata or {}), "chunk_index": i, "total_chunks": len(chunks)},
                "source": source,
            })

        count = await self._store.add_batch(documents)
        return IngestResult(
            file_name=source, chunks_created=count, total_chars=len(text), success=True
        )

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks.

        Uses sentence-aware splitting to avoid cutting mid-sentence.
        """
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chunks: list[str] = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at a sentence boundary
            if end < len(text):
                # Look for sentence end within the last 20% of the chunk
                search_start = start + int(self.chunk_size * 0.8)
                best_break = end
                for sep in [". ", ".\n", "\n\n", "\n", "! ", "? "]:
                    idx = text.rfind(sep, search_start, end)
                    if idx > search_start:
                        best_break = idx + len(sep)
                        break
                end = best_break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move forward with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break

        return chunks

    def _parse_csv(self, path: Path) -> str:
        """Parse CSV into readable text rows."""
        text_parts: list[str] = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                row_text = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                text_parts.append(f"Row {i + 1}: {row_text}")
                if i >= 5000:  # Safety limit
                    break
        return "\n".join(text_parts)

    def _parse_pdf(self, path: Path) -> str:
        """Parse PDF to text. Requires pypdf (optional dependency)."""
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages: list[str] = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n\n".join(pages)
        except ImportError:
            raise ImportError(
                "PDF ingestion requires 'pypdf'. Install: pip install pypdf"
            )
