"""Part A — RAG System Setup.

``resume_rag.py`` builds the retrieval backbone:

1. Document processing pipeline
   * Load resumes from the file system (Milestone 1 tooling).
   * Chunk documents intelligently, preserving sections.
   * Generate embeddings (HuggingFace by default, OpenAI optional).
   * Store everything in a ChromaDB vector database.
2. Metadata extraction
   * Extract Name, Skills, Experience Years and Education.
   * Persist metadata next to each embedding for later filtering.

Run directly to (re)build the index::

    python resume_rag.py --rebuild
"""
from __future__ import annotations

import argparse
from typing import Dict, List

import chromadb
from chromadb.config import Settings

import config
from chunker import chunk_document
from document_loader import LoadedDocument, load_resumes
from embeddings import Embedder
from metadata_extractor import extract_metadata


class ResumeRAG:
    """Owns the ChromaDB collection and the ingestion pipeline."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        config.ensure_directories()
        self.embedder = embedder or Embedder()
        self.client = chromadb.PersistentClient(
            path=str(config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": config.DISTANCE_METRIC},
        )

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def _build_records(self, doc: LoadedDocument) -> Dict[str, list]:
        """Turn one resume into parallel id/text/metadata lists for Chroma."""
        meta = extract_metadata(doc.text, doc.filename)
        chunks = chunk_document(doc.text)

        ids, documents, metadatas = [], [], []
        for chunk in chunks:
            ids.append(f"{doc.filename}::chunk::{chunk.order}")
            documents.append(chunk.text)
            metadatas.append(
                {
                    "candidate_name": meta.name,
                    "resume_path": doc.rel_path,
                    "filename": doc.filename,
                    "section": chunk.section,
                    # Chroma metadata must be scalar -> store skills as CSV.
                    "skills": ", ".join(meta.skills),
                    "experience_years": float(meta.experience_years),
                    "education": meta.education,
                }
            )
        return {"ids": ids, "documents": documents, "metadatas": metadatas}

    def ingest(self, documents: List[LoadedDocument] | None = None) -> int:
        """Embed and store all resumes. Returns the number of chunks stored."""
        documents = documents if documents is not None else load_resumes()
        if not documents:
            raise RuntimeError(
                "No resumes found to ingest. Add files to data/resumes/ first."
            )

        total_chunks = 0
        for doc in documents:
            records = self._build_records(doc)
            if not records["ids"]:
                continue
            embeddings = self.embedder.embed(records["documents"])
            self.collection.upsert(
                ids=records["ids"],
                documents=records["documents"],
                metadatas=records["metadatas"],
                embeddings=embeddings,
            )
            total_chunks += len(records["ids"])
            print(
                f"  indexed {doc.filename:<30} "
                f"({len(records['ids'])} chunks, "
                f"{len(records['metadatas'][0]['skills'].split(', '))} skills)"
            )
        return total_chunks

    def rebuild(self) -> int:
        """Drop and recreate the collection, then re-ingest everything."""
        try:
            self.client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": config.DISTANCE_METRIC},
        )
        return self.ingest()

    # ------------------------------------------------------------------ #
    # Query helpers (used by job_matcher.py)
    # ------------------------------------------------------------------ #
    def query(self, query_embedding: List[float], k: int) -> dict:
        """Return the ``k`` nearest chunks for a pre-computed embedding."""
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

    def count(self) -> int:
        return self.collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the resume RAG index.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete the existing collection and re-ingest from scratch.",
    )
    args = parser.parse_args()

    rag = ResumeRAG()
    print(f"Embedding provider: {rag.embedder.provider} ({rag.embedder.model_name})")
    print("Ingesting resumes...")

    total = rag.rebuild() if args.rebuild else rag.ingest()
    print(f"\nDone. {total} chunks stored across {rag.count()} total in collection.")


if __name__ == "__main__":
    main()
