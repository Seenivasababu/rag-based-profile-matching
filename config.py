"""Central configuration for the RAG-based profile matching system.

All tunable knobs (paths, model names, retrieval parameters) live here so the
rest of the codebase can stay declarative and easy to reason about.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESUME_DIR = DATA_DIR / "resumes"
JOB_DIR = DATA_DIR / "job_descriptions"
CHROMA_DIR = BASE_DIR / "chroma_db"
OUTPUT_DIR = BASE_DIR / "outputs"

# Supported resume file extensions for the loader.
SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf")


# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #
COLLECTION_NAME = "resumes"

# Distance metric used by Chroma. "cosine" pairs naturally with normalised
# sentence-transformer embeddings.
DISTANCE_METRIC = "cosine"


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()
HF_EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
# Canonical resume section headers used to split documents while preserving
# semantic sections (Education, Experience, ...). Matching is case-insensitive.
SECTION_HEADERS = [
    "Summary",
    "Professional Summary",
    "Career Summary",
    "Objective",
    "Profile",
    "Skills",
    "Key Skills",
    "Core Competencies",
    "Technical Skills",
    "Experience",
    "Work Experience",
    "Professional Experience",
    "Additional Experience",
    "Employment History",
    "Work History",
    "Projects",
    "Education",
    "Certifications",
    "Awards",
    "Publications",
    "Languages",
    "Interests",
]

# If a single section exceeds this many characters it is further split into
# overlapping windows so no chunk is too large for the embedding model.
MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP_CHARS = 150


# --------------------------------------------------------------------------- #
# Retrieval / scoring
# --------------------------------------------------------------------------- #
TOP_K = 10  # Number of resumes to return per job description.

# Number of chunks to pull from the vector store before aggregating to the
# candidate level. Larger than TOP_K because several chunks map to one person.
CHUNK_RETRIEVAL_K = 50

# Weighting for the hybrid score: final = SEMANTIC_WEIGHT * semantic
#                                        + KEYWORD_WEIGHT * keyword_overlap
SEMANTIC_WEIGHT = 0.75
KEYWORD_WEIGHT = 0.25


# A curated skill vocabulary used for keyword / hybrid matching and metadata
# extraction. Kept lowercase for case-insensitive matching.
SKILL_VOCABULARY = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "ruby", "php", "scala", "kotlin", "swift", "r", "matlab", "sql",
    "nosql", "html", "css",
    "react", "angular", "vue", "next.js", "node.js", "express", "django",
    "flask", "fastapi", "spring", "spring boot", ".net", "rails",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "reinforcement learning", "data science",
    "data analysis", "data engineering", "statistics", "pytorch", "tensorflow",
    "keras", "scikit-learn", "pandas", "numpy", "spark", "hadoop", "kafka",
    "airflow", "dbt", "snowflake", "databricks", "llm", "rag", "langchain",
    "transformers", "hugging face",
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "terraform",
    "ansible", "jenkins", "ci/cd", "linux", "bash", "git", "github actions",
    "prometheus", "grafana",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra",
    "dynamodb", "bigquery", "redshift",
    "rest", "graphql", "grpc", "microservices", "kafka", "rabbitmq",
    "figma", "sketch", "ui/ux", "product management", "agile", "scrum",
    "tableau", "power bi", "excel", "looker",
]


def ensure_directories() -> None:
    """Create the runtime directories if they do not yet exist."""
    for directory in (DATA_DIR, RESUME_DIR, JOB_DIR, OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
