# RAG-Based Profile Matching

A Retrieval-Augmented Generation (RAG) system that matches resumes to job
descriptions using semantic + keyword hybrid search over a vector database.

## What it does

- **Part A — RAG System Setup (`resume_rag.py`)**
  - Loads resumes from the file system (`.txt`, `.md`, `.pdf`).
  - Chunks documents **section-aware** (Summary, Skills, Experience, Education…).
  - Generates embeddings (HuggingFace `all-MiniLM-L6-v2` by default; OpenAI optional).
  - Stores chunks + metadata in **ChromaDB**.
  - Extracts metadata: **Name, Skills, Experience Years, Education**.
- **Part B — Job Matching Engine (`job_matcher.py`)**
  - Embeds a job description and retrieves the top-K resumes (K=10).
  - **Hybrid search**: semantic similarity + keyword overlap on critical skills.
  - Scores each match on a **0–100** scale with **reasoning**.
  - Filters by **must-have requirements** (e.g. "5+ years Python").

## Project layout

```
rag-based-profile-matching/
├── config.py               # Central configuration (paths, models, weights)
├── embeddings.py           # HuggingFace / OpenAI embedding backends
├── document_loader.py      # File-system resume loader (txt/md/pdf)
├── chunker.py              # Section-aware chunking
├── metadata_extractor.py   # Name / Skills / Experience / Education extraction
├── resume_rag.py           # Part A: build the vector index
├── job_matcher.py          # Part B: match jobs to resumes
├── experiments.ipynb       # Analysis + performance metrics
├── requirements.txt
├── .env.example
└── data/
    ├── resumes/            # 30+ resume files  (you provide)
    └── job_descriptions/   # 5+ job description files  (you provide)
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

By default the system uses a **local** embedding model — no API key required.
To use OpenAI instead, copy `.env.example` to `.env` and set
`EMBEDDING_PROVIDER=openai` plus `OPENAI_API_KEY`.

## Usage

1. Put resume files in `data/resumes/` and job descriptions in
   `data/job_descriptions/`.
2. Build the index:

   ```powershell
   python resume_rag.py --rebuild
   ```

3. Match a job description:

   ```powershell
   python job_matcher.py --job data/job_descriptions/ml_engineer.txt
   # or inline
   python job_matcher.py --text "Python ML engineer with 5+ years experience"
   ```

## Output format

```json
{
  "job_description": "...",
  "top_matches": [
    {
      "candidate_name": "John Doe",
      "resume_path": "resumes/john_doe.pdf",
      "match_score": 92,
      "matched_skills": ["Python", "Machine Learning"],
      "relevant_excerpts": ["..."],
      "reasoning": "Strong match for ML experience..."
    }
  ]
}
```

## Configuration knobs (`config.py`)

| Setting | Purpose |
| --- | --- |
| `TOP_K` | Number of candidates returned (default 10). |
| `CHUNK_RETRIEVAL_K` | Chunks pulled before candidate aggregation. |
| `SEMANTIC_WEIGHT` / `KEYWORD_WEIGHT` | Hybrid score blend. |
| `MAX_CHUNK_CHARS` / `CHUNK_OVERLAP_CHARS` | Chunk sizing. |
| `SKILL_VOCABULARY` | Skills used for keyword match + extraction. |

## Notebook

`experiments.ipynb` walks through indexing, runs sample matches, and reports
**retrieval accuracy** and **latency** metrics with visualisations.
