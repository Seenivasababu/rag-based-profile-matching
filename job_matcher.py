"""Part B — Job Matching Engine.

``job_matcher.py`` turns a job description into a ranked shortlist of
candidates:

1. Semantic search
   * Embed the job description.
   * Retrieve the top-K similar resumes (K=10) via ChromaDB.
   * Hybrid search: combine semantic similarity with keyword overlap on the
     critical skills mentioned in the JD.
2. Ranking & scoring
   * Score each match on a 0-100 scale.
   * Explain which sections / skills matched (reasoning).
   * Filter by must-have requirements (e.g. "5+ years Python").

Run directly for a quick demo::

    python job_matcher.py --job data/job_descriptions/some_role.txt
    python job_matcher.py --text "We need a Python ML engineer with 5+ years..."
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import config
from embeddings import Embedder
from resume_rag import ResumeRAG


# --------------------------------------------------------------------------- #
# Requirement parsing
# --------------------------------------------------------------------------- #
@dataclass
class MustHave:
    """A hard requirement such as '5+ years Python'."""

    skill: str
    min_years: float


@dataclass
class JobRequirements:
    critical_skills: List[str] = field(default_factory=list)
    must_haves: List[MustHave] = field(default_factory=list)


_MUST_HAVE_RE = re.compile(
    r"(\d{1,2}(?:\.\d)?)\s*\+?\s*years?(?:\s+of)?\s+(?:experience\s+(?:in|with)\s+)?"
    r"([A-Za-z0-9\+\#\.\/ ]{2,40})",
    re.IGNORECASE,
)


def _match_known_skill(fragment: str) -> str | None:
    """Return the longest known skill contained in ``fragment``, if any."""
    fragment = fragment.strip().lower()
    best = None
    for skill in config.SKILL_VOCABULARY:
        pattern = r"(?<![\w])" + re.escape(skill) + r"(?![\w])"
        if re.search(pattern, fragment):
            if best is None or len(skill) > len(best):
                best = skill
    return best


def parse_requirements(job_text: str) -> JobRequirements:
    """Extract critical skills and must-have (years+skill) requirements."""
    lowered = job_text.lower()

    critical_skills: List[str] = []
    for skill in config.SKILL_VOCABULARY:
        pattern = r"(?<![\w])" + re.escape(skill) + r"(?![\w])"
        if re.search(pattern, lowered):
            critical_skills.append(skill)

    must_haves: List[MustHave] = []
    seen = set()
    for match in _MUST_HAVE_RE.finditer(job_text):
        years = float(match.group(1))
        skill = _match_known_skill(match.group(2))
        if skill and skill not in seen:
            seen.add(skill)
            must_haves.append(MustHave(skill=skill, min_years=years))

    return JobRequirements(critical_skills=critical_skills, must_haves=must_haves)


# --------------------------------------------------------------------------- #
# Candidate aggregation
# --------------------------------------------------------------------------- #
@dataclass
class CandidateHit:
    candidate_name: str
    resume_path: str
    skills: List[str]
    experience_years: float
    education: str
    best_semantic: float = 0.0
    matched_sections: set = field(default_factory=set)
    excerpts: List[str] = field(default_factory=list)


class JobMatcher:
    """Ranks candidates against a job description using hybrid retrieval."""

    def __init__(self, rag: ResumeRAG | None = None, embedder: Embedder | None = None):
        self.rag = rag or ResumeRAG()
        self.embedder = embedder or self.rag.embedder

    # ------------------------------------------------------------------ #
    # Core matching
    # ------------------------------------------------------------------ #
    def _retrieve(self, job_text: str, k: int) -> List[dict]:
        """Semantic retrieval of the top ``k`` chunks for the job text."""
        query_embedding = self.embedder.embed_one(job_text)
        result = self.rag.query(query_embedding, k)

        hits = []
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            # Cosine distance -> similarity in [0, 1].
            similarity = max(0.0, 1.0 - float(dist))
            hits.append({"document": doc, "metadata": meta, "similarity": similarity})
        return hits

    def _aggregate(self, hits: List[dict]) -> Dict[str, CandidateHit]:
        """Collapse chunk-level hits into candidate-level records."""
        candidates: Dict[str, CandidateHit] = {}
        for hit in hits:
            meta = hit["metadata"]
            key = meta["resume_path"]
            skills = [s for s in meta.get("skills", "").split(", ") if s]
            if key not in candidates:
                candidates[key] = CandidateHit(
                    candidate_name=meta["candidate_name"],
                    resume_path=meta["resume_path"],
                    skills=skills,
                    experience_years=float(meta.get("experience_years", 0.0)),
                    education=meta.get("education", ""),
                )
            cand = candidates[key]
            cand.best_semantic = max(cand.best_semantic, hit["similarity"])
            cand.matched_sections.add(meta.get("section", ""))
            if len(cand.excerpts) < 3:
                excerpt = hit["document"].strip().replace("\n", " ")
                cand.excerpts.append(excerpt[:300])
        return candidates

    @staticmethod
    def _keyword_overlap(candidate_skills: List[str], critical_skills: List[str]):
        """Return (overlap_ratio, matched_skills) between candidate and JD."""
        if not critical_skills:
            return 0.0, []
        cand_set = {s.lower() for s in candidate_skills}
        matched = [s for s in critical_skills if s.lower() in cand_set]
        return len(matched) / len(critical_skills), matched

    def _passes_must_haves(self, cand: CandidateHit, must_haves: List[MustHave]):
        """Check a candidate against every must-have requirement."""
        cand_set = {s.lower() for s in cand.skills}
        for req in must_haves:
            if req.skill.lower() not in cand_set:
                return False, f"missing required skill '{req.skill}'"
            if cand.experience_years < req.min_years:
                return (
                    False,
                    f"has {cand.experience_years:.0f}y experience, "
                    f"needs {req.min_years:.0f}y for '{req.skill}'",
                )
        return True, ""

    @staticmethod
    def _build_reasoning(cand, matched_skills, semantic, keyword_ratio) -> str:
        parts = []
        if matched_skills:
            parts.append(f"Matches {len(matched_skills)} critical skill(s): "
                         f"{', '.join(matched_skills)}")
        sections = sorted(s for s in cand.matched_sections if s)
        if sections:
            parts.append(f"Relevant content in {', '.join(sections)} section(s)")
        parts.append(f"Semantic similarity {semantic * 100:.0f}%")
        if cand.experience_years:
            parts.append(f"{cand.experience_years:.0f} years of experience")
        return ". ".join(parts) + "."

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def match(
        self,
        job_text: str,
        top_k: int = config.TOP_K,
        enforce_must_haves: bool = True,
    ) -> dict:
        """Return the assignment-shaped match result for a job description."""
        requirements = parse_requirements(job_text)
        hits = self._retrieve(job_text, config.CHUNK_RETRIEVAL_K)
        candidates = self._aggregate(hits)

        scored = []
        for cand in candidates.values():
            keyword_ratio, matched_skills = self._keyword_overlap(
                cand.skills, requirements.critical_skills
            )
            hybrid = (
                config.SEMANTIC_WEIGHT * cand.best_semantic
                + config.KEYWORD_WEIGHT * keyword_ratio
            )
            score = round(hybrid * 100)

            passes, reason = self._passes_must_haves(cand, requirements.must_haves)
            if enforce_must_haves and not passes:
                continue

            entry = {
                "candidate_name": cand.candidate_name,
                "resume_path": cand.resume_path,
                "match_score": score,
                "matched_skills": matched_skills,
                "relevant_excerpts": cand.excerpts,
                "reasoning": self._build_reasoning(
                    cand, matched_skills, cand.best_semantic, keyword_ratio
                ),
                "experience_years": cand.experience_years,
                "education": cand.education,
            }
            if not passes:
                entry["must_have_warning"] = reason
            scored.append(entry)

        scored.sort(key=lambda item: item["match_score"], reverse=True)

        return {
            "job_description": job_text.strip(),
            "critical_skills": requirements.critical_skills,
            "must_have_requirements": [
                {"skill": mh.skill, "min_years": mh.min_years}
                for mh in requirements.must_haves
            ],
            "top_matches": scored[:top_k],
        }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Match a job description to resumes.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--job", type=str, help="Path to a job description file.")
    source.add_argument("--text", type=str, help="Inline job description text.")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Do not drop candidates that fail must-have requirements.",
    )
    args = parser.parse_args()

    job_text = Path(args.job).read_text(encoding="utf-8") if args.job else args.text

    matcher = JobMatcher()
    result = matcher.match(
        job_text, top_k=args.top_k, enforce_must_haves=not args.no_filter
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
