"""Metadata extraction from resume text.

Pulls the structured fields required by the assignment — Name, Skills,
Experience Years and Education — so they can be stored alongside the embeddings
and used for filtering / must-have requirement checks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

import config
from chunker import split_into_sections


@dataclass
class ResumeMetadata:
    name: str
    skills: List[str] = field(default_factory=list)
    experience_years: float = 0.0
    education: str = ""


# --------------------------------------------------------------------------- #
# Name
# --------------------------------------------------------------------------- #
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_NAME_LINE_RE = re.compile(r"^[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){1,3}$")


def _humanise_filename(filename: str) -> str:
    cleaned = re.sub(r"[_\-]+", " ", filename).strip()
    cleaned = re.sub(r"\b(resume|cv)\b", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned.title() if cleaned else filename


def extract_name(text: str, filename: str) -> str:
    """Best-effort candidate name extraction.

    Strategy: look at the first few non-empty lines for something that looks
    like a person's name; otherwise fall back to a humanised file name.
    """
    for line in text.splitlines()[:6]:
        candidate = line.strip()
        if not candidate or _EMAIL_RE.search(candidate):
            continue
        # Strip Markdown heading / bold markers and a leading "Name:" label.
        candidate = re.sub(r"^#{1,6}\s*", "", candidate)
        candidate = candidate.replace("*", "").strip()
        candidate = re.sub(r"^\s*name\s*:\s*", "", candidate, flags=re.IGNORECASE).strip()
        if _NAME_LINE_RE.match(candidate):
            return candidate
    return _humanise_filename(filename)


# --------------------------------------------------------------------------- #
# Skills
# --------------------------------------------------------------------------- #
def extract_skills(text: str) -> List[str]:
    """Extract known skills by matching against the curated vocabulary."""
    lowered = text.lower()
    found: List[str] = []
    for skill in config.SKILL_VOCABULARY:
        # Word-boundary match; escape regex-special chars like ++ and . in c++/.net.
        pattern = r"(?<![\w])" + re.escape(skill) + r"(?![\w])"
        if re.search(pattern, lowered):
            found.append(skill)
    # De-duplicate while preserving order.
    seen = set()
    unique = []
    for skill in found:
        if skill not in seen:
            seen.add(skill)
            unique.append(skill)
    return unique


# --------------------------------------------------------------------------- #
# Experience years
# --------------------------------------------------------------------------- #
_YEARS_PHRASE_RE = re.compile(
    r"(\d{1,2}(?:\.\d)?)\s*\+?\s*years?(?:\s+of)?(?:\s+experience)?",
    re.IGNORECASE,
)
_YEAR_RANGE_RE = re.compile(r"(19|20)\d{2}")


def extract_experience_years(text: str) -> float:
    """Estimate total years of experience.

    Prefers an explicit "N years" phrase; otherwise falls back to the span
    between the earliest and latest 4-digit years mentioned in the resume.
    """
    phrase_hits = [float(m.group(1)) for m in _YEARS_PHRASE_RE.finditer(text)]
    if phrase_hits:
        return max(phrase_hits)

    years = [int(m.group(0)) for m in _YEAR_RANGE_RE.finditer(text)]
    if len(years) >= 2:
        span = max(years) - min(years)
        if 0 < span <= 50:
            return float(span)
    return 0.0


# --------------------------------------------------------------------------- #
# Education
# --------------------------------------------------------------------------- #
_DEGREE_RE = re.compile(
    r"\b(ph\.?d|doctorate|m\.?tech|m\.?sc|m\.?s|mba|master(?:'s)?|"
    r"b\.?tech|b\.?sc|b\.?e|b\.?s|bachelor(?:'s)?|associate)\b",
    re.IGNORECASE,
)


def extract_education(text: str) -> str:
    """Return the highest-signal education line from the Education section."""
    education_body = ""
    for name, body in split_into_sections(text):
        if name.lower() == "education":
            education_body = body
            break

    search_space = education_body or text
    for line in search_space.splitlines():
        if _DEGREE_RE.search(line):
            return line.strip()[:200]

    match = _DEGREE_RE.search(search_space)
    return match.group(0) if match else ""


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def extract_metadata(text: str, filename: str) -> ResumeMetadata:
    return ResumeMetadata(
        name=extract_name(text, filename),
        skills=extract_skills(text),
        experience_years=extract_experience_years(text),
        education=extract_education(text),
    )
