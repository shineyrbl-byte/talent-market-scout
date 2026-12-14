"""Merge spelling variants of skills and count each skill once per posting.

Two layers:
1. The extraction prompt asks the LLM for canonical names (it already knows
   "Postgres" is PostgreSQL).
2. This module makes the merge deterministic anyway: normalise the string, then
   map known aliases. Code doing the final merge means counts are reproducible and
   do not depend on the model being consistent across batches.
"""

from __future__ import annotations

import re
from collections import Counter

ALIASES: dict[str, str] = {
    # databases
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "my sql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server",
    "sql server": "SQL Server", "microsoft sql server": "SQL Server", "t-sql": "SQL Server", "tsql": "SQL Server",
    "mongo": "MongoDB", "mongodb": "MongoDB", "sql": "SQL", "nosql": "NoSQL", "no sql": "NoSQL",
    # languages
    "js": "JavaScript", "javascript": "JavaScript", "java script": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript", "py": "Python", "python": "Python",
    "python3": "Python", "c++": "C++", "cpp": "C++", "c#": "C#", "csharp": "C#",
    "golang": "Go", "go": "Go", "r": "R", "java": "Java",
    # data / BI
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "tableau": "Tableau", "looker": "Looker", "pandas": "pandas", "numpy": "NumPy",
    "scikit learn": "scikit-learn", "sklearn": "scikit-learn", "scikit-learn": "scikit-learn",
    "machine learning": "Machine Learning", "ml": "Machine Learning",
    "deep learning": "Deep Learning", "dl": "Deep Learning",
    "statistics": "Statistics", "statistical analysis": "Statistics",
    "data visualisation": "Data Visualization", "data visualization": "Data Visualization",
    "etl": "ETL", "spark": "Apache Spark", "apache spark": "Apache Spark", "pyspark": "Apache Spark",
    # cloud / devops
    "aws": "AWS", "amazon web services": "AWS", "gcp": "Google Cloud", "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud", "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ci/cd": "CI/CD", "ci cd": "CI/CD", "cicd": "CI/CD", "git": "Git", "github": "Git",
    # web
    "react": "React", "reactjs": "React", "react js": "React", "react.js": "React",
    "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js", "node.js": "Node.js",
    "rest": "REST APIs", "rest api": "REST APIs", "rest apis": "REST APIs", "restful apis": "REST APIs",
    # engineering
    "autocad": "AutoCAD", "auto cad": "AutoCAD", "solidworks": "SolidWorks", "solid works": "SolidWorks",
    "revit": "Revit", "matlab": "MATLAB",
    # AI / analytics wording variants
    "ai": "AI", "artificial intelligence": "AI", "a.i.": "AI",
    "genai": "Generative AI", "gen ai": "Generative AI", "generative ai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs", "large language models": "LLMs",
    "analytics": "Data Analytics", "data analytics": "Data Analytics", "data analysis": "Data Analytics",
    "bi": "Business Intelligence", "business intelligence": "Business Intelligence",
    ".net": ".NET", "dotnet": ".NET", "dot net": ".NET", "asp.net": ".NET", "net": ".NET",
    # soft skills
    "communication": "Communication", "communication skills": "Communication",
    "stakeholder management": "Stakeholder Management", "problem solving": "Problem Solving",
    "problem-solving": "Problem Solving",
}

_STRIP_SUFFIX = re.compile(r"\s+(skills?|knowledge|experience|programming|language)$", re.I)


def canonical(name: str) -> str | None:
    s = (name or "").strip().strip(",;:()[]").strip()
    s = s.rstrip(".")  # keep a leading dot (".NET"), drop a trailing full stop
    if not s or len(s) > 60:
        return None
    key = re.sub(r"\s+", " ", s.lower())
    if key in ALIASES:
        return ALIASES[key]
    key2 = _STRIP_SUFFIX.sub("", key)
    if key2 in ALIASES:
        return ALIASES[key2]
    # keep the model's casing for unknown skills, but collapse whitespace
    return re.sub(r"\s+", " ", s)


def count_once_per_posting(by_posting: dict[str, list[str]]) -> tuple[Counter, dict[str, list[str]]]:
    """Return (skill -> number of postings mentioning it, skill -> posting ids)."""
    counts: Counter = Counter()
    where: dict[str, list[str]] = {}
    for pid, names in by_posting.items():
        seen: set[str] = set()
        for n in names:
            c = canonical(n)
            if c and c.lower() not in seen:
                seen.add(c.lower())
                counts[c] += 1
                where.setdefault(c, []).append(pid)
    # merge entries that differ only by case ("Sql" vs "SQL")
    merged: Counter = Counter()
    merged_where: dict[str, list[str]] = {}
    display: dict[str, str] = {}
    for name, n in counts.most_common():
        k = name.lower()
        display.setdefault(k, name)
        merged[display[k]] += n
        merged_where.setdefault(display[k], []).extend(where[name])
    return merged, merged_where
