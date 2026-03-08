"""
rag/citation.py
===============
Formats citations from retrieved RAG passages for display in the UI.
Every response that uses RAG context must show its sources.
"""

from typing import List


def format_citations(results: list) -> str:
    """
    Build a citation block to append to every RAG-grounded response.
    Shown in the UI below the chatbot response.
    """
    if not results:
        return ""

    seen_sources = {}
    for r in results:
        src = r["source"]
        if src not in seen_sources:
            seen_sources[src] = r.get("source_url", "")

    lines = ["---", "📚 **Sources used in this response:**"]
    for i, (source, url) in enumerate(seen_sources.items(), 1):
        if url:
            lines.append(f"{i}. [{source}]({url})")
        else:
            lines.append(f"{i}. {source}")

    lines.append(
        "\n⚕️ *Rhythm provides health information, not medical advice. "
        "Always consult a qualified healthcare provider for diagnosis and treatment.*"
    )
    return "\n".join(lines)


def format_sidebar_citations(results: list) -> list:
    """Return a list of citation dicts for sidebar display."""
    if not results:
        return []
    seen = {}
    for r in results:
        src = r["source"]
        if src not in seen:
            seen[src] = {
                "source": src,
                "url": r.get("source_url", ""),
                "score": round(r["score"], 2),
                "tags": r.get("topic_tags", []),
            }
    return list(seen.values())
