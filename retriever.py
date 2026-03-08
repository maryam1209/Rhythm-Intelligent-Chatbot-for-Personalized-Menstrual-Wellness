"""
rag/retriever.py  — ADVANCED RAG
=================================
Full pipeline:
  1. Query Rewriting   — LLM expands casual language → medical terms
  2. Query Routing     — picks index/source weights by topic
  3. Hybrid Search     — BM25 sparse + FAISS dense fused with RRF
  4. Cross-encoder Reranking — top-20 → top-5 precision rerank
  5. Contextual Compression  — extract most relevant sentence per chunk
  6. Confidence scoring      — per-result and aggregate
"""

import json
import numpy as np
from pathlib import Path
from functools import lru_cache
from sentence_transformers import SentenceTransformer
import faiss

INDEX_FILE  = Path("data/vectorstore/faiss_index/index.faiss")
META_FILE   = Path("data/vectorstore/metadata.jsonl")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ─────────────────────────────────────────────
# LOADERS (cached — loaded once per session)
# ─────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_model():
    return SentenceTransformer(EMBED_MODEL)

@lru_cache(maxsize=1)
def _load_faiss():
    if not INDEX_FILE.exists():
        raise FileNotFoundError("FAISS index not found. Run: python pipeline/run_pipeline.py")
    return faiss.read_index(str(INDEX_FILE))

@lru_cache(maxsize=1)
def _load_metadata():
    if not META_FILE.exists():
        raise FileNotFoundError("Metadata not found. Run: python pipeline/run_pipeline.py")
    records = []
    with open(META_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line.strip()))
            except Exception:
                continue
    return records

@lru_cache(maxsize=1)
def _load_bm25():
    try:
        from rank_bm25 import BM25Okapi
        metadata = _load_metadata()
        corpus   = [
            f"{r.get('question','')} {r.get('answer','')}".lower().split()
            for r in metadata
        ]
        return BM25Okapi(corpus)
    except ImportError:
        print("[BM25] rank_bm25 not installed — pip install rank-bm25")
        return None
    except Exception as e:
        print(f"[BM25] Failed: {e}")
        return None

@lru_cache(maxsize=1)
def _load_cross_encoder():
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception as e:
        print(f"[RERANKER] CrossEncoder unavailable: {e}")
        return None

def is_index_ready() -> bool:
    return INDEX_FILE.exists() and META_FILE.exists()


# ─────────────────────────────────────────────
# STEP 1 — QUERY REWRITING
# ─────────────────────────────────────────────

# Fast keyword expansion map (fallback when no API key)
_EXPANSIONS = {
    "cramp":          ["dysmenorrhea", "menstrual cramps", "period pain"],
    "cramps":         ["dysmenorrhea", "menstrual cramps", "uterine contractions"],
    "tired":          ["fatigue", "menstrual fatigue", "premenstrual exhaustion"],
    "exhausted":      ["fatigue", "low energy menstrual"],
    "bloat":          ["bloating", "water retention premenstrual"],
    "bloating":       ["premenstrual bloating", "abdominal distension"],
    "mood":           ["mood swings", "premenstrual dysphoria", "pmdd"],
    "anxious":        ["premenstrual anxiety", "hormonal anxiety"],
    "sad":            ["premenstrual depression", "luteal mood changes"],
    "acne":           ["hormonal acne", "premenstrual breakout androgens"],
    "headache":       ["menstrual migraine", "hormonal headache"],
    "heavy":          ["menorrhagia", "heavy menstrual bleeding hypermenorrhea"],
    "irregular":      ["oligomenorrhea", "anovulation irregular menstruation"],
    "missed period":  ["amenorrhea", "absent menstruation"],
    "pcos":           ["polycystic ovary syndrome", "anovulation hyperandrogenism"],
    "sleep":          ["insomnia premenstrual", "sleep disturbance hormonal"],
    "discharge":      ["vaginal discharge", "leukorrhea cervical mucus"],
    "nausea":         ["menstrual nausea", "premenstrual nausea hormonal"],
}

_PHASE_TERMS = {
    "Menstrual":   ["menstruation menses dysmenorrhea prostaglandins"],
    "Follicular":  ["folliculogenesis estrogen rise FSH"],
    "Ovulation":   ["ovulation LH surge luteinizing hormone"],
    "Luteal":      ["progesterone luteal phase premenstrual corpus luteum"],
}


def _expand_keywords(query: str, phase: str) -> list:
    q = query.lower()
    expanded = [query]
    for term, exps in _EXPANSIONS.items():
        if term in q:
            expanded.extend(exps[:2])
    if phase and phase in _PHASE_TERMS:
        expanded.append(f"{query} {_PHASE_TERMS[phase][0]}")
    return list(dict.fromkeys(expanded))[:5]


def _expand_llm(query: str, phase: str, api_key: str) -> list:
    import re, json as _json
    try:
        from groq import Groq
        phase_ctx = f"User is in the {phase} phase." if phase else ""
        prompt = (
            f"{phase_ctx}\nUser message: \"{query}\"\n\n"
            "Generate 4 short medical search queries (5-8 words each) "
            "covering medical terms, synonyms, and related conditions.\n"
            "Return ONLY a JSON array: [\"query1\", \"query2\", \"query3\", \"query4\"]"
        )
        resp = Groq(api_key=api_key).chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3, max_tokens=120,
        )
        raw   = resp.choices[0].message.content.strip()
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if match:
            qs = _json.loads(match.group())
            if isinstance(qs, list):
                return [query] + [str(q) for q in qs[:4]]
    except Exception:
        pass
    return _expand_keywords(query, phase)


def rewrite_query(query: str, phase: str = None, api_key: str = "") -> list:
    if api_key:
        return _expand_llm(query, phase, api_key)
    return _expand_keywords(query, phase)


# ─────────────────────────────────────────────
# STEP 2 — QUERY ROUTING
# ─────────────────────────────────────────────

_MENST_SIGNALS   = ["period","menstrual","cycle","cramp","flow","bleeding","spotting",
                    "irregular","amenorrhea","dysmenorrhea","ovulation","luteal",
                    "follicular","pms","pmdd","menopause","menarche","myth","taboo"]
_PCOS_SIGNALS    = ["pcos","polycystic","hirsutism","hair growth","androgen",
                    "testosterone","prolactin","fsh","lh","amh","ovarian cyst"]
_GENERAL_SIGNALS = ["nutrition","diet","exercise","sleep","vitamin","iron",
                    "calcium","thyroid","contraception","pregnancy","fertility"]

_PHASE_TAG_MAP = {
    "Menstrual":   ["pain","flow","menstrual_cycle"],
    "Follicular":  ["nutrition","hormones"],
    "Ovulation":   ["fertility","hormones"],
    "Luteal":      ["mood","pcos","nutrition"],
}


def _route(query: str, phase: str):
    q = query.lower()
    ms = sum(1 for s in _MENST_SIGNALS   if s in q)
    ps = sum(1 for s in _PCOS_SIGNALS    if s in q)
    gs = sum(1 for s in _GENERAL_SIGNALS if s in q)
    phase_tags = _PHASE_TAG_MAP.get(phase, [])

    if ps >= 2 or "pcos" in q:
        return "pcos",    ["MENST-MenstrualHealth","MedQuad-NIH"], phase_tags + ["pcos","hormones"], 2.0
    if ms >= gs:
        return "menst",   ["MENST-MenstrualHealth"],               phase_tags + ["menstrual_cycle"], 1.5
    return     "general", ["ChatDoctor-HealthCareMagic-100k"],      phase_tags + ["nutrition"],       1.5


# ─────────────────────────────────────────────
# STEP 3 — HYBRID SEARCH (BM25 + FAISS + RRF)
# ─────────────────────────────────────────────

def _dense(query: str, k: int) -> list:
    model    = _load_model()
    index    = _load_faiss()
    metadata = _load_metadata()
    vec      = model.encode([query], normalize_embeddings=True,
                             convert_to_numpy=True).astype(np.float32)
    scores, ids = index.search(vec, min(k, index.ntotal))
    results = []
    for sc, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        r = metadata[idx].copy()
        r["dense_score"] = float(sc)
        r["chunk_id"]    = int(idx)
        results.append(r)
    return results


def _sparse(query: str, k: int) -> list:
    bm25     = _load_bm25()
    metadata = _load_metadata()
    if bm25 is None:
        return []
    scores      = bm25.get_scores(query.lower().split())
    top_indices = np.argsort(scores)[::-1][:k]
    results     = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        r = metadata[idx].copy()
        r["sparse_score"] = float(scores[idx])
        r["chunk_id"]     = int(idx)
        results.append(r)
    return results


def _rrf(dense: list, sparse: list, k: int = 60) -> list:
    """Reciprocal Rank Fusion — handles different score scales cleanly."""
    tally = {}
    for rank, r in enumerate(dense):
        cid = r["chunk_id"]
        tally.setdefault(cid, {"record": r, "rrf": 0.0})
        tally[cid]["rrf"] += 1.0 / (k + rank + 1)
    for rank, r in enumerate(sparse):
        cid = r["chunk_id"]
        tally.setdefault(cid, {"record": r, "rrf": 0.0})
        tally[cid]["rrf"] += 1.0 / (k + rank + 1)
    fused = []
    for cid, data in tally.items():
        rec          = data["record"].copy()
        rec["score"] = data["rrf"]
        fused.append(rec)
    return sorted(fused, key=lambda x: x["score"], reverse=True)


def _dedup(results: list) -> list:
    seen = {}
    for r in results:
        cid = r["chunk_id"]
        if cid not in seen or r.get("score", 0) > seen[cid].get("score", 0):
            seen[cid] = r
    return list(seen.values())


# ─────────────────────────────────────────────
# STEP 4 — CROSS-ENCODER RERANKING
# ─────────────────────────────────────────────

def _rerank(query: str, candidates: list, top_k: int) -> list:
    model = _load_cross_encoder()
    if model is None or len(candidates) <= top_k:
        return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)[:top_k]
    try:
        pairs  = [(query, f"{r.get('question','')} {r.get('answer','')[:300]}") for r in candidates]
        scores = model.predict(pairs, show_progress_bar=False)
        for i, r in enumerate(candidates):
            r["rerank_score"] = float(scores[i])
        return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
    except Exception as e:
        print(f"[RERANKER] {e}")
        return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)[:top_k]


# ─────────────────────────────────────────────
# STEP 5 — CONTEXTUAL COMPRESSION
# ─────────────────────────────────────────────

def _compress(query: str, text: str, max_sents: int = 3) -> str:
    import re
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    if len(sents) <= max_sents:
        return text
    qwords = set(query.lower().split())
    scored = [(len(set(s.lower().split()) & qwords) + (1.0 if i == 0 else 0), i, s)
              for i, s in enumerate(sents)]
    top = sorted(scored, key=lambda x: -x[0])[:max_sents]
    top = sorted(top, key=lambda x: x[1])
    return " ".join(s for _, _, s in top)


# ─────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────

def retrieve(
    query: str,
    phase: str       = None,
    top_k: int       = 5,
    min_score: float = 0.0,
    api_key: str     = "",
) -> list:
    """
    Full advanced RAG retrieval.

    Returns list of result dicts with:
      question, answer, compressed_answer, source, score,
      rerank_score, topic_tags, metadata (MENST topic/keywords/age_group/region)
    """
    if not is_index_ready():
        return []

    # 1. Query rewriting
    queries = rewrite_query(query, phase=phase, api_key=api_key)

    # 2. Routing
    route_name, boost_srcs, topic_tags, km = _route(query, phase)
    fetch_k = int(top_k * km * 4)

    # 3. Hybrid search over all expanded queries
    all_dense, all_sparse = [], []
    for q in queries[:3]:
        all_dense.extend(_dense(q, fetch_k))
        all_sparse.extend(_sparse(q, fetch_k))

    all_dense  = _dedup(all_dense)
    all_sparse = _dedup(all_sparse)

    # RRF fusion
    fused = _rrf(all_dense, all_sparse)

    # Source boost
    for r in fused:
        if r.get("source") in boost_srcs:
            r["score"] = min(1.0, r["score"] + 0.08)

    # Topic affinity boost
    tag_set = set(topic_tags)
    for r in fused:
        overlap   = len(set(r.get("topic_tags", [])) & tag_set)
        r["score"] = r["score"] + overlap * 0.02

    fused = sorted(fused, key=lambda x: x["score"], reverse=True)

    # 4. Rerank top candidates
    candidates = fused[:int(top_k * 4)]
    results    = _rerank(query, candidates, top_k=top_k)

    # 5. Contextual compression
    for r in results:
        r["compressed_answer"] = _compress(query, r.get("answer", ""))

    return results


# ─────────────────────────────────────────────
# PROMPT FORMATTING
# ─────────────────────────────────────────────

def format_context_for_prompt(results: list) -> str:
    if not results:
        return "No relevant knowledge base passages found for this query."

    lines = ["RETRIEVED MEDICAL KNOWLEDGE — ground your response in these sources:"]
    for i, r in enumerate(results, 1):
        conf    = r.get("rerank_score", r.get("score", 0))
        source  = r.get("source", "Unknown")
        meta    = r.get("metadata", {})
        topic   = meta.get("topic") or ", ".join(r.get("topic_tags", []))
        age_grp = meta.get("age_group", "")
        region  = meta.get("region", "")
        extra   = f" | Age: {age_grp}" if age_grp else ""
        extra  += f" | Region: {region}" if region and region != "nan" else ""

        lines.append(f"\n[Source {i}: {source} | Topic: {topic}{extra} | Conf: {conf:.3f}]")
        lines.append(f"Q: {r.get('question','')}")
        lines.append(f"A: {r.get('compressed_answer', r.get('answer',''))[:450]}")

    lines.append(
        "\nCite sources inline. If none address the question, say so "
        "and advise the user to consult a healthcare provider."
    )
    return "\n".join(lines)


def get_confidence_level(results: list) -> dict:
    if not results:
        return {"level": "none", "label": "No sources found", "score": 0.0}
    top = results[0].get("rerank_score", results[0].get("score", 0))
    if top >= 0.70:
        return {"level": "high",   "label": "High confidence",                    "score": round(top, 3)}
    if top >= 0.35:
        return {"level": "medium", "label": "Medium confidence",                   "score": round(top, 3)}
    return     {"level": "low",    "label": "Low confidence — verify with doctor", "score": round(top, 3)}
