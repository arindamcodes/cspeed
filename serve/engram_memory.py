#!/usr/bin/env python3
"""Option A: DeepSeek Engram-Style CPU Contextual & Factual Memory Engine.

Zero-training, O(1) multi-head N-gram + entity hash memory store running 100% on CPU RAM.
Designed to sit in front of CogitX-Speed (Gemma 4 12B QAT) so that:
  1. Factual needles, SKUs, prices, user constraints, and earlier tool outputs survive
     124K context growth and compaction with near-100% exact recall.
  2. A DeepSeek Engram-style context gate suppresses irrelevant hits (alpha < threshold -> 0).
  3. Retrieved facts are injected ONLY at the prompt tail (never mutating the 8K system/tool
     prefix), preserving 97-99% Cascade VRAM prefix cache hit rates and peak throughput.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-/$₹%:]*", re.IGNORECASE)
_ENTITY_RE = re.compile(
    r"(?:"
    r"[A-Z]{2,}[A-Z0-9_-]*\d+[A-Z0-9_-]*"          # SKU / IDs like SKU-4821, ORD-99102, EXP0-0142
    r"|[$₹€£]\s?\d+(?:[.,]\d+)?"                  # prices like $149.99, ₹4500
    r"|\b\d{3,}(?:[.,]\d+)?\b"                    # numeric IDs / quantities
    r"|\b[a-z]+_[a-z0-9_]+\b"                     # snake_case tool / param names
    r")"
)
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "you", "your", "our", "their", "what", "which", "when",
    "where", "who", "how", "why", "can", "could", "would", "should", "will", "about",
    "into", "over", "after", "before", "between", "under", "above", "please", "tell",
    "give", "find", "show", "need", "want", "using", "call", "now", "also", "then",
})


def canonicalize_text(text: str) -> str:
    """Engram-style NFKC normalization + case-folding + whitespace collapse."""
    norm = unicodedata.normalize("NFKC", text or "")
    return " ".join(norm.lower().split())


def _light_stem(tok: str) -> str:
    """Lightweight morphological canonicalization (mirrors Engram tokenizer compression)."""
    if len(tok) <= 4 or any(c.isdigit() for c in tok):
        return tok
    for suf in ("ies", "ing", "ers", "ens", "es", "ed", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            if suf == "ies":
                return tok[:-3] + "y"
            if suf == "ens":
                return tok[:-3]
            return tok[: -len(suf)]
    if tok.endswith("y") and len(tok) >= 6:
        return tok[:-1]
    return tok


def tokenize_canonical(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(canonicalize_text(text))
    out: list[str] = []
    for t in raw:
        out.append(_light_stem(t))
        if "_" in t:
            for part in t.split("_"):
                if len(part) >= 2:
                    out.append(_light_stem(part))
    return out


def extract_entities(text: str) -> list[str]:
    raw = _ENTITY_RE.findall(text or "")
    seen: set[str] = set()
    out: list[str] = []
    for e in raw:
        c = canonicalize_text(e).replace(" ", "")
        if len(c) >= 2 and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _multi_head_hashes(ngrams: list[tuple[str, ...]], n_heads: int = 2, n_buckets: int = 1 << 18) -> list[int]:
    """Deterministic multi-head prime-modulo N-gram hashing (mirrors DeepSeek Engram addressing)."""
    mask = n_buckets - 1
    primes = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93)
    out: list[int] = []
    for ng in ngrams:
        raw = "\x1f".join(ng).encode("utf-8")
        base = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
        for h in range(n_heads):
            x = ((base ^ primes[h]) * primes[(h + 1) & 3]) & 0xFFFFFFFFFFFFFFFF
            x ^= x >> 31
            out.append((h << 20) | (x & mask))
    return out


@dataclass
class EngramFact:
    fact_id: int
    session_id: str
    turn_idx: int
    kind: str  # "user_fact" | "tool_result" | "policy" | "summary"
    text: str
    tokens: list[str] = field(default_factory=list)
    entities: set[str] = field(default_factory=set)
    timestamp: float = field(default_factory=time.time)


class EngramMemoryStore:
    """CPU-resident O(1) multi-head N-gram + entity hash memory with context-aware gating."""

    def __init__(self, n_heads: int = 2, n_buckets: int = 1 << 18, gate_threshold: float = 0.22):
        self.n_heads = n_heads
        self.n_buckets = n_buckets
        self.gate_threshold = gate_threshold

        self.facts: list[EngramFact] = []
        self.ngram_index: dict[int, list[int]] = defaultdict(list)
        self.entity_index: dict[str, list[int]] = defaultdict(list)
        self.term_index: dict[str, list[int]] = defaultdict(list)
        self.doc_freq: dict[str, int] = defaultdict(int)

    def ingest(self, session_id: str, turn_idx: int, text: str, kind: str = "user_fact") -> int:
        """Index a factual turn, policy clause, or tool output in O(|text|) CPU time."""
        fid = len(self.facts)
        toks = [t for t in tokenize_canonical(text) if len(t) >= 2 and t not in _STOPWORDS]
        ents = set(extract_entities(text))
        fact = EngramFact(
            fact_id=fid,
            session_id=session_id,
            turn_idx=turn_idx,
            kind=kind,
            text=text.strip(),
            tokens=toks,
            entities=ents,
        )
        self.facts.append(fact)

        # 1. Exact entity hash buckets (highest precision for SKUs, prices, order IDs, tool names)
        for e in ents:
            self.entity_index[e].append(fid)

        # 2. Multi-head 2-gram & 3-gram Engram hash buckets
        ngrams: list[tuple[str, ...]] = []
        n = len(toks)
        for i in range(n - 1):
            ngrams.append((toks[i], toks[i + 1]))
        for i in range(n - 2):
            ngrams.append((toks[i], toks[i + 1], toks[i + 2]))
        seen_b: set[int] = set()
        for b in _multi_head_hashes(ngrams, self.n_heads, self.n_buckets):
            if b not in seen_b:
                seen_b.add(b)
                self.ngram_index[b].append(fid)

        # 3. Canonical unigram inverted index (IDF-weighted fallback for paraphrases)
        seen_t: set[str] = set()
        for t in toks:
            if t not in seen_t:
                seen_t.add(t)
                self.term_index[t].append(fid)
                self.doc_freq[t] += 1
        return fid

    def ingest_messages(self, session_id: str, messages: list[dict[str, Any]]) -> int:
        """Extract and index all factual turns + tool responses from a conversation history."""
        added = 0
        for idx, m in enumerate(messages):
            role = m.get("role", "")
            if role == "system":
                continue  # System prompt stays pinned in Cascade VRAM prefix
            content = m.get("content") or ""
            if isinstance(content, list):
                content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            content = str(content).strip()
            if not content:
                continue
            kind = "tool_result" if role == "tool" else ("assistant_fact" if role == "assistant" else "user_fact")
            # Split long messages into compact sentence/line chunks (~40-80 words) for sharp retrieval
            chunks = [c.strip() for c in re.split(r"\n{2,}|(?<=[.!?])\s+(?=[A-Z0-9\[])", content) if len(c.strip()) >= 12]
            buf = []
            buf_words = 0
            for ch in chunks:
                w = len(ch.split())
                if buf_words + w > 75 and buf:
                    self.ingest(session_id, idx, " ".join(buf), kind=kind)
                    added += 1
                    buf, buf_words = [], 0
                buf.append(ch)
                buf_words += w
            if buf:
                self.ingest(session_id, idx, " ".join(buf), kind=kind)
                added += 1
        return added

    def retrieve(
        self,
        query: str,
        session_id: str | None = None,
        top_k: int = 4,
        max_chars: int = 1100,
    ) -> tuple[list[tuple[float, EngramFact]], float]:
        """O(1) multi-head lookup + context-aware gate (returns gated facts and latency_ms)."""
        t0 = time.perf_counter()
        if not self.facts:
            return [], 0.0

        q_toks = [t for t in tokenize_canonical(query) if len(t) >= 2 and t not in _STOPWORDS]
        q_ents = set(extract_entities(query))
        if not q_toks and not q_ents:
            return [], (time.perf_counter() - t0) * 1000.0

        scores: dict[int, float] = defaultdict(float)
        n_docs = max(1, len(self.facts))

        # 1. Exact Entity Lookup (high weight: SKUs, prices, IDs, snake_case tools)
        for e in q_ents:
            for fid in self.entity_index.get(e, ()):
                scores[fid] += 4.5

        # 2. Multi-head 2-gram & 3-gram Engram Hash Lookup
        q_ngrams: list[tuple[str, ...]] = []
        for i in range(len(q_toks) - 1):
            q_ngrams.append((q_toks[i], q_toks[i + 1]))
        for i in range(len(q_toks) - 2):
            q_ngrams.append((q_toks[i], q_toks[i + 1], q_toks[i + 2]))
        ngram_hits: dict[int, int] = defaultdict(int)
        for b in _multi_head_hashes(q_ngrams, self.n_heads, self.n_buckets):
            for fid in self.ngram_index.get(b, ()):
                ngram_hits[fid] += 1
        for fid, hits in ngram_hits.items():
            scores[fid] += (hits / max(1, self.n_heads)) * 2.2

        # 3. IDF-weighted canonical unigram matches
        unique_q = list(dict.fromkeys(q_toks))
        max_possible_idf = 0.0
        for t in unique_q:
            df = self.doc_freq.get(t, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            max_possible_idf += idf
            for fid in self.term_index.get(t, ()):
                scores[fid] += idf

        if not scores:
            return [], (time.perf_counter() - t0) * 1000.0

        # 4. Context-Aware Engram Gate: normalize score -> alpha in [0, 1]; close gate if below threshold!
        # Use bounded effective query mass so longer natural-language questions don't starve high-IDF entity/fact hits.
        eff_idf = min(max_possible_idf, 8.0)
        denom = max(2.5, 0.55 * eff_idf + 2.5 * len(q_ents))
        ranked: list[tuple[float, EngramFact]] = []
        for fid, raw in scores.items():
            fact = self.facts[fid]
            if session_id is not None and fact.session_id != session_id:
                continue
            kind_mul = 1.15 if fact.kind == "tool_result" else 1.0
            alpha = 1.0 - math.exp(-1.25 * (raw * kind_mul) / denom)
            if alpha >= self.gate_threshold:
                ranked.append((alpha, fact))

        ranked.sort(key=lambda x: (-x[0], -x[1].turn_idx))
        selected: list[tuple[float, EngramFact]] = []
        used_chars = 0
        for alpha, fact in ranked:
            if len(selected) >= top_k:
                break
            if used_chars + len(fact.text) > max_chars and selected:
                continue
            selected.append((alpha, fact))
            used_chars += len(fact.text)

        return selected, (time.perf_counter() - t0) * 1000.0

    def format_tail_memory_block(self, retrieved: list[tuple[float, EngramFact]]) -> str:
        """Format gated facts as a compact tail block (never modifies the pinned 8K system prefix)."""
        if not retrieved:
            return ""
        lines = ["[VERIFIED MEMORY — RETRIEVED FROM EARLIER TURNS & TOOL OUTPUTS]"]
        for alpha, f in retrieved:
            lines.append(f"- (turn {f.turn_idx}, {f.kind}, conf={alpha:.2f}): {f.text}")
        lines.append("[END VERIFIED MEMORY]")
        return "\n".join(lines)


class EngramSessionManager:
    """Thread-safe, LRU-bounded per-session CPU Engram memory manager with verbatim tail deduplication.

    Zero bloat on short/uncompacted conversations: retrieved facts that already appear verbatim in
    the recent active prompt tail are suppressed automatically, so the Engram gate only opens when
    a query references buried (32K-124K) or post-compaction evicted facts/tool results.
    """

    def __init__(self, max_sessions: int = 512, gate_threshold: float = 0.20):
        import threading
        self._lock = threading.Lock()
        self._max_sessions = max_sessions
        self._gate_threshold = gate_threshold
        self._sessions: dict[str, tuple[EngramMemoryStore, float, set[str]]] = {}

    def _get_or_create(self, session_id: str) -> tuple[EngramMemoryStore, set[str]]:
        now = time.time()
        entry = self._sessions.get(session_id)
        if entry is not None:
            store, _, seen = entry
            self._sessions[session_id] = (store, now, seen)
            return store, seen
        if len(self._sessions) >= self._max_sessions:
            oldest_sid = min(self._sessions.items(), key=lambda kv: kv[1][1])[0]
            self._sessions.pop(oldest_sid, None)
        store = EngramMemoryStore(gate_threshold=self._gate_threshold)
        seen: set[str] = set()
        self._sessions[session_id] = (store, now, seen)
        return store, seen

    def augment_messages(self, session_id: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Index earlier turns/tool outputs on CPU and tail-inject ONLY missing/buried gated facts."""
        if not session_id or not messages:
            return messages
        # Find the final user message (query) and never touch the system prompt (preserves Cascade prefix cache!)
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break
        if last_user_idx < 0:
            return messages

        def _as_text(c: Any) -> str:
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
            return ""

        query_text = _as_text(messages[last_user_idx].get("content"))
        if len(query_text.strip()) < 8:
            return messages

        # Active recent tail text (last ~2500 chars across recent non-system messages) for verbatim deduplication
        recent_parts: list[str] = []
        recent_chars = 0
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "system":
                continue
            txt = _as_text(messages[i].get("content"))
            if txt:
                recent_parts.append(txt)
                recent_chars += len(txt)
                if recent_chars >= 2500:
                    break
        active_tail_canon = canonicalize_text(" ".join(recent_parts))
        active_tail_ents = set(extract_entities(" ".join(recent_parts)))

        with self._lock:
            store, seen_hashes = self._get_or_create(session_id)
            # Ingest non-system messages prior to current turn (deduplicated by content hash)
            for idx, m in enumerate(messages[:last_user_idx]):
                role = m.get("role", "")
                if role == "system":
                    continue
                txt = _as_text(m.get("content")).strip()
                if len(txt) < 12:
                    continue
                # Skip injecting synthetic compacted summaries into factual memory
                if txt.startswith("[COMPACTED CONVERSATION SUMMARY]") or txt.startswith("[VERIFIED MEMORY"):
                    continue
                h = hashlib.blake2b(f"{role}:{txt}".encode("utf-8"), digest_size=8).hexdigest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    store.ingest_messages(session_id, [m])

            hits, _ = store.retrieve(query_text, session_id=session_id, top_k=4, max_chars=1000)

        # Deduplicate: keep only facts whose content/entities are NOT already verbatim in the active prompt tail
        missing: list[tuple[float, EngramFact]] = []
        for alpha, f in hits:
            f_canon = canonicalize_text(f.text)
            if f_canon and f_canon in active_tail_canon:
                continue
            if f.entities and f.entities.issubset(active_tail_ents) and len(f_canon) < 180:
                continue
            missing.append((alpha, f))

        if not missing:
            return messages

        block = store.format_tail_memory_block(missing)
        out = list(messages)
        orig = dict(out[last_user_idx])
        c = orig.get("content")
        if isinstance(c, str):
            orig["content"] = f"{block}\n\n{c}"
        elif isinstance(c, list):
            orig["content"] = [{"type": "text", "text": block + "\n\n"}] + list(c)
        out[last_user_idx] = orig
        return out


GLOBAL_ENGRAM_MEMORY = EngramSessionManager()


if __name__ == "__main__":
    # Quick local sanity & CPU latency microbenchmark (10,000 facts)
    store = EngramMemoryStore()
    t0 = time.perf_counter()
    for i in range(10000):
        store.ingest(
            f"exp_{i % 8}",
            i,
            f"Policy clause {i}: SKU-ART-{i:05d} waterproof jacket price ${60 + (i % 180)} "
            f"warehouse WH-{i % 12} allergy_safe=true return_window={14 + (i % 30)} days.",
            kind="tool_result" if i % 3 == 0 else "user_fact",
        )
    ingest_ms = (time.perf_counter() - t0) * 1000.0
    latencies = []
    hits = 0
    for q_idx in range(200):
        target = q_idx * 47
        res, ms = store.retrieve(
            f"What is the price and return window for SKU-ART-{target:05d}?",
            session_id=f"exp_{target % 8}",
            top_k=3,
        )
        latencies.append(ms)
        if res and f"SKU-ART-{target:05d}" in res[0][1].text:
            hits += 1
    latencies.sort()
    print(
        f"Ingested 10,000 facts in {ingest_ms:.1f} ms | "
        f"Exact top-1 recall: {hits}/200 ({hits / 2:.1f}%) | "
        f"Lookup p50={latencies[100]:.3f} ms p99={latencies[197]:.3f} ms"
    )
