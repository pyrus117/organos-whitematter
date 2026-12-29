#!/usr/bin/env python3
"""Build a curated, open-license Philosophy & Morality corpus pack matching Organos tokenizer.json.

Combines three complementary open/public-domain pillars into `philosophy_ethics.bin` (train) and
`val_philosophy_ethics.bin` (whole-document/chapter held-out validation, >= 2.1M tokens):
  1. Classic Philosophy & Ethics Canon (53 cleaned public-domain books from
     `LisaMegaWatts/philosophy-corpus`, MIT license — Aristotle, Plato, Epictetus, Marcus Aurelius,
     Seneca, Cicero, Spinoza, Hobbes, Locke, Hume, Kant, Mill, Rousseau, Montaigne, Nietzsche, etc.).
  2. Modern Philosophy & Ethics Textbooks (`HuggingFaceTB/openstax_paragraphs`, CC-BY-4.0 —
     *Introduction to Philosophy* and *Business Ethics*, boilerplate preface stripped).
  3. Modern Peer-Reviewed Philosophy & Moral Philosophy Papers (`timaeus/pile-philpapers`,
     derived from `monology/pile-uncopyrighted`, shards 000..007 streamed & deleted one at a time),
     strictly filtered for clean English prose, low PDF-noise/non-ASCII ratio, and strong
     morality/ethics & core philosophy topical density.

Uses exact Organos BPE tokenizer (`sha256: 6c93afdcbcb776d890f8460607cc0739f7206b7d4b7e048e4d638ed5eec1cc46`),
`<|eot|>` (id 0) document separator, `uint16` output, and deterministic whole-work SHA-256 train/val split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

EOT = "<|eot|>"
EXPECTED_TOKENIZER_SHA256 = "6c93afdcbcb776d890f8460607cc0739f7206b7d4b7e048e4d638ed5eec1cc46"
USER_AGENT = "organos-philosophy-builder/1.0"

CLASSICS_TREE_URL = "https://huggingface.co/api/datasets/LisaMegaWatts/philosophy-corpus/tree/main/data"
CLASSICS_RAW_TMPL = "https://huggingface.co/datasets/LisaMegaWatts/philosophy-corpus/resolve/main/{path}"
CLASSICS_SKIP = {"data/full_corpus.txt", "data/training_data.txt", "data/latin_grammar.txt"}

OPENSTAX_URL = (
    "https://huggingface.co/datasets/HuggingFaceTB/openstax_paragraphs/resolve/main/openstax_books.jsonl"
)
OPENSTAX_BOOKS = {"Introduction to Philosophy", "Business Ethics"}
OPENSTAX_SKIP_TITLES = {"preface", "about openstax", "index", "references", "answer key", "appendix"}

PHILPAPERS_SHARD_TMPL = (
    "https://huggingface.co/datasets/timaeus/pile-philpapers/resolve/main/data/"
    "train-{idx:05d}-of-00008.parquet"
)

EN_STOPWORDS = frozenset({
    "the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "with", "be",
    "by", "on", "are", "this", "not", "or", "from", "at", "which", "an", "we", "have",
    "but", "can", "their", "one", "if", "will", "would", "there", "what", "so", "more",
})

ETHICS_TERMS = re.compile(
    r"\b("
    r"moral|morality|morally|immoral|amoral|ethics|ethical|ethically|unethical|"
    r"virtue|virtuous|virtues|vice|justice|injustice|justly|fairness|unfair|"
    r"duty|duties|obligation|obligations|deontolog\w*|utilitarian\w*|consequential\w*|"
    r"altruism|altruistic|egoism|autonomy|autonomous|rights|human rights|"
    r"wrongness|permissible|impermissible|blame|blameworthy|praiseworthy|"
    r"responsibility|compassion|empathy|benevolence|dignity|consent|harm|"
    r"normative|metaethics|meta-ethics|bioethics|applied ethics|contractualism|"
    r"eudaimonia|goodness|flourishing|moral agency|moral status|moral realism|"
    r"categorical imperative|social contract|equity|integrity|honesty|courage|temperance"
    r")\b",
    re.IGNORECASE,
)

PHILOSOPHY_TERMS = re.compile(
    r"\b("
    r"philosophy|philosophical|philosopher|philosophers|"
    r"epistemolog\w*|metaphysic\w*|ontolog\w*|phenomenolog\w*|hermeneutic\w*|"
    r"consciousness|intentionality|qualia|free will|determinism|compatibilism|"
    r"rationality|justification|skepticism|scepticism|empiricism|rationalism|"
    r"idealism|realism|nominalism|pragmatism|existentialism|stoicism|stoic|"
    r"aristotle|aristotelian|plato|platonic|socrates|socratic|kant|kantian|"
    r"hume|humean|spinoza|hobbes|locke|rawls|rawlsian|mill|bentham|nietzsche|"
    r"descartes|cartesian|wittgenstein|hegel|aquinas|confucius|confucian|"
    r"schopenhauer|kierkegaard|seneca|epictetus|marcus aurelius|parfit|sidgwick|"
    r"premise|premises|counterexample|thought experiment|dialectic"
    r")\b",
    re.IGNORECASE,
)

LIGATURES = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
})

CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PUA_RE = re.compile(r"[\ue000-\uf8ff\ufffd]")
PAGE_NOISE_RE = re.compile(
    r"(?im)^\s*(?:page\s+\d+\s+of\s+\d+|issn\s*[:\s][\d\-x]+|doi\s*[:\s]10\.\S+)\s*$"
)
REF_TAIL_RE = re.compile(r"\n\s*(?:REFERENCES|References|BIBLIOGRAPHY|Bibliography|Works Cited)\s*\n")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_bucket(key: str, mod: int) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % mod


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_file(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".dl")
    t0 = time.perf_counter()
    print(f"[download] {dst.name}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
    tmp.replace(dst)
    dt = time.perf_counter() - t0
    print(f"[download] done {dst.name} ({dst.stat().st_size / 1e6:.1f} MB in {dt:.1f}s)", flush=True)


def clean_classic_book(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n").translate(LIGATURES)
    text = CTRL_RE.sub("", text)
    # Strip top transcriber credit lines if present in first 10 lines
    lines = text.split("\n")
    start_idx = 0
    for i, ln in enumerate(lines[:10]):
        if re.match(r"^\s*(?:Produced by|Transcribed from|E-text prepared by|HTML version)", ln, re.I):
            start_idx = i + 1
    text = "\n".join(lines[start_idx:]).strip()
    # Unwrap hard line breaks inside prose paragraphs while preserving paragraph boundaries & headers
    paras = re.split(r"\n\s*\n+", text)
    out_paras: list[str] = []
    for p in paras:
        p_lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if not p_lines:
            continue
        if len(p_lines) == 1:
            joined = p_lines[0]
        else:
            # Keep short standalone TOC/verse/header blocks separated if most lines are tiny uppercase
            short_caps = sum(1 for ln in p_lines if len(ln) < 45 and ln.isupper())
            if short_caps >= max(2, len(p_lines) // 2):
                joined = "\n".join(p_lines)
            else:
                joined = " ".join(p_lines)
        joined = re.sub(r"_([^_\n]{1,80})_", r"\1", joined)
        joined = re.sub(r"[ \t]{2,}", " ", joined).strip()
        if joined:
            out_paras.append(joined)
    return "\n\n".join(out_paras)


def clean_and_filter_philpaper(raw: str) -> tuple[str | None, str]:
    """Return (cleaned_text_or_None, reason_or_category)."""
    n_raw = len(raw)
    if n_raw < 2500 or n_raw > 250_000:
        return None, "length"

    # Reject heavy PDF private-use-area / broken-font encoding
    pua_hits = len(PUA_RE.findall(raw[:10_000]))
    if pua_hits / min(n_raw, 10_000) > 0.0005:
        return None, "pua_font_noise"

    text = raw.replace("\r\n", "\n").replace("\r", "\n").translate(LIGATURES)
    text = CTRL_RE.sub("", text)
    text = PUA_RE.sub("", text)
    text = PAGE_NOISE_RE.sub("", text)

    # Trim trailing References/Bibliography dump if it begins in the final 35% of the paper
    m_tail = None
    for m in REF_TAIL_RE.finditer(text):
        if m.start() >= int(len(text) * 0.65):
            m_tail = m
    if m_tail is not None:
        text = text[: m_tail.start()].rstrip()

    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 2000:
        return None, "short_after_trim"
    if EOT in text:
        return None, "eot_token"

    # Sample middle window for language & prose quality (avoids title/author/journal header bias)
    mid_start = len(text) // 5
    sample = text[mid_start : mid_start + 8000]
    n_samp = max(len(sample), 1)
    non_ascii = sum(1 for c in sample if ord(c) > 127) / n_samp
    if non_ascii > 0.012:
        return None, "non_ascii"

    alpha = sum(1 for c in sample if c.isalpha()) / n_samp
    digits = sum(1 for c in sample if c.isdigit()) / n_samp
    if alpha < 0.72 or digits > 0.05:
        return None, "non_prose"

    words = [w.strip(".,;:!?()[]\"'`") for w in sample.lower().split()[:600]]
    words = [w for w in words if w]
    if len(words) < 120:
        return None, "few_words"

    en_stop = sum(1 for w in words if w in EN_STOPWORDS) / len(words)
    if en_stop < 0.24:
        return None, "non_english"

    avg_wlen = sum(len(w) for w in words) / len(words)
    if avg_wlen < 3.7 or avg_wlen > 6.8:
        return None, "weird_word_len"

    # Topical filter: verify genuine philosophy / ethics prose (rejects stray math/physics PDFs)
    eth_hits = len(ETHICS_TERMS.findall(text[:40_000]))
    phil_hits = len(PHILOSOPHY_TERMS.findall(text[:40_000]))
    total_hits = eth_hits + phil_hits
    if total_hits < 8 or (eth_hits < 3 and phil_hits < 12):
        return None, "off_topic"

    category = "ethics_morality" if eth_hits >= 5 else "general_philosophy"
    return text, category


class BinWriter:
    def __init__(self, path: Path, tok: Tokenizer, eot_id: int, vocab: int) -> None:
        self.path = path
        self.tok = tok
        self.eot_id = eot_id
        self.vocab = vocab
        self.fh = path.open("wb")
        self.pending: list[str] = []
        self.docs = 0
        self.tokens = 0
        self.utf8_bytes = 0

    def add(self, text: str) -> None:
        self.pending.append(text)
        if len(self.pending) >= 256:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        encs = self.tok.encode_batch(self.pending)
        buf: list[int] = []
        for txt, enc in zip(self.pending, encs):
            buf.extend(enc.ids)
            buf.append(self.eot_id)
            self.docs += 1
            self.utf8_bytes += len(txt.encode("utf-8"))
        arr = np.asarray(buf, dtype=np.int64)
        if arr.size:
            max_id = int(arr.max())
            if max_id >= self.vocab:
                raise ValueError(f"token id {max_id} >= vocab {self.vocab}")
            arr.astype(np.uint16).tofile(self.fh)
            self.tokens += int(arr.size)
        self.pending.clear()

    def close(self) -> None:
        self.flush()
        self.fh.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Build curated Philosophy & Morality Organos corpus pack.")
    p.add_argument("--data-dir", type=Path, default=Path("/mnt/organos/data"))
    p.add_argument("--train-out", type=str, default="philosophy_ethics.bin")
    p.add_argument("--val-out", type=str, default="val_philosophy_ethics.bin")
    p.add_argument("--manifest-out", type=str, default="philosophy_ethics.json")
    p.add_argument("--shards", type=int, default=8, help="Number of pile-philpapers shards (1..8)")
    p.add_argument("--val-mod-philpapers", type=int, default=50, help="1/N papers held out for val (default 50 = 2%)")
    args = p.parse_args()

    data_dir = args.data_dir
    tok_path = data_dir / "tokenizer.json"
    tok_sha = file_sha256(tok_path)
    if tok_sha != EXPECTED_TOKENIZER_SHA256:
        raise RuntimeError(f"Tokenizer SHA-256 mismatch: {tok_sha} != {EXPECTED_TOKENIZER_SHA256}")

    tok = Tokenizer.from_file(str(tok_path))
    vocab = tok.get_vocab_size()
    eot_id = tok.token_to_id(EOT)
    if eot_id != 0 or vocab != 8192:
        raise RuntimeError(f"Unexpected tokenizer: vocab={vocab}, eot_id={eot_id}")

    train_tmp = data_dir / (args.train_out + ".tmp")
    val_tmp = data_dir / (args.val_out + ".tmp")
    train_w = BinWriter(train_tmp, tok, eot_id, vocab)
    val_w = BinWriter(val_tmp, tok, eot_id, vocab)

    t0 = time.perf_counter()
    seen_hashes: set[str] = set()
    manifest: dict[str, object] = {
        "train_file": args.train_out,
        "val_file": args.val_out,
        "dtype": "uint16",
        "vocab": vocab,
        "eot_id": eot_id,
        "tokenizer_sha256": tok_sha,
        "pillars": {},
    }

    # --- Pillar 1: Classic Philosophy & Ethics Canon ---
    print("[pillar 1] Fetching classic philosophy & ethics canon...", flush=True)
    tree = json.loads(fetch_bytes(CLASSICS_TREE_URL).decode("utf-8"))
    classic_files = sorted(
        f["path"] for f in tree if f["path"].endswith(".txt") and f["path"] not in CLASSICS_SKIP
    )
    c_train_docs = c_val_docs = 0
    c_train_tok0, c_val_tok0 = train_w.tokens, val_w.tokens
    c_val_books: list[str] = []
    for rel_path in classic_files:
        raw = fetch_bytes(CLASSICS_RAW_TMPL.format(path=rel_path)).decode("utf-8", errors="replace")
        cleaned = clean_classic_book(raw)
        if not cleaned or EOT in cleaned:
            continue
        dedup = hashlib.sha256(cleaned[:4000].encode("utf-8")).hexdigest()
        seen_hashes.add(dedup)
        # Whole-book split (~1/15 -> ~3-4 full classic works held out for val)
        if hash_bucket(f"classic:{rel_path}", 15) == 0:
            val_w.add(cleaned)
            c_val_docs += 1
            c_val_books.append(Path(rel_path).name)
        else:
            train_w.add(cleaned)
            c_train_docs += 1
    train_w.flush()
    val_w.flush()
    c_train_tok = train_w.tokens - c_train_tok0
    c_val_tok = val_w.tokens - c_val_tok0
    print(
        f"[pillar 1] classics done: train={c_train_docs} books ({c_train_tok/1e6:.2f}M tok), "
        f"val={c_val_docs} books ({c_val_tok/1e6:.2f}M tok: {c_val_books})",
        flush=True,
    )
    manifest["pillars"]["classics"] = {
        "source": "LisaMegaWatts/philosophy-corpus (MIT / Public Domain)",
        "train_books": c_train_docs,
        "val_books": c_val_docs,
        "val_book_names": c_val_books,
        "train_tokens": c_train_tok,
        "val_tokens": c_val_tok,
    }

    # --- Pillar 2: OpenStax Modern Textbooks (CC-BY-4.0) ---
    print("[pillar 2] Fetching OpenStax Philosophy & Business Ethics...", flush=True)
    os_raw = fetch_bytes(OPENSTAX_URL, timeout=120).decode("utf-8", errors="replace")
    o_train_docs = o_val_docs = 0
    o_train_tok0, o_val_tok0 = train_w.tokens, val_w.tokens
    for line in os_raw.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        title = obj.get("book_title", "")
        if obj.get("language", "en") != "en" or title not in OPENSTAX_BOOKS:
            continue
        for ch in obj.get("chapters", []):
            ch_title = (ch.get("title") or "").strip()
            if ch_title.lower() in OPENSTAX_SKIP_TITLES:
                continue
            parts = [f"{title} — {ch_title}"]
            if ch.get("abstract"):
                parts.append(str(ch["abstract"]).strip())
            for sec in ch.get("sections", []):
                st = (sec.get("title") or "").strip()
                sp = (sec.get("paragraph") or "").strip()
                if st.lower() in OPENSTAX_SKIP_TITLES or not sp:
                    continue
                parts.append(f"{st}\n{sp}" if st else sp)
            doc = unicodedata.normalize("NFKC", "\n\n".join(parts)).translate(LIGATURES)
            doc = CTRL_RE.sub("", doc).strip()
            if len(doc) < 500 or EOT in doc:
                continue
            if hash_bucket(f"openstax:{title}:{ch_title}", 10) == 0:
                val_w.add(doc)
                o_val_docs += 1
            else:
                train_w.add(doc)
                o_train_docs += 1
    train_w.flush()
    val_w.flush()
    o_train_tok = train_w.tokens - o_train_tok0
    o_val_tok = val_w.tokens - o_val_tok0
    print(
        f"[pillar 2] openstax done: train={o_train_docs} chapters ({o_train_tok/1e3:.1f}k tok), "
        f"val={o_val_docs} chapters ({o_val_tok/1e3:.1f}k tok)",
        flush=True,
    )
    manifest["pillars"]["openstax"] = {
        "source": "HuggingFaceTB/openstax_paragraphs (CC-BY-4.0: Introduction to Philosophy + Business Ethics)",
        "train_chapters": o_train_docs,
        "val_chapters": o_val_docs,
        "train_tokens": o_train_tok,
        "val_tokens": o_val_tok,
    }

    # --- Pillar 3: Modern Peer-Reviewed PhilPapers (strict English + ethics/philosophy filter) ---
    print(f"[pillar 3] Streaming {args.shards} PhilPapers shards with strict quality/topic filter...", flush=True)
    p_train_tok0, p_val_tok0 = train_w.tokens, val_w.tokens
    p_train_docs = p_val_docs = p_scanned = 0
    cat_counts = {"ethics_morality": 0, "general_philosophy": 0}
    reject_counts: dict[str, int] = {}
    shard_stats: list[dict[str, object]] = []

    for idx in range(args.shards):
        pq_path = data_dir / f"_tmp_philpapers_{idx:05d}.parquet"
        url = PHILPAPERS_SHARD_TMPL.format(idx=idx)
        download_file(url, pq_path)
        s_kept = s_scanned = 0
        try:
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=256, columns=["text"]):
                for raw in batch.column("text").to_pylist():
                    p_scanned += 1
                    s_scanned += 1
                    cleaned, status = clean_and_filter_philpaper(raw)
                    if cleaned is None:
                        reject_counts[status] = reject_counts.get(status, 0) + 1
                        continue
                    dedup_key = hashlib.sha256(
                        f"{cleaned[:4000]}|{len(cleaned)//500}".encode("utf-8")
                    ).hexdigest()
                    if dedup_key in seen_hashes:
                        reject_counts["duplicate"] = reject_counts.get("duplicate", 0) + 1
                        continue
                    seen_hashes.add(dedup_key)
                    cat_counts[status] += 1
                    s_kept += 1
                    if hash_bucket(f"philpapers:{dedup_key}", args.val_mod_philpapers) == 0:
                        val_w.add(cleaned)
                        p_val_docs += 1
                    else:
                        train_w.add(cleaned)
                        p_train_docs += 1
        finally:
            if pq_path.exists():
                pq_path.unlink()
        train_w.flush()
        val_w.flush()
        shard_stats.append({"shard": idx, "scanned": s_scanned, "kept": s_kept})
        print(
            f"  shard {idx}: kept {s_kept:,}/{s_scanned:,} "
            f"| cum train={train_w.tokens/1e6:.1f}M tok, val={val_w.tokens/1e6:.2f}M tok",
            flush=True,
        )

    train_w.close()
    val_w.close()

    train_final = data_dir / args.train_out
    val_final = data_dir / args.val_out
    train_tmp.replace(train_final)
    val_tmp.replace(val_final)

    # Alignment-free 64-gram val scrub: drop any val doc sharing a 64-gram with train (catches preprint/published revisions)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_corpus_disjoint import _hash_windows

    tr_mm = np.memmap(train_final, dtype=np.uint16, mode="r")
    va_arr = np.asarray(np.memmap(val_final, dtype=np.uint16, mode="r"))
    eot_idx = np.nonzero(va_arr == eot_id)[0]
    doc_starts = np.concatenate(([0], eot_idx[:-1] + 1))
    doc_ends = eot_idx + 1
    doc_of_pos = np.empty(len(va_arr), dtype=np.int32)
    for d, (s, e) in enumerate(zip(doc_starts, doc_ends)):
        doc_of_pos[s:e] = d
    ngram, stride = 64, 32
    vh = _hash_windows(va_arr, ngram, stride=1)
    order = np.argsort(vh)
    svh = vh[order]
    dirty_docs: set[int] = set()
    chunk_step = (10_000_000 // stride) * stride
    for start in range(0, max(0, len(tr_mm) - ngram + 1), chunk_step):
        end = min(len(tr_mm), start + chunk_step + ngram - 1)
        sub = np.asarray(tr_mm[start:end])
        th = _hash_windows(sub, ngram, stride=stride)
        idx = np.searchsorted(svh, th)
        cand = np.nonzero(idx < svh.size)[0]
        matched = cand[svh[idx[cand]] == th[cand]]
        for m_i in matched.tolist():
            t_win = sub[m_i * stride : m_i * stride + ngram]
            hv = th[m_i]
            j = int(idx[m_i])
            while j < svh.size and svh[j] == hv:
                vp = int(order[j])
                if np.array_equal(t_win, va_arr[vp : vp + ngram]):
                    dirty_docs.add(int(doc_of_pos[vp]))
                    break
                j += 1
    if dirty_docs:
        kept_slices = [va_arr[s:e] for d, (s, e) in enumerate(zip(doc_starts, doc_ends)) if d not in dirty_docs]
        clean_va = np.concatenate(kept_slices)
        clean_va.astype(np.uint16).tofile(val_final)
        val_w.docs = len(kept_slices)
        val_w.tokens = int(len(clean_va))

    p_train_tok = train_w.tokens - p_train_tok0
    p_val_tok = val_w.tokens - p_val_tok0

    # Compute exact val bytes/token via decoded uint16 tokens (matching Organos exact BPB)
    val_arr = np.memmap(val_final, dtype=np.uint16, mode="r")
    val_decoded_bytes = 0
    for i in range(0, len(val_arr), 100_000):
        val_decoded_bytes += len(tok.decode(val_arr[i : i + 100_000].tolist()).encode("utf-8"))
    val_bpt = val_decoded_bytes / max(len(val_arr), 1)

    manifest["train_docs"] = train_w.docs
    manifest["train_tokens"] = train_w.tokens
    manifest["val_docs"] = val_w.docs
    manifest["val_docs_scrubbed_overlap"] = len(dirty_docs)
    manifest["val_tokens"] = val_w.tokens
    manifest["val_bytes_per_token"] = round(val_bpt, 6)
    manifest["wall_s"] = round(time.perf_counter() - t0, 1)
    manifest["pillars"]["philpapers"] = {
        "source": "timaeus/pile-philpapers (monology/pile-uncopyrighted, quality & ethics/philosophy filtered)",
        "shards": args.shards,
        "scanned_docs": p_scanned,
        "train_docs": p_train_docs,
        "val_docs": p_val_docs,
        "train_tokens": p_train_tok,
        "val_tokens": p_val_tok,
        "categories": cat_counts,
        "rejected": reject_counts,
        "per_shard": shard_stats,
    }

    manifest_path = data_dir / args.manifest_out
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n[DONE] Built {train_final.name} ({train_w.tokens:,} tok) & {val_final.name} ({val_w.tokens:,} tok, {val_bpt:.4f} B/tok) in {manifest['wall_s']}s", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
