"""Grounded summarization helpers.

Small local LLMs hallucinate and drop facts when asked to summarise, so the
chat path first selects the key sentences from the user's own text
(extractive, verbatim — always faithful), lets the LLM compress only those
sentences, and then verifies the result: no invented numbers/names and most
key figures retained. If verification fails, the verbatim extractive
summary is used instead — correctness never depends on model strength.
"""
import re
from collections import Counter

SUMMARIZE_SIGNALS = (
    "summar", "in short", "briefly", "shorten", "condense", "tl;dr", "tldr",
    "key points", "main points", "gist", "make it shorter", "make it short",
    "short version", "one line summary", "one-line summary", "in a nutshell",
    "precis", "few lines",
)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "as", "at", "by", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "will", "would", "can", "could", "its", "it",
    "this", "that", "these", "those", "from", "into", "over", "under",
    "said", "says", "will", "also", "than", "then", "when", "while",
}

_ABBREV = ("Rs.", "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.",
           "vs.", "etc.", "e.g.", "i.e.", "U.S.", "U.K.")


def _signal_pat(s: str) -> str:
    if s == "summar":
        return r"(?<![a-z])summar\w*"
    return r"(?<![a-z])" + re.escape(s) + r"(?![a-z])"


def is_summarize_request(prompt: str) -> bool:
    t = (prompt or "").lower()
    return any(re.search(_signal_pat(s), t) for s in SUMMARIZE_SIGNALS)


def _is_instruction_line(line: str) -> bool:
    return is_summarize_request(line) and len(line) < 200


def extract_source_text(prompt: str) -> str:
    """Strip summarise-instruction framing, leaving the text to summarise.

    Handles "Summarize this in 3 lines: <text>", "<text>\nSummarize above",
    and bare pasted text (returned unchanged).
    """
    lines = [l.strip() for l in (prompt or "").strip().splitlines() if l.strip()]
    if not lines:
        return ""
    # Trailing instruction line(s), e.g. pasted text then "Summarize above:".
    while len(lines) > 1 and _is_instruction_line(lines[-1]):
        lines.pop()
    # Leading instruction, possibly sharing a line with the source via ':'.
    # (Checked on the head segment alone, so a long single-line prompt like
    # "Summarize this: <long paragraph>" also strips correctly.)
    if lines:
        first = lines[0]
        if ":" in first:
            head, tail = first.split(":", 1)
            if is_summarize_request(head) and len(head.strip()) <= 120:
                lines[0] = tail.strip()
                if not lines[0]:
                    lines.pop(0)
            elif _is_instruction_line(first):
                lines.pop(0)
        elif _is_instruction_line(first):
            lines.pop(0)
    return "\n".join(lines)


def split_sentences(text: str) -> list[str]:
    t = " ".join((text or "").split())
    for ab in _ABBREV:
        t = t.replace(ab, ab[:-1])  # drop abbrev dot so it won't split there
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", t)
    return [p.strip() for p in parts if len(p.split()) >= 4]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def target_sentence_count(prompt: str, n_sentences: int) -> int:
    m = re.search(r"(\d+)\s*(?:lines?|sentences?)", prompt.lower())
    if m:
        return max(1, min(8, int(m.group(1))))
    m = re.search(r"(\d+)\s*words?", prompt.lower())
    if m:
        return max(1, min(8, round(int(m.group(1)) / 18)))
    if n_sentences <= 3:
        return n_sentences
    return max(2, min(5, round(n_sentences * 0.35)))


def _key_features(sentence: str) -> dict:
    """Weighted key-fact features of a sentence: content words (1),
    capitalised names (4), numbers (10). Numbers are matched on the raw
    sentence (not word tokens) so two-digit figures (18%) and comma
    figures (3,645) count as the key facts they are. Numbers/names dominate
    the weight so coverage selection prioritises factual figures over prose
    volume."""
    feats = {}
    for tok in _tokens(sentence):
        if tok in _STOPWORDS or len(tok) <= 2 or tok.isdigit():
            continue
        feats[("w", tok)] = 1.0
    for num in re.findall(r"\d[\d,]*\.?\d*", sentence):
        num = num.replace(",", "").rstrip(".")
        if num:
            feats[("n", num)] = 10.0
    for name in re.findall(r"\b[A-Z][a-z]+\b|\b[A-Z]{2,}\b", sentence):
        feats[("p", name.lower())] = 4.0
    return feats


def key_coverage(selected: list[str], source: str) -> float:
    """Fraction of the source's weighted key features covered by `selected`."""
    total = {}
    for s in split_sentences(source):
        for k, w in _key_features(s).items():
            total[k] = max(total.get(k, 0.0), w)
    if not total:
        return 1.0
    covered = {}
    for s in selected:
        for k, w in _key_features(s).items():
            covered[k] = max(covered.get(k, 0.0), w)
    return sum(min(covered.get(k, 0.0), w) for k, w in total.items()) / sum(total.values())


def extractive_summary(text: str, max_sentences: int = 4, coverage_target: float = 0.9) -> list[str]:
    """Greedy coverage selection: repeatedly pick the sentence adding the most
    uncovered key-fact weight (numbers/names weighted highest) until coverage
    reaches `coverage_target` or `max_sentences` is hit. Returned in original
    order, verbatim — cannot hallucinate."""
    sentences = split_sentences(text)
    if not sentences or max_sentences >= len(sentences):
        return sentences
    feats = [_key_features(s) for s in sentences]
    # Uniqueness bonus: a feature occurring in exactly one sentence exists or
    # vanishes with that sentence, so it counts extra (must-cover facts).
    doc_freq = Counter(k for f in feats for k in f)

    def eff(k, w):
        return w * 1.5 if doc_freq[k] == 1 else w

    all_keys = {k for f in feats for k in f}
    weighted = {k: eff(k, max(f.get(k, 0.0) for f in feats)) for k in all_keys}
    total_w = sum(weighted.values())
    if total_w <= 0:
        return sentences[:max_sentences]
    uncovered = dict(weighted)
    chosen_idx: list[int] = []
    covered_w = 0.0
    while len(chosen_idx) < max_sentences and covered_w / total_w < coverage_target:
        best_i, best_gain = None, -1.0
        for i, f in enumerate(feats):
            if i in chosen_idx:
                continue
            gain = sum(min(uncovered.get(k, 0.0), eff(k, w)) for k, w in f.items())
            if i == 0:
                gain *= 1.15  # lead-sentence prior
            if gain > best_gain:
                best_i, best_gain = i, gain
        if best_i is None or best_gain <= 0:
            break
        chosen_idx.append(best_i)
        for k, w in feats[best_i].items():
            take = min(uncovered.get(k, 0.0), eff(k, w))
            covered_w += take
            uncovered[k] = uncovered.get(k, 0.0) - take
    return [sentences[i] for i in sorted(chosen_idx)]


def _numbers(text: str) -> set[str]:
    out = set()
    for n in re.findall(r"\d[\d,]*\.?\d*", text):
        n = n.replace(",", "").rstrip(".")
        if n:
            out.add(n)
    return out


def faithfulness_score(output: str, source: str) -> float:
    """Measured 0..1 faithfulness of `output` against `source`:
    number F1 (precision+recall), capitalised-name recall, and content-word
    precision, weighted 0.5/0.3/0.2. Recorded as the run's accuracy so routing
    stats reflect measured quality, not mere non-emptiness."""
    if not output or not output.strip():
        return 0.0
    out_nums, src_nums = _numbers(output), _numbers(source)
    if src_nums or out_nums:
        inter = len(out_nums & src_nums)
        precision = inter / len(out_nums) if out_nums else 0.0
        recall = inter / len(src_nums) if src_nums else 1.0
        num_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    else:
        num_f1 = 1.0

    src_names = {n.lower() for n in re.findall(r"\b[A-Z][a-z]+\b|\b[A-Z]{2,}\b", source)}
    out_tokens = set(_tokens(output))
    name_recall = (
        sum(1 for n in src_names if n in out_tokens) / len(src_names)
        if src_names else 1.0
    )

    src_words = set(_tokens(source))
    out_words = [t for t in _tokens(output) if t not in _STOPWORDS and len(t) > 2]
    content_precision = (
        sum(1 for t in out_words if t in src_words) / len(out_words)
        if out_words else 0.0
    )
    return round(0.5 * num_f1 + 0.3 * name_recall + 0.2 * content_precision, 4)


def is_faithful(output: str, source: str) -> bool:
    """Verify a compressed summary against its source text:
    - no numbers in the output that are absent from the source
    - at least 90% of the source's distinct numbers retained
    - no invented capitalised names (sentence-initial words excluded)
    - majority of output content words actually occur in the source
    """
    if not output or not output.strip():
        return False
    out_nums, src_nums = _numbers(output), _numbers(source)
    if out_nums - src_nums:
        return False
    if src_nums and len(out_nums & src_nums) < 0.9 * len(src_nums):
        return False

    src_capitalized = set(re.findall(r"\b[A-Z][a-z]+", source)) | set(re.findall(r"\b[A-Z]{2,}\b", source))
    for sent in re.split(r"(?<=[.!?])\s+", output.strip()):
        toks = re.findall(r"[A-Za-z]+", sent)
        for tok in toks[1:]:  # skip sentence-initial word
            if re.fullmatch(r"[A-Z][a-z]+|[A-Z]{2,}", tok) and tok not in src_capitalized:
                return False

    # Name recall: capitalised mid-sentence names in the source (people,
    # places, organisations) must mostly survive compression.
    src_names = set()
    for sent in re.split(r"(?<=[.!?])\s+", source.strip()):
        toks = re.findall(r"[A-Za-z]+", sent)
        for tok in toks[1:]:  # skip sentence-initial word
            if re.fullmatch(r"[A-Z][a-z]+|[A-Z]{2,}", tok):
                src_names.add(tok.lower())
    if src_names:
        out_toks = set(_tokens(output))
        if sum(1 for n in src_names if n in out_toks) / len(src_names) < 0.8:
            return False

    src_words = set(_tokens(source))
    out_words = [t for t in _tokens(output) if t not in _STOPWORDS and len(t) > 2]
    if out_words:
        overlap = sum(1 for t in out_words if t in src_words) / len(out_words)
        if overlap < 0.5:
            return False
    return True
