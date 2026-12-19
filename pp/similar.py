"""Pure-Python TF-IDF retrieval for similarity-based few-shot selection (no downloads)."""
import math, re
from collections import Counter

_TOK = re.compile(r"[A-Za-z]+|0+|[^\sA-Za-z0]")

def tokens(text):
    # digits -> 0 so the FORMAT of dates/amounts/ids is what matches, not the exact numbers
    return [t.lower() for t in _TOK.findall(re.sub(r"\d", "0", text))]

class TfidfIndex:
    def __init__(self, texts):
        docs = [Counter(tokens(t)) for t in texts]
        df = Counter(w for d in docs for w in d)
        n = len(texts)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts):
        v = {w: c * self.idf[w] for w, c in counts.items() if w in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def top_k(self, text, k):
        q = self._vec(Counter(tokens(text)))
        sims = sorted(((sum(x * d.get(w, 0.0) for w, x in q.items()), i) for i, d in enumerate(self.vecs)),
                      key=lambda t: (-t[0], t[1]))
        return [i for _, i in sims[:k]]
