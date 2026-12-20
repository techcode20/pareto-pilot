import hashlib, json, pathlib, re, sqlite3, time, threading
import requests

THINK_RE = re.compile(r"<think>.*?</think>", re.S)

# Sampling-temperature parity: -t02 variants bake a low temperature into
# their Modelfile and answer directly, but bare models (e.g. gemma3:1b
# bakes 1.0, hf.co/*:Q8_0 similar) ramble to the token cap — slow and wordy.
# Send temperature 0.2 explicitly ONLY for non-t02 models so they behave
# like the -t02 variants; -t02 models are left completely untouched (their
# baked Modelfile value and cache keys are exactly as before) and callers
# that pass their own temperature (e.g. the prompt rewriter's 0.9
# exploration) still win.
DEFAULT_TEMPERATURE = 0.2
_T02_RE = re.compile(r"-t0\d", re.I)


def _default_options(model: str) -> dict:
    opts = {}
    if not _T02_RE.search(model or ""):
        opts["temperature"] = DEFAULT_TEMPERATURE
    return opts

class OllamaRunner:
    """Calls a local Ollama server. Responses are cached in SQLite.
    Cached entries keep the ORIGINAL latency, so cache hits never distort timing.
    Non-t02 models default to temperature 0.2 (see DEFAULT_TEMPERATURE);
    -t02 models keep their baked Modelfile temperature untouched."""

    def __init__(self, host="http://localhost:11434", cache_path=None, timeout=90, num_ctx=4096, max_new_tokens=256):
        if cache_path is None:
            cache_path = str(pathlib.Path(__file__).resolve().parent.parent / "results" / "cache.sqlite")
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.max_new_tokens = max_new_tokens   # hard cap: stops runaway generations
        self.num_ctx = num_ctx          # small context window = far less KV-cache memory
        self.endpoints = set()          # audit log: every URL actually contacted
        pathlib.Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: pipelines are created on request threads but
        # executed on worker/streaming threads; all cache access below is
        # serialized by self._lock.
        self.db = sqlite3.connect(cache_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT)")
        self.db.commit()
        self._lock = threading.RLock()  # guard SQLite cache for concurrent access

    @staticmethod
    def _key(payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def chat(self, model, messages, schema=None, options=None, think=None, use_cache=True, logprobs=False):
        payload = {"model": model, "messages": messages, "stream": False, "keep_alive": "10m"}
        if schema: payload["format"] = schema
        opts = _default_options(model)
        if self.num_ctx: opts["num_ctx"] = self.num_ctx
        opts.update(options or {})
        if think is not None: payload["think"] = think
        if logprobs: payload["logprobs"] = True        # confidence signal for cascades (needs a recent Ollama)
        # max_new_tokens must be in options BEFORE computing the cache key so different caps
        # never share a stale cache entry.
        payload["options"] = {"num_predict": self.max_new_tokens, **opts}
        key = self._key(payload)
        if use_cache:
            with self._lock:
                row = self.db.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
            if row:
                d = json.loads(row[0]); d["cached"] = True
                return d
        url = f"{self.host}/api/chat"
        self.endpoints.add(url)
        t0 = time.perf_counter()
        try:
            r = requests.post(url, json=payload, timeout=self.timeout)
            r.raise_for_status()
        except requests.exceptions.Timeout:
            # count as a failed, slow answer instead of crashing the whole search (not cached)
            return {"text": "", "latency_s": float(self.timeout), "load_s": 0.0, "prompt_tokens": 0,
                    "output_tokens": 0, "tokens_per_s": 0.0, "cached": False, "timed_out": True}
        wall = time.perf_counter() - t0
        j = r.json()
        load_s = j.get("load_duration", 0) / 1e9
        out_tok = j.get("eval_count", 0)
        eval_s = j.get("eval_duration", 0) / 1e9
        res = {
            "text": THINK_RE.sub("", j["message"]["content"]).strip(),
            "latency_s": max(wall - load_s, 0.0),   # excludes model-load time
            "load_s": load_s,
            "prompt_tokens": j.get("prompt_eval_count", 0),
            "output_tokens": out_tok,
            "tokens_per_s": out_tok / eval_s if eval_s > 0.05 else 0.0,
            "cached": False,
        }
        if logprobs:
            lp = j.get("logprobs") or j.get("message", {}).get("logprobs") or []
            vals = [t["logprob"] for t in lp if isinstance(t, dict) and "logprob" in t]
            res["min_logprob"] = min(vals) if vals else None
            res["mean_logprob"] = sum(vals) / len(vals) if vals else None
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (key, json.dumps(res)))
            self.db.commit()
        return res

    def chat_stream(self, model, messages, options=None, think=None, on_meta=None):
        """Yield visible text deltas as Ollama generates them.

        <think> blocks are stripped incrementally (tags may split across
        chunks). on_meta(meta) is called once at the end with latency/token
        stats in the same shape chat() returns. No caching (streamed calls
        are the live chat path; chat() remains the cached path)."""
        payload = {"model": model, "messages": messages, "stream": True, "keep_alive": "10m"}
        opts = _default_options(model)
        if self.num_ctx: opts["num_ctx"] = self.num_ctx
        opts.update(options or {})
        if think is not None:
            payload["think"] = think
        payload["options"] = {"num_predict": self.max_new_tokens, **opts}
        url = f"{self.host}/api/chat"
        self.endpoints.add(url)
        t0 = time.perf_counter()
        load_s = 0.0
        out_tok = 0
        prompt_tok = 0
        in_think = False

        def _visible(delta: str) -> str:
            nonlocal in_think
            out = ""
            while delta:
                if in_think:
                    end = delta.find("</think>")
                    if end == -1:
                        return out
                    delta = delta[end + len("</think>"):]
                    in_think = False
                elif "<think>" in delta:
                    idx = delta.find("<think>")
                    out += delta[:idx]
                    delta = delta[idx + len("<think>"):]
                    in_think = True
                else:
                    out += delta
                    delta = ""
            return out

        with requests.post(url, json=payload, timeout=self.timeout, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                if j.get("load_duration"):
                    load_s = j["load_duration"] / 1e9
                if j.get("done"):
                    out_tok = j.get("eval_count", 0) or 0
                    prompt_tok = j.get("prompt_eval_count", 0) or 0
                delta = _visible(j.get("message", {}).get("content", "") or "")
                if delta:
                    yield delta
        wall = time.perf_counter() - t0
        eval_s = 0.0
        meta = {
            "text": "",  # caller accumulates deltas
            "latency_s": max(wall - load_s, 0.0),
            "load_s": load_s,
            "prompt_tokens": prompt_tok,
            "output_tokens": out_tok,
            "tokens_per_s": (out_tok / eval_s) if eval_s > 0.05 else 0.0,
            "cached": False,
        }
        if on_meta is not None:
            on_meta(meta)

    def warmup(self, model):
        """Load the model into memory so the first timed call is not a cold start."""
        self.chat(model, [{"role": "user", "content": "hi"}], options={"num_predict": 1}, use_cache=False)

    def list_models(self):
        """{name: size_bytes} of locally installed models."""
        url = f"{self.host}/api/tags"
        self.endpoints.add(url)
        r = requests.get(url, timeout=30); r.raise_for_status()
        return {m["name"]: m.get("size", 0) for m in r.json().get("models", [])}

    def model_memory(self, model):
        """Memory Ollama reports for a loaded model: {'size_mb', 'vram_mb'} or None."""
        url = f"{self.host}/api/ps"
        self.endpoints.add(url)
        r = requests.get(url, timeout=30); r.raise_for_status()
        for m in r.json().get("models", []):
            name = m.get("name", "")
            if name == model or name == f"{model}:latest" or name.split(":")[0] == model:
                return {"size_mb": m.get("size", 0) / 1e6, "vram_mb": m.get("size_vram", 0) / 1e6}
        return None
