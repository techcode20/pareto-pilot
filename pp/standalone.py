"""Standalone pipeline exported by ParetoPilot. Needs only Python 3.9+ and a LOCAL Ollama server.
  python pipeline.py "invoice text ..."
  python pipeline.py --file input.txt
  python pipeline.py --jsonl in.jsonl --field text      (one JSON result per line)
It refuses to talk to any non-local host."""
import json, pathlib, re, sys, urllib.parse, urllib.request

CFG = json.loads(pathlib.Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
THINK = re.compile(r"<think>.*?</think>", re.S)
LOCAL = {"localhost", "127.0.0.1", "::1"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # never go through a proxy

def _chat(model, messages, schema=None, logprobs=False):
    host = CFG["ollama_host"]
    if urllib.parse.urlparse(host).hostname not in LOCAL:
        raise RuntimeError("offline mode: only a local Ollama server is allowed")
    payload = {"model": model, "messages": messages, "stream": False, "keep_alive": "10m",
               "options": {"num_ctx": 4096, "num_predict": 256}}
    if schema: payload["format"] = schema
    if logprobs: payload["logprobs"] = True
    req = urllib.request.Request(host.rstrip("/") + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=CFG.get("timeout_s", 90)) as r:
        j = json.load(r)
    text = THINK.sub("", j["message"]["content"]).strip()
    lp = j.get("logprobs") or j["message"].get("logprobs") or []
    vals = [t["logprob"] for t in lp if isinstance(t, dict) and "logprob" in t]
    return text, (min(vals) if vals else None)

def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    for cand in (text, m.group(0) if m else None):
        if cand:
            try:
                d = json.loads(cand)
                if isinstance(d, dict): return d
            except ValueError:
                pass
    return None

def confident(pred, min_lp, lp):
    if not pred: return False
    if min_lp is not None and lp is not None and lp < min_lp: return False
    task = CFG["task"]
    for f in task["output_fields"]:
        v = pred.get(f)
        if v is None or not str(v).strip(): return False
        pat = task.get("validators", {}).get(f)
        if pat and not re.search(pat, str(v).strip()): return False
    return True

def _run(p, text):
    messages = [{"role": "system", "content": p["system_prompt"]}]
    for s in p["shots"]:
        messages += [{"role": "user", "content": s["input"]}, {"role": "assistant", "content": json.dumps(s["output"])}]
    messages.append({"role": "user", "content": text + p.get("user_suffix", "")})
    out, lp = _chat(p["model"], messages, p["schema"] if p["use_schema"] else None, p.get("logprobs", False))
    return parse_json(out), lp

def extract(text):
    """Returns (fields_dict_or_None, info). With a cascade, the small model answers first and the
    big one is used only when the small answer is not confident."""
    pipes, cas = CFG["pipelines"], CFG.get("cascade")
    pred, lp = _run(pipes[0], text)
    if cas is None or confident(pred, cas["min_logprob"], lp):
        return pred, {"escalated": False}
    pred2, _ = _run(pipes[1], text)
    return pred2, {"escalated": True}

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--jsonl"]:
        field = a[a.index("--field") + 1] if "--field" in a else "text"
        for line in open(a[1], encoding="utf-8"):
            if line.strip():
                pred, info = extract(json.loads(line)[field]); print(json.dumps({"result": pred, **info}))
    else:
        text = open(a[1], encoding="utf-8").read() if a[:1] == ["--file"] else " ".join(a) or sys.stdin.read()
        pred, info = extract(text); print(json.dumps(pred, indent=2)); print(info, file=sys.stderr)
