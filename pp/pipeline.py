import json, random, re
from datetime import datetime
from .similar import TfidfIndex

_DATE_FORMATS = ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%d/%m/%Y",
                 "%d-%m-%Y", "%d.%m.%Y", "%b %d, %Y", "%B %d, %Y")

def normalize_invoice_fields(pred):
    """Normalise serving-path invoice output to spec format: ISO date
    (YYYY-MM-DD) and plain decimal total (no currency/commas). Day-first
    for slash dates (dataset convention). Unparseable values pass through."""
    if not isinstance(pred, dict):
        return pred
    out = dict(pred)
    raw_date = out.get("date")
    if raw_date:
        s = str(raw_date).strip()
        for fmt in _DATE_FORMATS:
            try:
                out["date"] = datetime.strptime(s, fmt).strftime("%Y-%m-%d")
                break
            except ValueError:
                continue
    raw_total = out.get("total")
    if raw_total is not None and str(raw_total).strip():
        m = re.search(r"\d[\d,]*(?:\.\d+)?", str(raw_total).replace(",", ""))
        if m:
            try:
                out["total"] = f"{float(m.group(0)):.2f}"
            except ValueError:
                pass
    return out

def json_schema(fields):
    return {"type": "object",
            "properties": {f: {"type": "string"} for f in fields},
            "required": list(fields)}

def parse_json(text):
    try:
        d = json.loads(text)
        return d if isinstance(d, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                return d if isinstance(d, dict) else None
            except Exception:
                return None
    return None

TEMPLATES = {
    "base": ("You extract structured data.\nTask: {description}\n"
             "Return ONLY a JSON object with exactly these keys: {fields}. "
             "All values must be strings. No explanation."),
    "strict": ("You are a precise information-extraction engine.\nTask: {description}\n"
               "Rules: copy values exactly as written in the input; normalize only what the task asks "
               "(dates, amounts); never invent values. Output ONLY a JSON object with exactly these keys: "
               "{fields}. All values are strings."),
    "terse": "Extract: {fields}.\n{description}\nJSON only.",
}
SYSTEM_TEMPLATE = TEMPLATES["base"]


class SinglePipeline:
    """One model, one call. Search dimensions: model, template, n_shots, use_schema."""

    def __init__(self, runner, model, spec, shot_pool=None, n_shots=0, template="base",
                 system_template=None, use_schema=True, think=None, seed=0, user_suffix="",
                 shot_select="random", logprobs=False):
        self.runner, self.model, self.spec = runner, model, spec
        self.template = template
        self.system_template = system_template or TEMPLATES[template]
        self.use_schema, self.think, self.logprobs = use_schema, think, logprobs
        self.user_suffix = user_suffix
        pool = list(shot_pool or [])
        self.seed = seed
        random.Random(seed).shuffle(pool)
        self.shots = pool[:n_shots]
        self.shot_select, self.n_shots = shot_select, n_shots
        if shot_select == "similar" and n_shots:        # pick the most similar training examples per input
            self.pool = list(shot_pool or [])
            self.index = TfidfIndex([ex[spec.input_field] for ex in self.pool])

    def _shots_for(self, text):
        if self.shot_select == "similar" and self.n_shots and self.pool:
            return [self.pool[i] for i in reversed(self.index.top_k(text, self.n_shots))]   # most similar last
        return self.shots

    def messages(self, text):
        s = self.spec
        msgs = [{"role": "system", "content": self.system_template.format(
            description=s.description, fields=", ".join(s.output_fields))}]
        for ex in self._shots_for(text):
            msgs.append({"role": "user", "content": ex[s.input_field]})
            msgs.append({"role": "assistant", "content": json.dumps(ex["label"])})
        msgs.append({"role": "user", "content": text + self.user_suffix})
        return msgs

    def run(self, text):
        schema = json_schema(self.spec.output_fields) if self.use_schema else None
        r = self.runner.chat(self.model, self.messages(text), schema=schema, think=self.think,
                              logprobs=self.logprobs)
        return parse_json(r["text"]), r

    def describe(self):
        return {"structure": "single", "model": self.model, "template": self.template,
                "n_shots": self.n_shots if self.shot_select == "similar" else len(self.shots),
                "shot_select": self.shot_select, "use_schema": self.use_schema, "think": self.think,
                "no_think": bool(self.user_suffix)}
