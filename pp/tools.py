"""Deterministic tools the chat path can invoke.

Real assistants are strong because of tools, not because the model knows
everything. Small local models are unreliable at arithmetic, executing code,
searching files, reading documents, and knowing current events — so those
jobs are done by deterministic code here and handed to the model as grounded
context (or, for pure arithmetic, answered directly):

  calculator   safe AST arithmetic + simple statistics (exact by construction)
  python       sandboxed subprocess runner (AST import/call allowlist,
               isolated interpreter, temp cwd, timeout, output cap)
  file_reader  PDF (pypdf) / Word (.docx via stdlib zip+XML) / text files,
               restricted to the workspace + configured docs root
  file_search  keyword search over your own files/documents
  web_search   live Google News RSS headlines (optional, env-gated,
               falls back to the saved offline snapshot)

Every tool returns a ToolResult; run_tools() orchestrates detection and
assembly into prompt context. Nothing here needs the LLM to be smart.
"""
import ast
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from pp.code_quality import is_code_request
from pp.news import fetch_headlines, is_news_query, snapshot_context
from pp.settings import settings

WORKSPACE_ROOT = pathlib.Path(__file__).resolve().parent.parent

_MAX_FILE_CHARS = 20_000
_MAX_SEARCH_FILE_BYTES = 300_000
_SEARCH_SUFFIXES = {".txt", ".md", ".py", ".json", ".csv", ".yaml", ".yml"}
_SKIP_DIRS = {".venv", "node_modules", ".git", "results", "__pycache__", ".pytest_cache", "tests"}


@dataclass
class ToolResult:
    name: str
    ok: bool
    text: str = ""
    error: str = ""


# ---------------------------------------------------------------------------
# Calculator (safe AST evaluation — never eval())
# ---------------------------------------------------------------------------
_MATH_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "ln": math.log, "exp": math.exp, "abs": abs,
    "round": round, "min": min, "max": max, "pow": pow,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("only numbers allowed")
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_node(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise ValueError("operator not allowed")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _MATH_FUNCS and not node.keywords:
        return _MATH_FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError("expression not allowed")


def _fmt_num(v) -> str:
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.6g}"


_STATS_WORDS = (
    ("average", "average"), ("mean", "average"), ("median", "median"),
    ("sum", "sum"), ("total", "sum"), ("maximum", "max"), ("max", "max"),
    ("minimum", "min"), ("min", "min"),
)


def try_calculator(prompt: str):
    """Return a direct answer string for a pure arithmetic/statistics prompt,
    or None when the prompt is not a calculator question."""
    t = (prompt or "").strip()
    if not t or "```" in t:
        # A fenced block is code for the sandbox runner, never arithmetic
        # (otherwise sum(range(...)) hijacks into a statistics answer).
        return None
    low = t.lower()

    # Statistics over an explicit number list: "average of 10, 20, 30"
    # (stat words as function calls, e.g. sum(...), are code — not stats.)
    stat_kind = next((label for word, label in _STATS_WORDS
                      if re.search(rf"\b{word}\b(?!\s*\()", low)), None)
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t.replace(",", ""))]
    if stat_kind and len(nums) >= 2 and len(t) < 500:
        value = {
            "average": statistics.fmean(nums),
            "median": statistics.median(nums),
            "sum": sum(nums),
            "max": max(nums), "min": min(nums),
        }[stat_kind]
        return f"{stat_kind.capitalize()} = {_fmt_num(value)} (from {len(nums)} numbers)"

    # Plain arithmetic expression, optionally behind a trigger phrase.
    expr = re.sub(r"^(calculate|compute|evaluate|solve|what is|what's)\s+", "",
                  t.rstrip("?").strip(), flags=re.I)
    expr = expr.replace(",", "") if re.fullmatch(r"[\d\s,+\-*/%().]+", expr or "") else expr
    if not expr or not any(op in expr for op in "+-*/%") \
            or not re.fullmatch(r"[0-9\s+\-*/%().,a-z]+", expr):
        return None
    # Reject anything that is not numbers/operators/known funcs/constants.
    words = set(re.findall(r"[a-z]+", expr.lower()))
    allowed_words = set(_MATH_FUNCS) | set(_CONSTS)
    if words - allowed_words:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)
    except Exception:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if abs(value) >= 1e15:
        return None
    return f"{expr} = {_fmt_num(value)}"


# ---------------------------------------------------------------------------
# Sandboxed Python runner
# ---------------------------------------------------------------------------
_ALLOWED_IMPORTS = {
    "math", "statistics", "collections", "itertools", "json", "re", "random",
    "datetime", "string", "csv", "decimal", "fractions", "pandas", "numpy",
}
_BANNED_CALLS = {
    "open", "eval", "exec", "compile", "__import__", "input", "globals",
    "locals", "vars", "help", "getattr", "setattr", "delattr", "breakpoint",
}


def _check_code_safety(tree) -> str:
    """Return '' if safe, else a human-readable refusal reason."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_IMPORTS:
                    return f"import of '{alias.name}' is not allowed in the sandbox"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in _ALLOWED_IMPORTS:
                return f"import from '{node.module}' is not allowed in the sandbox"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _BANNED_CALLS:
            return f"call to '{node.func.id}()' is not allowed in the sandbox"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return "dunder attribute access is not allowed in the sandbox"
        elif isinstance(node, ast.Name) and node.id in _BANNED_CALLS:
            return f"use of '{node.id}' is not allowed in the sandbox"
    return ""


def run_python(code: str, timeout: float = 10.0) -> ToolResult:
    """Execute a Python snippet in an isolated subprocess: temp cwd, stdin
    closed, minimal env, AST allowlist, timeout + output caps. This guards
    against accidental/blocked operations; it is a safety net for local
    model-generated code, not a hostile-code security boundary."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return ToolResult("python", False, error=f"syntax error: {e}")
    refusal = _check_code_safety(tree)
    if refusal:
        return ToolResult("python", False, error=refusal)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SystemRoot": os.environ.get("SystemRoot", ""),
        "TEMP": tempfile.gettempdir(),
        "TMP": tempfile.gettempdir(),
    }
    with tempfile.TemporaryDirectory() as tmp:
        env["TEMP"] = tmp
        env["TMP"] = tmp
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes)
                   else (e.stdout or ""))
            return ToolResult("python", False, text=out[:2000],
                              error=f"timed out after {timeout:.0f}s")
        except Exception as e:
            return ToolResult("python", False, error=f"runner error: {e}")
    stdout = (proc.stdout or "")[:8000]
    stderr = (proc.stderr or "")[:2000]
    text = stdout + (f"\n[stderr]\n{stderr}" if stderr.strip() else "")
    return ToolResult("python", proc.returncode == 0, text=text.strip(),
                      error="" if proc.returncode == 0 else f"exit code {proc.returncode}")


_FENCE_RE = re.compile(r"```(\w*)\n(.*?)```", re.S)


def extract_code_block(prompt: str):
    """(code, lang) from the first fenced block, or (None, '')."""
    m = _FENCE_RE.search(prompt or "")
    if not m:
        return None, ""
    return m.group(2).strip(), m.group(1).lower()


# ---------------------------------------------------------------------------
# File reader (PDF / Docx / text), restricted to allowed roots
# ---------------------------------------------------------------------------
def _allowed_roots(extra_docs_path: str = "") -> list[pathlib.Path]:
    roots = [WORKSPACE_ROOT]
    if extra_docs_path:
        roots.append(pathlib.Path(extra_docs_path))
    return [r.resolve() for r in roots if str(r)]


def _read_docx(path: pathlib.Path) -> str:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    paras = []
    for p in root.iter(f"{{{ns['w']}}}p"):
        text = "".join(t.text or "" for t in p.iter(f"{{{ns['w']}}}t"))
        if text.strip():
            paras.append(text)
    return "\n".join(paras)


def _read_pdf(path: pathlib.Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in list(reader.pages)[:20]:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def read_file_tool(ref: str, roots: list[pathlib.Path]) -> ToolResult:
    p = pathlib.Path(ref).expanduser()
    if p.is_absolute():
        candidates = [p]
    else:
        # Relative refs resolve against each allowed root (workspace first,
        # then configured docs roots); first existing candidate wins.
        candidates = [r / p for r in roots] or [WORKSPACE_ROOT / p]
    resolved = next((c.resolve() for c in candidates if c.exists()),
                    candidates[0].resolve() if candidates else p)
    try:
        resolved = resolved.resolve()
    except Exception as e:
        return ToolResult("file_reader", False, error=f"bad path: {e}")
    if not any(resolved.is_relative_to(r) for r in roots):
        return ToolResult("file_reader", False,
                          error=f"path '{ref}' is outside the allowed folders")
    if not resolved.is_file():
        return ToolResult("file_reader", False, error=f"file not found: {ref}")
    suffix = resolved.suffix.lower()
    try:
        if suffix == ".pdf":
            text = _read_pdf(resolved)
        elif suffix == ".docx":
            text = _read_docx(resolved)
        elif suffix in _SEARCH_SUFFIXES or suffix in {".txt", ".log"}:
            text = resolved.read_text(encoding="utf-8", errors="replace")
        else:
            return ToolResult("file_reader", False,
                              error=f"unsupported file type '{suffix}' (pdf/docx/txt/md/csv/json supported)")
    except Exception as e:
        return ToolResult("file_reader", False, error=f"could not read {resolved.name}: {e}")
    truncated = len(text) > _MAX_FILE_CHARS
    if truncated:
        text = text[:_MAX_FILE_CHARS]
    note = f"\n[... truncated at {_MAX_FILE_CHARS} chars]" if truncated else ""
    return ToolResult(
        "file_reader", True,
        text=f"File: {resolved.name} ({len(text)} chars shown)\n{text}{note}",
    )


_FILE_REF_RE = re.compile(r"""["']?([^\s"'<>]+\.(?:pdf|docx|txt|md|csv|json))\b""", re.I)


def find_file_refs(prompt: str) -> list[str]:
    refs = []
    for m in _FILE_REF_RE.finditer(prompt or ""):
        ref = m.group(1).strip(".,;:)")
        if ref and ref not in refs:
            refs.append(ref)
    return refs


# ---------------------------------------------------------------------------
# File search over your own documents
# ---------------------------------------------------------------------------
_SEARCH_STOP = {
    "please", "search", "find", "look", "tell", "me", "about", "what",
    "does", "do", "did", "where", "when", "which", "files", "file", "documents", "document",
    "notes", "project", "repo", "repository", "codebase", "the", "this",
    "that", "with", "from", "into", "your", "own", "in", "on", "of", "to",
    "and", "or", "my",
}
_FILE_SEARCH_TRIGGERS = (
    "my files", "my documents", "my notes", "my project", "this project",
    "this repo", "this repository", "this codebase", "search my",
    "find in my", "look in my", "look through my",
)


def is_file_search_request(prompt: str) -> bool:
    t = (prompt or "").lower()
    if any(s in t for s in _FILE_SEARCH_TRIGGERS):
        return True
    return "search" in t and ("file" in t or "document" in t)


def _iter_search_files(roots):
    for root in roots:
        if root.is_file():
            yield root
            continue
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            if path.is_file() and path.suffix.lower() in _SEARCH_SUFFIXES \
                    and "lock" not in path.name.lower() \
                    and not path.name.lower().startswith("test_") \
                    and path.name.lower() != "conftest.py":
                yield path


def search_files(query: str, roots: list[pathlib.Path], limit: int = 5) -> list[ToolResult]:
    terms = [t for t in re.findall(r"[a-z0-9]+", (query or "").lower())
             if len(t) > 2 and t not in _SEARCH_STOP]
    if not terms:
        return []
    scored = []
    for path in _iter_search_files(roots):
        try:
            if path.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                continue
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        best_para, best_score = "", 0.0
        for para in paras:
            low = para.lower()
            hits = sum(low.count(t) for t in terms)
            distinct = sum(1 for t in terms if t in low)
            # Distinct-term coverage dominates raw hit count, length-normalised
            # so giant paragraphs (lockfiles, logs) can't win on volume alone.
            score = distinct * 2.0 + hits / max(1.0, len(para.split()) ** 0.5) * 5.0
            if score > best_score:
                best_para, best_score = para, score
        if best_score > 0:
            try:
                rel = path.resolve().relative_to(WORKSPACE_ROOT)
            except Exception:
                rel = path
            # Filename relevance: tasks/invoice.yaml should outrank a passing
            # mention in an unrelated file.
            path_terms = sum(1 for t in terms if t in str(rel).lower())
            scored.append((best_score + 3.0 * path_terms, str(rel),
                           best_para[:400].replace("\n", " ")))
    scored.sort(key=lambda x: -x[0])
    return [
        ToolResult("file_search", True,
                   text=f"[{rel}] {snippet}")
        for _score, rel, snippet in scored[:limit]
    ]


# ---------------------------------------------------------------------------
# Web search (live headlines, optional)
# ---------------------------------------------------------------------------
_WEB_TRIGGERS = ("search the web", "search online", "look up online", "on the internet", "web search")


def is_web_search_request(prompt: str) -> bool:
    t = (prompt or "").lower()
    return is_news_query(prompt) or any(s in t for s in _WEB_TRIGGERS)


def _web_query_topic(prompt: str) -> str:
    t = re.sub(r"[?.!]+$", "", (prompt or "").strip())
    t = re.sub(r"^(what is|what are|what's|tell me|give me|search( the web| online)?|latest|today's|todays)\s+", "", t.lower())
    t = re.sub(r"\b(news|headlines?|updates?|today|todays|latest)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" .:-")
    return t or "latest news"


def web_search_tool(prompt: str) -> ToolResult:
    query = _web_query_topic(prompt)
    try:
        snap = fetch_headlines(query, limit=10)
    except Exception as e:
        return ToolResult("web_search", False, error=f"web search failed: {e}")
    if not snap.get("items"):
        return ToolResult("web_search", False, error="web search returned no headlines")
    return ToolResult("web_search", True, text=snapshot_context(snap, limit=10))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
@dataclass
class ToolOutcome:
    direct_answer: str | None = None
    context: str = ""
    tools_used: list = field(default_factory=list)
    web_done: bool = False


def run_tools(prompt: str, docs_path: str = "", web_enabled: bool = True) -> ToolOutcome:
    """Detect and run applicable tools for a chat prompt.

    Order: calculator (direct answer short-circuit) -> file reader ->
    python runner (code block present) -> file search -> web search.
    Returns context text to inject into the LLM prompt; a direct answer
    means the caller should skip the LLM entirely (exact by construction).
    """
    calc = try_calculator(prompt)
    if calc:
        return ToolOutcome(direct_answer=calc, tools_used=["calculator"])

    roots = _allowed_roots(docs_path)
    parts: list[str] = []
    used: list[str] = []

    # File reader: explicit file references in the prompt.
    file_ok = False
    for ref in find_file_refs(prompt):
        res = read_file_tool(ref, roots)
        if res.ok:
            parts.append(res.text)
            used.append("file_reader")
            file_ok = True

    # Python runner: a fenced code block the user wants executed.
    code, _lang = extract_code_block(prompt)
    if code and (is_code_request(prompt) or "run" in prompt.lower()):
        res = run_python(code)
        if res.ok:
            parts.append(f"Python execution output:\n{res.text or '(no output)'}")
        else:
            parts.append(f"Python execution failed ({res.error}):\n{res.text}")
        used.append("python")

    # File search over the workspace/documents (skipped if a file was read).
    if not file_ok and is_file_search_request(prompt):
        hits = search_files(prompt, roots)
        if hits:
            parts.append("Matching passages from your files:\n" +
                         "\n".join(h.text for h in hits))
            used.append("file_search")

    # Web search for current facts (skipped when a file grounds the answer).
    web_done = False
    if web_enabled and not file_ok and is_web_search_request(prompt):
        res = web_search_tool(prompt)
        if res.ok:
            parts.append(
                "Live web headlines (use only these for current-events claims, "
                "and name their date):\n" + res.text)
            used.append("web_search")
            web_done = True

    return ToolOutcome(context="\n\n".join(parts), tools_used=used, web_done=web_done)
