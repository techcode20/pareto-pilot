"""Automatic quality scoring for code-generation prompts.

Open-ended chat has no ground-truth accuracy, so the router records no
accuracy for it. Code is the exception: the output can be checked
mechanically — a fenced code block must exist, it must parse, and it should
contain real structure (definitions, a main entry point, enough lines to be
a program rather than a snippet fragment). The weighted score (0..1) is
recorded as the run's measured accuracy for the general task.
"""
import ast
import re
import shutil
import subprocess

CODE_SIGNALS = (
    "code", "program", "function", "script", "python", "java", "javascript",
    "typescript", "c++", "cpp", "html", "css", "sql", "algorithm",
    "implementation", "class to", "app to", "application to",
)

_FENCE_RE = re.compile(r"```(\w*)\n(.*?)```", re.S)


def is_code_request(prompt: str) -> bool:
    t = (prompt or "").lower()
    return any(re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", t)
               for s in CODE_SIGNALS)


def _extract_block(text: str):
    """(code, language) from the first fenced block, or (None, '')."""
    m = _FENCE_RE.search(text or "")
    if not m:
        return None, ""
    return m.group(2).strip(), m.group(1).lower()


def _syntax_ok(code: str, lang: str) -> bool:
    if lang in ("python", "py", ""):
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False
    if lang in ("js", "javascript", "ts", "typescript"):
        node = shutil.which("node")
        if node:
            try:
                r = subprocess.run([node, "--check", "-"], input=code,
                                   capture_output=True, text=True, timeout=5)
                return r.returncode == 0
            except Exception:
                pass
    # Generic fallback for other languages: balanced delimiters.
    pairs = {"{": "}", "(": ")", "[": "]"}
    stack = []
    for ch in code:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in "})]":
            if not stack or stack.pop() != ch:
                return False
    return not stack


def _infer_lang(prompt: str, fence_lang: str) -> str:
    if fence_lang:
        return fence_lang
    t = (prompt or "").lower()
    for lang in ("python", "javascript", "typescript", "java", "c++", "sql", "html"):
        if lang in t:
            return lang
    return "python"  # most common Ask code requests here; ast check is cheap


def code_quality_score(text: str, prompt: str = "") -> float:
    """0..1 measured quality of a code-generation reply."""
    if not text or not text.strip():
        return 0.0
    code, fence_lang = _extract_block(text)
    if not code:
        return 0.15  # prose only — no usable code
    lang = _infer_lang(prompt, fence_lang)

    score = 0.3  # a fenced code block exists
    if _syntax_ok(code, lang):
        score += 0.4
    lines = [l for l in code.splitlines() if l.strip()]
    structure = bool(re.search(r"\b(def|class|function|public|main|import|from|#include|SELECT)\b", code))
    if structure:
        score += 0.15
    score += 0.15 * min(1.0, len(lines) / 20.0)
    return round(min(1.0, score), 4)
