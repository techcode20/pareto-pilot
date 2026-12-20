"""Task Classifier: meta agent that analyses incoming prompts in real time.

Classifies a prompt into:
  - task_category: one of the known task names (invoice_extraction, ticket_urgency, short_qa, general)
  - complexity_score: continuous 0.0-1.0 (0 = trivial, 1 = highly complex)
  - confidence: 0.0-1.0

Uses heuristics first (no model call), falls back to a small LLM for ambiguous cases.
"""
import json
import re
from dataclasses import dataclass
from typing import Optional

from pp.runner import OllamaRunner


@dataclass
class TaskClassification:
    task_category: str
    complexity_score: float  # 0.0 = trivial, 1.0 = highly complex
    confidence: float
    reason: str


class TaskClassifier:
    """Meta agent for real-time prompt classification with continuous complexity scoring."""

    TASK_KEYWORDS = {
        "invoice_extraction": [
            "invoice", "vendor", "total", "amount", "date", "invoice number",
            "bill", "receipt", "tax", "subtotal", "grand total", "due",
        ],
        "ticket_urgency": [
            "urgent", "critical", "outage", "down", "broken", "error", "failure",
            "support", "ticket", "help", "issue", "problem", "bug", "incident",
        ],
        "short_qa": [
            "what is", "who is", "where is", "when", "why", "how", "define",
            "explain", "question", "answer", "fact", "trivia",
        ],
    }

    # Signals that increase complexity
    COMPLEXITY_INCREASE = [
        "analyze", "comparison", "detailed", "comprehensive", "step by step",
        "multiple", "all of the following", "thorough", "in-depth", "evaluate",
        "assess", "consider", "discuss", "compare and contrast", "synthesize",
    ]

    # Signals that decrease complexity
    COMPLEXITY_DECREASE = [
        "yes or no", "true or false", "just the", "only", "simply",
        "quick", "brief", "short", "tl;dr", "summary",
    ]

    def __init__(self, runner: Optional[OllamaRunner] = None,
                 model: str = "gemma3-270m-t02",
                 fallback_model: str = "gemma3-1b-t02"):
        self.runner = runner
        self.model = model
        self.fallback_model = fallback_model

    def classify(self, prompt: str, known_tasks: Optional[list[str]] = None) -> TaskClassification:
        """Classify a prompt. Returns TaskClassification with continuous complexity_score."""
        # Fast heuristic first (no model call)
        heuristic = self._heuristic_classify(prompt, known_tasks)
        if heuristic.confidence >= 0.7:
            return heuristic

        # Try LLM-based classification if runner available
        if self.runner is not None:
            try:
                llm_result = self._llm_classify(prompt, known_tasks)
                if llm_result.confidence > heuristic.confidence:
                    # In auto mode the context-bound short_qa spec is not a
                    # destination: a bare question is general chat (the chat
                    # model still sees any passage the user pasted).
                    if llm_result.task_category == "short_qa" \
                            and known_tasks and "general" in known_tasks \
                            and len(known_tasks) > 1:
                        llm_result.task_category = "general"
                    if known_tasks and llm_result.task_category not in known_tasks \
                            and llm_result.task_category != "general":
                        return heuristic
                    return llm_result
            except Exception:
                pass

        return heuristic

    # Phrases that ask the model to *do* something with text (explain, write,
    # summarise...) rather than hand it a document to structure. Any hit sends
    # the prompt to general chat, even if it mentions invoice/ticket words.
    INSTRUCTION_SIGNALS = (
        "explain", "summarize", "summarise", "summarizing", "summarising",
        "in short", "briefly", "shorten", "condense", "tl;dr", "tldr",
        "key points", "main points", "gist", "make it shorter", "make it short",
        "short version", "one line summary", "one-line summary", "precis",
        "few lines", "in a nutshell",
        "translate", "rewrite", "draft",
        "compose", "write a", "write an", "write me", "create a", "generate",
        "list some", "list the", "compare", "describe", "tell me", "give me",
        "help me", "can you", "could you", "how do i", "how to", "code for",
        "python code", "essay", "poem", "story about", "email to", "draft an",
        "calculate", "solve", "brainstorm", "suggest", "recommend",
        "pros and cons", "steps to", "what are the best",
    )

    # Phrases that explicitly request structured extraction from a document.
    EXTRACTION_INTENT = (
        "extract", "parse the invoice", "invoice fields", "pull out",
        "vendor name and", "invoice number and",
    )

    @staticmethod
    def _contains_signal(text: str, signals) -> bool:
        """Word-boundary signal match: 'gist' must not fire inside
        'Logistics', 'draft' inside 'aircraft'. Verb stems (summar-,
        extract-) may carry suffixes (summarize, extracting)."""
        for s in signals:
            # Leading boundary excludes letters AND underscore/digits, so
            # "extract" inside the identifier "invoice_extraction" (preceded
            # by "_") does not count as an extraction request.
            if s in ("summar", "extract", "summarize", "summarise"):
                pat = r"(?<![\w])" + re.escape(s) + r"\w*"
            else:
                pat = r"(?<![\w])" + re.escape(s) + r"(?![a-z])"
            if re.search(pat, text):
                return True
        return False

    @staticmethod
    def _has_invoice_number_label(text: str) -> bool:
        return bool(
            re.search(r"invoice\s*(no\.?|number|#)\s*[:#]?\s*\S+", text)
            or re.search(r"\binv[-\s#]?\d", text)
            or re.search(r"\bref\s*[:#]?\s*\S+", text)
        )

    @staticmethod
    def _invoice_document_score(text: str) -> int:
        """Count structural invoice signals in lowercased text.

        A pasted invoice has several of: the word "invoice", an invoice/ref
        number label, a total-due style label, a recognisable date, and a
        money amount. Ordinary chat mentioning "total" or "date" has ~1.
        """
        score = 0
        if re.search(r"\binvoice\b", text):
            score += 1
        if TaskClassifier._has_invoice_number_label(text):
            score += 1
        if re.search(r"grand total|total due|amount payable|amount due|"
                     r"total amount|balance due|subtotal|\btotal\s*[:$]", text):
            score += 1
        if re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|"
                     r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4}|"
                     r"\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}", text):
            score += 1
        if re.search(r"(inr|rs\.?|usd|eur|gbp|\$|€|£)\s*[\d,]+(?:\.\d{2})?", text) \
                or re.search(r"\d[\d,]*\.\d{2}", text):
            score += 1
        return score

    def _heuristic_classify(self, prompt: str, known_tasks: Optional[list[str]] = None) -> TaskClassification:
        text = prompt.lower()
        known = list(known_tasks) if known_tasks else list(self.TASK_KEYWORDS.keys())
        complexity = self._compute_complexity(prompt, text)

        def result(task: str, confidence: float, detail: str) -> TaskClassification:
            return TaskClassification(
                task_category=task,
                complexity_score=complexity,
                confidence=confidence,
                reason=f"heuristic: {detail}, len={len(prompt)}, complexity={complexity:.2f}",
            )

        invoice_score = self._invoice_document_score(text)
        ticket_matches = (
            sum(1 for kw in self.TASK_KEYWORDS["ticket_urgency"] if kw in text)
            if "ticket_urgency" in known else 0
        )
        ticket_strong = ticket_matches >= 3 and any(
            s in text for s in ("affecting", "affected", "all customers", "users", "server", "outage", "down")
        )
        extraction_intent = self._contains_signal(text, self.EXTRACTION_INTENT)
        instruction = self._contains_signal(text, self.INSTRUCTION_SIGNALS)

        # 1) Explicit extraction request over an invoice-like text.
        if extraction_intent and "invoice_extraction" in known \
                and (re.search(r"\binvoice\b", text) or invoice_score >= 2):
            return result("invoice_extraction", 0.9, f"extraction_intent invoice_score={invoice_score}")
        # 2) Any do-something instruction -> general chat (ChatGPT behaviour),
        #    even when the prompt merely *mentions* invoices/tickets/errors.
        if instruction:
            return result("general", 0.9, f"instruction invoice_score={invoice_score}")
        # 2b) A direct question -> chat answer, even if it mentions an invoice
        #     number/total. Raw documents pasted without a question still hit
        #     the document checks below.
        if text.rstrip().endswith("?"):
            return result("general", 0.75, f"question invoice_score={invoice_score}")
        # 3) A raw invoice document (structural signals, no instruction).
        #    Require an actual invoice marker (the word "invoice" or an
        #    invoice/ref number label): a finance/news paragraph that merely
        #    contains totals and dates is text to discuss, not a document to
        #    extract fields from.
        if invoice_score >= 3 and "invoice_extraction" in known \
                and ("invoice" in text or self._has_invoice_number_label(text)):
            return result("invoice_extraction", 0.9, f"invoice_document score={invoice_score}")
        # 4) A raw support-ticket report.
        if ticket_strong:
            return result("ticket_urgency", 0.85, f"ticket_document matches={ticket_matches}")
        # 5) Keyword fallback. Require at least 2 keyword hits: a single
        #    incidental word ("what is", "date", "error") must not hijack a
        #    general question into an extraction task. short_qa is only
        #    matched when it is the sole known task — in auto mode a bare
        #    factual question is general chat, not the context-bound QA spec.
        task = "general"
        best_score = 0.0
        for t, keywords in self.TASK_KEYWORDS.items():
            if t not in known:
                continue
            if t == "short_qa" and set(known) != {"short_qa"}:
                continue
            matches = sum(1 for kw in keywords if kw in text)
            score = matches / len(keywords)
            if matches >= 2 and score > best_score:
                best_score = score
                task = t

        # Keyword-only invoice hits without the word "invoice" are not an
        # invoice document in auto mode (known includes "general"): a finance
        # paragraph mentioning totals/tax/dates stays general chat.
        if task == "invoice_extraction" and "general" in known and len(known) > 1 \
                and not re.search(r"\binvoice\b", text):
            return result("general", 0.75, f"invoice_keyword_without_invoice_word score={best_score:.2f}")

        # A question *about* a topic is a chat question, not a document job,
        # unless it looked like a raw document above. Nothing matched at all:
        # confidently "general" (0.75 skips the slow LLM classification
        # round-trip in classify()).
        if task != "general" and "?" in text:
            return result("general", 0.75, f"question_over_keyword task={task} score={best_score:.2f}")
        if task == "general":
            confidence = 0.75
        else:
            confidence = min(0.75, 0.35 + best_score * 0.3 + min(len(prompt) / 500, 0.1))
        return result(task, confidence, f"keyword_score={best_score:.2f} invoice_score={invoice_score}")

    def _compute_complexity(self, prompt: str, text: str) -> float:
        """Compute a continuous complexity score from 0.0 to 1.0."""
        score = 0.3  # base complexity

        # Length component (longer = more complex, saturating)
        length_factor = min(len(prompt) / 1000, 1.0)
        score += length_factor * 0.3

        # Complexity-increasing keywords
        inc_matches = sum(1 for sig in self.COMPLEXITY_INCREASE if sig in text)
        score += min(inc_matches / 5, 0.25)

        # Complexity-decreasing keywords
        dec_matches = sum(1 for sig in self.COMPLEXITY_DECREASE if sig in text)
        score -= min(dec_matches / 5, 0.2)

        # Multiple sentences / questions suggest complexity
        sentence_count = max(1, text.count(".") + text.count("!") + text.count("?"))
        score += min(sentence_count / 10, 0.15)

        # Output field count hints (more fields = more complex)
        if "fields" in text or "json" in text:
            score += 0.1

        return max(0.0, min(1.0, score))

    def _llm_classify(self, prompt: str, known_tasks: Optional[list[str]] = None) -> TaskClassification:
        tasks_str = ", ".join(known_tasks or list(self.TASK_KEYWORDS.keys()))
        system = (
            "You are a task classifier. Read the user prompt and output ONLY a JSON object "
            'with keys: task_category (one of: ' + tasks_str + "), complexity_score (0.0-1.0), "
            "confidence (0.0-1.0). No explanation. "
            "Choose 'general' for ordinary questions or conversation that is not "
            "invoice extraction, ticket urgency classification, or a short factual "
            "question that comes WITH a context passage to answer from."
        )
        user = f"Prompt: {prompt}"

        for model in (self.model, self.fallback_model):
            try:
                r = self.runner.chat(
                    model,
                    [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
                    options={"num_predict": 100},
                    use_cache=False,
                )
                data = json.loads(r["text"])
                return TaskClassification(
                    task_category=str(data.get("task_category", "general")),
                    complexity_score=float(data.get("complexity_score", 0.5)),
                    confidence=float(data.get("confidence", 0.5)),
                    reason=f"llm: model={model}",
                )
            except Exception:
                continue

        return self._heuristic_classify(prompt, known_tasks)
