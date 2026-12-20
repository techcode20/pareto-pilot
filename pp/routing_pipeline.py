"""Routing Pipeline: end-to-end dynamic cost-aware model execution.

Flow:
  1. User prompt arrives
  2. Task classifier categorises it (task + continuous complexity score)
  3. Router picks cheapest model meeting constraints (bandit + circuit breaker)
  4. Optional speculative execution: small model + big model in parallel
  5. Single (or speculative) model call executes
  6. Outcome recorded back to registry for continuous improvement
  7. Audit log + metrics exported
"""
import json, pathlib, re, time, threading
import requests
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable, Any

from pp.cascade import confident
from pp.evaluator import norm
from pp.model_registry import ModelRegistry, ModelProfile
from pp.code_quality import code_quality_score, is_code_request
from pp.news import DEFAULT_CACHE_PATH, is_news_query, load_snapshot, snapshot_age_hours, snapshot_context
from pp.router import CostAwareRouter, RouteDecision
from pp.task_classifier import TaskClassifier, TaskClassification
from pp.runner import OllamaRunner
from pp.pipeline import SinglePipeline, json_schema, parse_json, normalize_invoice_fields
from pp.settings import settings as _settings
from pp.space import Genome, build_pipeline
from pp.tools import run_tools

from pp.summarize import (
    extract_source_text, extractive_summary, faithfulness_score, is_faithful,
    split_sentences, target_sentence_count,
)
from pp.summarize import is_summarize_request as _is_summarize_request

_NARRATION_MARKERS = (
    "the user is", "the user wants", "the user asked", "the user wrote",
    "let me think", "let me see", "let's see", "let me check", "let me plan",
    "let me start by", "let me explain", "i need to recall", "i need to check",
    "i need to write", "okay, i need", "okay, let's", "i should outline",
    "first, i should", "first, i'll", "first, let me",
)

# Polite-filler openers ('Sure! Here's a quick explanation:') that models at
# their default temperature emit before the actual answer. Only short LEAD
# paragraphs (<=12 words) are dropped — a substantive first paragraph that
# merely starts with one of these words is kept intact.
_FILLER_OPENERS = (
    "sure", "certainly", "of course", "great question", "happy to help",
    "here's", "here is", "absolutely", "definitely",
)


def _strip_narration_preamble(text: str) -> str:
    """Drop leading self-narration paragraphs ('Okay, the user is asking
    about X. Let me think...') and short polite-filler lead-ins ('Sure!
    Here's...') that small models emit before the answer, plus any stray
    think tags templates leave behind."""
    text = re.sub(r"</?think>", "", text or "")
    paras = text.split("\n\n")
    while len(paras) > 1:
        first = paras[0].strip().lower()
        if any(m in first[:90] for m in _NARRATION_MARKERS):
            paras.pop(0)
        elif (len(paras[0].split()) <= 12
              and any(first.startswith(o) for o in _FILLER_OPENERS)):
            paras.pop(0)
        else:
            break
    return "\n\n".join(paras).strip()


@dataclass
class RoutingMetrics:
    """Prometheus-compatible counters (in-memory, exportable).

    Uses deque with maxlen for latencies to prevent unbounded memory growth.
    """
    decisions_total: int = 0
    decisions_by_model: dict = field(default_factory=dict)
    decisions_by_task: dict = field(default_factory=dict)
    explorations_total: int = 0
    fallbacks_total: int = 0
    retries_total: int = 0
    circuit_breaker_opens_total: int = 0
    speculative_executions_total: int = 0
    speculative_early_returns_total: int = 0
    cost_saved_vs_baseline_total: float = 0.0
    errors_total: int = 0
    latencies: deque = field(default_factory=lambda: deque(maxlen=10000))

    def record_decision(self, model: str, task: str, exploration: bool, fallback: bool,
                        latency: float, cost_saved: float = 0.0):
        self.decisions_total += 1
        self.decisions_by_model[model] = self.decisions_by_model.get(model, 0) + 1
        self.decisions_by_task[task] = self.decisions_by_task.get(task, 0) + 1
        if exploration:
            self.explorations_total += 1
        if fallback:
            self.fallbacks_total += 1
        self.latencies.append(latency)
        self.cost_saved_vs_baseline_total += cost_saved

    def record_retry(self):
        self.retries_total += 1

    def record_circuit_breaker_open(self):
        self.circuit_breaker_opens_total += 1

    def record_speculative(self, early_return: bool):
        self.speculative_executions_total += 1
        if early_return:
            self.speculative_early_returns_total += 1

    def record_error(self):
        self.errors_total += 1

    def to_dict(self) -> dict:
        latencies = sorted(self.latencies)
        n = len(latencies)
        p50 = latencies[n // 2] if n else 0.0
        p95 = latencies[int(n * 0.95)] if n else 0.0
        p99 = latencies[int(n * 0.99)] if n else 0.0
        return {
            "decisions_total": self.decisions_total,
            "decisions_by_model": self.decisions_by_model,
            "decisions_by_task": self.decisions_by_task,
            "explorations_total": self.explorations_total,
            "fallbacks_total": self.fallbacks_total,
            "retries_total": self.retries_total,
            "circuit_breaker_opens_total": self.circuit_breaker_opens_total,
            "speculative_executions_total": self.speculative_executions_total,
            "speculative_early_returns_total": self.speculative_early_returns_total,
            "cost_saved_vs_baseline_total": self.cost_saved_vs_baseline_total,
            "errors_total": self.errors_total,
            "latency_p50_s": p50,
            "latency_p95_s": p95,
            "latency_p99_s": p99,
        }


@dataclass
class AuditEntry:
    """Single routing decision audit record."""
    timestamp: float
    prompt_hash: str
    task: str
    complexity_score: float
    selected_model: str
    candidates_considered: int
    selection_reason: str
    exploration: bool
    fallback: bool
    estimated_accuracy: float
    estimated_latency: float
    estimated_cost: float
    actual_latency_s: Optional[float] = None
    actual_accuracy: Optional[float] = None
    correct: Optional[bool] = None
    speculative: bool = False
    error: Optional[str] = None


class RoutingPipeline:
    """Dynamic, cost-aware pipeline that routes each prompt to one model.

    Features:
      - Cost-aware model selection with Thompson Sampling bandit
      - Circuit breaker for failing models
      - Retry with exponential backoff
      - Optional speculative execution (parallel cascade)
      - Audit log (JSONL) + Prometheus-compatible metrics
      - Model warmup & LRU eviction
    """

    def __init__(self, runner: OllamaRunner, spec, registry: Optional[ModelRegistry] = None,
                 classifier_model: str = "gemma3-270m-t02",
                 default_min_accuracy: float = 0.90,
                 default_max_latency_s: float = 30.0,
                 default_max_cost: float = float("inf"),
                 enable_speculative: bool = False,
                 speculative_confidence_threshold: float = 0.85,
                 audit_log_path: Optional[str] = None,
                 max_warm_models: int = 3,
                 warmup_every_n: int = 10):
        self.runner = runner
        self.spec = spec
        # All known extraction tasks (invoice, QA, tickets...). Routing picks
        # the spec matching the classified task; "general" (no spec) falls
        # back to plain chat instead of forcing invoice fields on questions.
        self.specs = {spec.name: spec}
        _tasks_dir = pathlib.Path(__file__).resolve().parent.parent / "tasks"
        if _tasks_dir.exists():
            from pp.spec import load_spec as _load_spec
            for _f in sorted(_tasks_dir.glob("*.yaml")):
                try:
                    _s = _load_spec(_f)
                    self.specs.setdefault(_s.name, _s)
                except Exception:
                    pass
        self.registry = registry or ModelRegistry()
        # Saved news headlines (fetch_news.py) injected into chat answers for
        # current-events questions, so they work offline with a stated date.
        self.news_cache_path = pathlib.Path(DEFAULT_CACHE_PATH)
        self.classifier = TaskClassifier(runner, model=classifier_model)
        self.router = CostAwareRouter(self.registry, self.classifier)
        self.default_min_accuracy = default_min_accuracy
        self.default_max_latency_s = default_max_latency_s
        self.default_max_cost = default_max_cost

        self.enable_speculative = enable_speculative
        self.speculative_confidence_threshold = speculative_confidence_threshold

        self.audit_log_path = audit_log_path
        self._audit_lock = threading.Lock()
        if audit_log_path:
            pathlib.Path(audit_log_path).parent.mkdir(parents=True, exist_ok=True)

        self.metrics = RoutingMetrics()
        self._metrics_lock = threading.Lock()

        self.max_warm_models = max_warm_models
        self.warmup_every_n = warmup_every_n
        self._warm_models: list[str] = []
        self._warm_lock = threading.Lock()
        self._calls_since_warmup = 0

        self._last_decision: Optional[RouteDecision] = None
        self._last_classification: Optional[TaskClassification] = None
        self._shot_pools: dict = {}

    def _shot_pool(self, spec):
        """Train examples for few-shot serving, loaded lazily per spec.
        Measured: 3-shot similar lifts invoice extraction 75% -> 90% on val
        (both Gemma 1B models), so extraction serving uses it."""
        if spec.name not in self._shot_pools:
            pool = []
            try:
                from pp.data import load_jsonl, split
                data_path = pathlib.Path(spec.data)
                if not data_path.is_absolute():
                    data_path = pathlib.Path(__file__).resolve().parent.parent / spec.data
                pool = split(load_jsonl(data_path), spec.split, spec.seed)["train"]
            except Exception:
                pool = []
            self._shot_pools[spec.name] = pool
        return self._shot_pools[spec.name]

    # ------------------------------------------------------------------
    # Warmup / LRU
    # ------------------------------------------------------------------
    def _ensure_warm(self, model: str):
        with self._warm_lock:
            if model in self._warm_models:
                self._warm_models.remove(model)
                self._warm_models.append(model)
                return
            if len(self._warm_models) >= self.max_warm_models:
                self._warm_models.pop(0)
            self._warm_models.append(model)
        try:
            self.runner.warmup(model)
        except Exception:
            pass

    def _maybe_warmup(self):
        self._calls_since_warmup += 1
        if self._calls_since_warmup >= self.warmup_every_n:
            self._calls_since_warmup = 0
            with self._warm_lock:
                if self._warm_models:
                    self.runner.warmup(self._warm_models[-1])

    # ------------------------------------------------------------------
    # Audit log
    # ------------------------------------------------------------------
    def _write_audit(self, entry: AuditEntry):
        if not self.audit_log_path:
            return
        with self._audit_lock:
            with open(self.audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(entry)) + "\n")

    # ------------------------------------------------------------------
    # Core execution
    # ------------------------------------------------------------------
    # For open-ended chat there are no benchmark accuracy stats per model yet
    # (and no accuracy target to meet), so the cost router's fallback would
    # happily pick the tiny classifier model. Prefer a capable local model
    # for general prompts; stats for the "general" task still accumulate.
    # Order follows measured behaviour on this class of local models: Qwen3
    # 0.6B Q8 summarises/answers most faithfully, Gemma 1B next; the 270M and
    # extraction-tuned variants are last resorts (they paraphrase the system
    # prompt or drop facts instead of answering).
    GENERAL_CHAT_MODELS = (
        "qwen3-0.6b-q8-t02", "hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0",
        "gemma3-1b-t02", "gemma3:1b",
        "qwen3-0.6b-q4-t02", "hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
        "gemma-strict-t02", "gemma-strict",
        "tiny-json-t02", "hf.co/ChristianAzinn/tiny-json:Q8_0",
        "gemma3-270m-t02", "gemma3:270m",
    )
    # Tasks executed with a structured-extraction spec. Everything else
    # (general, short_qa via Ask) is answered with plain chat.
    EXTRACT_TASKS = ("invoice_extraction", "ticket_urgency")

    def route(self, prompt: str, min_accuracy: Optional[float] = None,
              max_latency_s: Optional[float] = None, max_cost: Optional[float] = None,
              force_model: Optional[str] = None,
              use_lower_bound: bool = True,
              task_override: Optional[str] = None) -> RouteDecision:
        decision = self.router.route(
            prompt,
            min_accuracy=min_accuracy or self.default_min_accuracy,
            max_latency_s=max_latency_s or self.default_max_latency_s,
            max_cost=max_cost or self.default_max_cost,
            known_tasks=list(self.specs.keys()) + ["general"],
            force_model=force_model,
            use_lower_bound=use_lower_bound,
            task_override=task_override,
        )
        if decision.task_category in ("general", "short_qa") and not force_model:
            # Quality gate: among chat-capable installed models pick the best
            # MEASURED lower-bound accuracy for this task (ties -> preference
            # order). The decision is flagged fallback until some model's
            # measured lower bound actually meets the requested target — better
            # routing must never silently trade away the accuracy target.
            candidates: list[str] = []
            for m in self.GENERAL_CHAT_MODELS:
                if m not in candidates and self.registry.get_profile(m):
                    candidates.append(m)
            fb = self._pick_fallback_chat_model()
            if fb and fb not in candidates:
                candidates.append(fb)
            if candidates:
                requested = min_accuracy or self.default_min_accuracy
                requested_lat = max_latency_s or self.default_max_latency_s

                def _measured(name):
                    return self.registry.get_profile(name).stats_for(decision.task_category)

                def _est_lat(name):
                    s = _measured(name)
                    # Measured latency (incl. latency-only chat records) wins;
                    # size/100 is the unmeasured prior. The token cap by budget
                    # (see _execute_chat) bounds actual generation time.
                    return s.lat_mean or self.registry.get_profile(name).size_mb / 100.0

                # Latency-aware: prefer candidates estimated to meet the latency
                # target; only exceed it (flagged) if none do.
                within_latency = [c for c in candidates if _est_lat(c) <= requested_lat]
                pool = within_latency or candidates
                best_name = min(
                    pool,
                    key=lambda nm: (-_measured(nm).acc_lower, -_measured(nm).acc,
                                    candidates.index(nm)),
                )
                profile = self.registry.get_profile(best_name)
                st = _measured(best_name)
                lat = _est_lat(best_name)
                acc_met = st.n > 0 and st.acc_lower >= requested
                lat_met = lat <= requested_lat
                met = acc_met and lat_met
                unmet = []
                if not acc_met:
                    unmet.append(f"below {requested:.0%} measured target")
                if not lat_met:
                    unmet.append(f"exceeds {requested_lat:.0f}s latency target")
                decision = RouteDecision(
                    model=best_name,
                    task_category=decision.task_category,
                    complexity_score=decision.complexity_score,
                    estimated_accuracy=st.acc,
                    estimated_latency=lat,
                    estimated_cost=profile.cost_proxy(lat),
                    reason=(
                        f"{decision.task_category} chat: measured-quality pick {best_name}"
                        + ("" if met else " (" + "; ".join(unmet) + ")")
                    ),
                    fallback=not met,
                    exploration=False,
                    candidates_considered=decision.candidates_considered,
                    measured_runs=st.n,
                )
        return decision

    def _pick_fallback_chat_model(self) -> Optional[str]:
        """When none of the preferred chat models is installed (any user's
        machine): pick a chat-family model near ~2GB from whatever IS
        installed locally, else the smallest non-embedding model."""
        families = ("gemma", "qwen", "llama", "mistral", "phi", "deepseek",
                    "command", "aya", "tinyllama", "falcon")
        profiles = []
        for name in self.registry.list_models():
            profile = self.registry.get_profile(name)
            if profile and "embed" not in name.lower():
                profiles.append(profile)
        chatty = [
            p for p in profiles
            if 200 <= p.size_mb <= 12000
            and any(f in p.name.lower() for f in families)
        ]
        if chatty:
            # Prefer Qwen-family instruction models (best measured faithfulness
            # at this size), then Gemma, then the rest; within a family prefer
            # the larger file (higher quantization) up to ~12GB.
            def rank(p):
                n = p.name.lower()
                fam = 0 if "qwen" in n else 1 if "gemma" in n else 2
                return (fam, -p.size_mb)
            return min(chatty, key=rank).name
        if profiles:
            return min(profiles, key=lambda p: p.size_mb).name
        return None

    def _finish_outcome(self, effective_task, decision, entry, pred, meta):
        """Shared outcome recording for execute() and execute_stream():
        metrics, registry/bandit/circuit updates, audit entry. Exactly once."""
        with self._metrics_lock:
            cost_saved = max(0.0, decision.estimated_cost - meta.get("latency_s", 0) * 100)
            self.metrics.record_decision(
                decision.model, effective_task,
                decision.exploration, decision.fallback,
                meta["latency_s"], cost_saved,
            )

        # Single source of truth: router.record_outcome() handles registry,
        # bandit, and circuit breaker updates. Do NOT call registry directly.
        correct = meta.get("correct")
        failed = meta.get("error") is not None
        # Record MEASURED accuracy when the executor provides one (summarisation
        # faithfulness; extraction field correctness), so router stats reflect
        # quality. Pure open-ended chat has no accuracy ground truth (None):
        # record latency only - never a fake 0.5 that pins stats at 50%.
        measured_accuracy = meta.get("accuracy")
        if measured_accuracy is None:
            self.router.record_latency_outcome(
                effective_task, decision.model,
                latency=meta["latency_s"],
                success=correct if correct is not None else False,
                failed=failed,
            )
        else:
            self.router.record_outcome(
                effective_task, decision.model,
                accuracy=measured_accuracy,
                latency=meta["latency_s"],
                success=correct if correct is not None else False,
                failed=failed,
            )

        entry.actual_latency_s = meta["latency_s"]
        entry.actual_accuracy = meta.get("accuracy")
        entry.correct = meta.get("correct")
        entry.speculative = meta.get("speculative", False)
        entry.error = meta.get("error")
        self._write_audit(entry)
        return pred, decision, meta

    def execute(self, prompt: str, min_accuracy: Optional[float] = None,
                max_latency_s: Optional[float] = None, max_cost: Optional[float] = None,
                force_model: Optional[str] = None,
                on_failure: Optional[Callable[[str], Any]] = None,
                use_lower_bound: bool = True,
                task_override: Optional[str] = None):
        """Route + execute a single prompt.

        Outcome recording (registry + bandit + circuit breaker) is delegated
        entirely to router.record_outcome() to avoid double-counting.
        """
        decision = self.route(
            prompt,
            min_accuracy=min_accuracy,
            max_latency_s=max_latency_s,
            max_cost=max_cost,
            force_model=force_model,
            use_lower_bound=use_lower_bound,
            task_override=task_override,
        )
        self._last_decision = decision

        # Reuse the router's classification (task + complexity are on the
        # decision); re-classifying here would double the LLM classify cost.
        effective_task = decision.task_category or self.spec.name
        # Structured extraction only for invoice/ticket documents. General
        # questions and short_qa go to plain chat so the user gets a normal
        # LLM answer to whatever they actually asked.
        spec = self.specs.get(effective_task) if effective_task in self.EXTRACT_TASKS else None
        self._last_classification = TaskClassification(
            task_category=effective_task,
            complexity_score=decision.complexity_score,
            confidence=0.0,
            reason="from router decision",
        )

        self._ensure_warm(decision.model)
        self._maybe_warmup()

        prompt_hash = str(hash(prompt))[:16]
        entry = AuditEntry(
            timestamp=time.time(),
            prompt_hash=prompt_hash,
            task=effective_task,
            complexity_score=decision.complexity_score,
            selected_model=decision.model,
            candidates_considered=decision.candidates_considered,
            selection_reason=decision.reason,
            exploration=decision.exploration,
            fallback=decision.fallback,
            estimated_accuracy=decision.estimated_accuracy,
            estimated_latency=decision.estimated_latency,
            estimated_cost=decision.estimated_cost,
        )

        if spec is None:
            # No extraction spec for this task (e.g. a general question):
            # answer with plain chat instead of forcing invoice fields.
            pred, meta = self._execute_chat(
                prompt, decision, entry,
                latency_budget_s=(max_latency_s or self.default_max_latency_s),
            )
        elif self.enable_speculative:
            pred, meta = self._execute_speculative(prompt, decision, entry, spec)
        else:
            pred, meta = self._execute_single(prompt, decision, entry, spec)

        return self._finish_outcome(effective_task, decision, entry, pred, meta)

    def _prepare_chat(self, prompt: str, decision: RouteDecision,
                      latency_budget_s: Optional[float] = None):
        """Build messages/options for chat execution (shared by the buffered
        _execute_chat and the streaming execute_stream)."""
        user_text = prompt

        # Grounded summarisation: select key sentences from the user's own
        # text first (verbatim, always faithful), then let the LLM compress
        # ONLY those sentences. Verified after generation; on failure the
        # verbatim extractive summary is returned instead.
        summarize = _is_summarize_request(prompt)
        grounded_text = None
        source_for_score = None
        if summarize:
            source = extract_source_text(prompt)
            source_for_score = source or None
            sentences = split_sentences(source)
            if len(sentences) >= 3:
                # Select a couple more sentences than the requested length so
                # the compression step has material to cover all main points
                # (capped at 60% of the source to keep the input focused).
                target = target_sentence_count(prompt, len(sentences))
                k = min(len(sentences), target + 2,
                        max(target, int(len(sentences) * 0.6 + 0.999)))
                selected = extractive_summary(source, k)
                grounded_text = " ".join(selected)
                source_for_score = grounded_text
                user_text = (
                    "Summarize ONLY the following text. Output only the summary, "
                    "no preamble:\n\n" + grounded_text
                )

        # Deterministic tools (calculator / python runner / file reader /
        # file search / live web search): run detection here; calculator
        # answers short-circuit the LLM entirely (exact by construction).
        tools = run_tools(
            prompt,
            docs_path=_settings.DOCS_PATH,
            web_enabled=_settings.WEB_SEARCH_ENABLED,
        )
        direct_answer = tools.direct_answer
        if direct_answer is None and tools.context and grounded_text is None:
            user_text += "\n\nTool results (use these facts):\n" + tools.context

        # Current-events questions: ground the answer in the locally saved
        # news snapshot when one exists (offline at ask time); otherwise say
        # so briefly and point at the paste/fetch options. Never invent news.
        # (Skipped when summarising user-supplied text: that text is
        # authoritative, and when live web search already supplied headlines.)
        if grounded_text is None and not tools.web_done and is_news_query(prompt):
            snapshot = load_snapshot(self.news_cache_path)
            if snapshot:
                context = snapshot_context(snapshot)
                age_h = snapshot_age_hours(snapshot)
                if age_h is not None and age_h > 24:
                    context += (
                        f"\nNote: this snapshot is {age_h:g} hours old and may be stale "
                        "for 'today' claims — say so when you state its date."
                    )
                user_text += (
                    "\n\nCurrent-events context — a locally saved news snapshot. "
                    "Base any current-events claims ONLY on these headlines, "
                    "state the snapshot date in your answer, and do not invent "
                    "stories that are not listed:\n" + context
                )
            else:
                user_text += (
                    "\n\nNote: the user is asking for current news, but no local "
                    "news snapshot is saved on this computer yet. In one short "
                    "sentence (no long apology) say there is no saved snapshot, "
                    "that they can paste headlines for you to work from, and "
                    "then give background only, clearly not presented as today's news."
                )

        system_text = (
            "You are a helpful assistant running locally. Do whatever the "
            "user asks: answer questions, explain concepts, write or edit "
            "text and code, summarise or translate pasted material, make "
            "lists/plans, and solve problems. Follow the format and length "
            "the user requests; use their language. If they paste text and "
            "ask about it, answer from that text. You have no live internet: "
            "for current events use only a news snapshot supplied in the "
            "user message and name its date. Plain text or markdown as "
            "appropriate — no JSON unless the user asks for JSON."
        )
        if summarize:
            # Small local models drift off-topic when summarising: pin them to
            # the source text with explicit faithfulness rules.
            system_text += (
                " SUMMARY RULES: The user wants a summary of text they provided. "
                "Output ONLY the summary itself — no preamble such as 'Here is a "
                "summary', no commentary about these rules, and do not repeat or "
                "continue the original text. Use ONLY facts present in their text: "
                "do not invent names, numbers, dates or opinions, and do not bring "
                "in outside knowledge. Preserve important names, places, dates and "
                "numbers exactly as written. Cover ALL main points (who, what, "
                "when, where, key figures and outcomes) in logical order. Match "
                "the requested length/format (lines, words, bullet points); if "
                "none is given, aim for about a quarter of the original length."
            )
        code_prompt = is_code_request(prompt) and not source_for_score
        if code_prompt:
            # Small models burn the token budget on planning prose before any
            # code appears — steer them to emit the code block first.
            system_text += (
                " CODE RULES: Output the code FIRST in a single fenced code block "
                "with a language tag, preceded by at most one short sentence. "
                "No feature-by-feature planning discussion before the code. "
                "Keep any explanation after the code brief."
            )
        # Brevity for every chat answer, whatever model was picked: bare
        # default-temperature models otherwise add preamble/filler and burn
        # the token budget (and wall-clock) on words that carry no answer.
        system_text += (
            " ANSWER RULES: Answer directly — your first line is the answer. "
            "No preamble ('Sure', 'Certainly', 'Here is...'), no restating "
            "the question, no closing filler ('Let me know if you need "
            "anything else'). Give only what was asked, as briefly as the "
            "task allows, then STOP. No extra examples, caveats or follow-up "
            "offers unless asked."
        )
        if "qwen" in decision.model.lower():
            user_text += "\n/no_think"
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ]
        # Uniform low temperature (0.2) for every chat task and every model:
        # summaries must stay factual, and bare models without a baked-in
        # temperature would otherwise default to 0.8 and ramble. (The runner
        # enforces the same default for non-chat calls; explicit here keeps
        # the cache key honest.) Token cap scales with the requested latency
        # budget so a tight budget yields a shorter, faster answer instead of
        # silently overrunning it — except code, which needs room to actually
        # contain the program. Short QA answers are one-or-two sentences:
        # cap them hard so a rambling model stops early instead of filling
        # the whole budget.
        if summarize:
            chat_options = {"num_predict": 1024, "temperature": 0.2}
        elif code_prompt:
            chat_options = {"num_predict": 1536 if (latency_budget_s or 0) > 30 else 1024,
                            "temperature": 0.2}
        elif decision.task_category == "short_qa":
            chat_options = {"num_predict": 256, "temperature": 0.2}
        elif latency_budget_s is not None and latency_budget_s <= 10:
            chat_options = {"num_predict": 512, "temperature": 0.2}
        elif latency_budget_s is not None and latency_budget_s > 30:
            chat_options = {"num_predict": 1536, "temperature": 0.2}
        else:
            chat_options = {"num_predict": 1024, "temperature": 0.2}
        # Qwen3 thinking variants can burn the whole token budget on hidden
        # reasoning (the /no_think suffix is template-dependent), leaving a
        # truncated stub — disable thinking explicitly for them.
        think_arg = False if "qwen" in decision.model.lower() else None
        return {
            "messages": messages,
            "summarize": summarize,
            "grounded_text": grounded_text,
            "source_for_score": source_for_score,
            "chat_options": chat_options,
            "think_arg": think_arg,
            "code_prompt": code_prompt,
            "direct_answer": direct_answer,
            "tools_used": tools.tools_used,
        }

    def _finalize_chat(self, text, prompt, prep, last_meta, last_error, t0):
        """Shared chat tail: strip narration, grounded faithfulness gate,
        measured accuracy. Returns (pred, meta) in the _execute_chat shape."""
        text = _strip_narration_preamble(text or "")
        grounded_text = prep["grounded_text"]
        source_for_score = prep["source_for_score"]
        if grounded_text and not is_faithful(text, grounded_text):
            text = grounded_text
            last_error = None
            source_for_score = grounded_text

        quality_kind = None
        if source_for_score:
            measured_accuracy = faithfulness_score(text, source_for_score)
            quality_kind = "faithfulness"
        elif text and is_code_request(prompt):
            measured_accuracy = code_quality_score(text, prompt)
            quality_kind = "code"
        elif text:
            measured_accuracy = None
        else:
            measured_accuracy = 0.0

        pred = {"answer": text}
        meta = {
            "latency_s": last_meta.get("latency_s", time.perf_counter() - t0),
            "tokens_per_s": last_meta.get("tokens_per_s", 0),
            "output_tokens": last_meta.get("output_tokens", 0),
            "prompt_tokens": last_meta.get("prompt_tokens", 0),
            "cached": last_meta.get("cached", False),
            "wall_s": time.perf_counter() - t0,
            "correct": bool(text),
            "accuracy": measured_accuracy,
            "quality_kind": quality_kind,
            "tools_used": prep.get("tools_used", []),
            "speculative": False,
            "error": None if text else (last_error or "empty response"),
        }
        return pred, meta

    @staticmethod
    def _direct_result(prep, t0):
        """Calculator short-circuit result (exact by construction)."""
        return {"answer": prep["direct_answer"]}, {
            "latency_s": 0.0, "tokens_per_s": 0, "output_tokens": 0,
            "prompt_tokens": 0, "cached": False,
            "wall_s": time.perf_counter() - t0, "correct": True,
            "accuracy": 1.0, "quality_kind": "tool",
            "tools_used": prep.get("tools_used", ["calculator"]),
            "speculative": False, "error": None,
        }

    def _execute_chat(self, prompt: str, decision: RouteDecision,
                      entry: AuditEntry, latency_budget_s: Optional[float] = None):
        """Plain conversational answer for tasks with no extraction spec
        (general questions, short QA). Behaves like a normal chat LLM: do
        whatever the user asked — answer, explain, write, edit, summarise,
        translate, code, calculate. Returns {"answer": <text>} as the
        prediction so the API/frontend shape stays uniform."""
        t0 = time.perf_counter()
        prep = self._prepare_chat(prompt, decision, latency_budget_s)
        messages = prep["messages"]
        chat_options = prep["chat_options"]
        think_arg = prep["think_arg"]
        code_prompt = prep["code_prompt"]
        if prep.get("direct_answer"):
            return self._direct_result(prep, t0)
        text = ""
        last_meta = {}
        last_error = None
        best_text, best_score, best_meta = "", -1.0, {}
        for _attempt in range(2):
            try:
                r = self.runner.chat(
                    decision.model, messages,
                    options=chat_options, use_cache=False, think=think_arg,
                )
                text = (r.get("text") or "").strip()
                last_error = None if text else "empty response"
                if code_prompt:
                    # Keep the best-scoring attempt; retry once if the first
                    # answer is truncated/unusable code.
                    sc = code_quality_score(text, prompt)
                    if sc > best_score:
                        best_text, best_score, best_meta = text, sc, r
                    last_meta = r
                    if sc >= 0.5:
                        break
                else:
                    last_meta = r
                    if text:
                        break
            except Exception as e:
                last_error = str(e)
        if code_prompt and best_text:
            text, last_meta = best_text, best_meta

        return self._finalize_chat(text, prompt, prep, last_meta, last_error, t0)

    @staticmethod
    def _decision_payload(d) -> dict:
        return {
            "model": d.model,
            "task_category": d.task_category,
            "complexity_score": d.complexity_score,
            "estimated_accuracy": d.estimated_accuracy,
            "estimated_latency": d.estimated_latency,
            "estimated_cost": d.estimated_cost,
            "reason": d.reason,
            "fallback": d.fallback,
            "exploration": d.exploration,
            "candidates_considered": d.candidates_considered,
            "measured_runs": getattr(d, "measured_runs", 0),
        }

    @staticmethod
    def _result_payload(pred, meta) -> dict:
        return {
            "prediction": pred,
            "latency_s": meta.get("latency_s"),
            "correct": meta.get("correct"),
            "accuracy": meta.get("accuracy"),
            "quality_kind": meta.get("quality_kind"),
            "tools_used": meta.get("tools_used", []),
            "cached": meta.get("cached", False),
            "speculative": meta.get("speculative", False),
            "error": meta.get("error"),
        }

    def execute_stream(self, prompt: str, min_accuracy: Optional[float] = None,
                       max_latency_s: Optional[float] = None, max_cost: Optional[float] = None,
                       force_model: Optional[str] = None,
                       use_lower_bound: bool = True,
                       task_override: Optional[str] = None):
        """Streaming version of execute(). Yields event dicts:
        {"type": "decision", ...} first, then {"type": "token", "text": ...}
        deltas for chat tasks (extraction tasks emit decision+done only),
        {"type": "reset"} when a retry/fallback replaces streamed text, and
        a final {"type": "done", "decision": ..., "result": ...}.
        Outcome recording happens exactly once, as in execute()."""
        decision = self.route(
            prompt,
            min_accuracy=min_accuracy,
            max_latency_s=max_latency_s,
            max_cost=max_cost,
            force_model=force_model,
            use_lower_bound=use_lower_bound,
            task_override=task_override,
        )
        self._last_decision = decision
        yield {"type": "decision", "decision": self._decision_payload(decision)}

        effective_task = decision.task_category or self.spec.name
        spec = self.specs.get(effective_task) if effective_task in self.EXTRACT_TASKS else None
        self._last_classification = TaskClassification(
            task_category=effective_task,
            complexity_score=decision.complexity_score,
            confidence=0.0,
            reason="from router decision",
        )
        self._ensure_warm(decision.model)
        self._maybe_warmup()
        entry = AuditEntry(
            timestamp=time.time(),
            prompt_hash=str(hash(prompt))[:16],
            task=effective_task,
            complexity_score=decision.complexity_score,
            selected_model=decision.model,
            candidates_considered=decision.candidates_considered,
            selection_reason=decision.reason,
            exploration=decision.exploration,
            fallback=decision.fallback,
            estimated_accuracy=decision.estimated_accuracy,
            estimated_latency=decision.estimated_latency,
            estimated_cost=decision.estimated_cost,
        )

        if spec is not None:
            if self.enable_speculative:
                pred, meta = self._execute_speculative(prompt, decision, entry, spec)
            else:
                pred, meta = self._execute_single(prompt, decision, entry, spec)
            self._finish_outcome(effective_task, decision, entry, pred, meta)
            yield {"type": "done", "decision": self._decision_payload(decision),
                   "result": self._result_payload(pred, meta)}
            return

        prep = self._prepare_chat(
            prompt, decision,
            latency_budget_s=(max_latency_s or self.default_max_latency_s),
        )
        t0 = time.perf_counter()
        if prep.get("direct_answer"):
            pred, meta = self._direct_result(prep, t0)
            yield {"type": "token", "text": pred["answer"]}
            self._finish_outcome(effective_task, decision, entry, pred, meta)
            yield {"type": "done", "decision": self._decision_payload(decision),
                   "result": self._result_payload(pred, meta)}
            return
        streamed = ""
        text = ""
        last_meta = {}
        last_error = None
        best_text, best_score, best_meta = "", -1.0, {}
        for attempt in range(2):
            chunks = []
            holder = {}
            try:
                if hasattr(self.runner, "chat_stream"):
                    for delta in self.runner.chat_stream(
                            decision.model, prep["messages"],
                            options=prep["chat_options"], think=prep["think_arg"],
                            on_meta=holder.update):
                        chunks.append(delta)
                        streamed += delta
                        yield {"type": "token", "text": delta}
                else:
                    r = self.runner.chat(
                        decision.model, prep["messages"],
                        options=prep["chat_options"], use_cache=False,
                        think=prep["think_arg"],
                    )
                    holder.update(r)
                    text_once = (r.get("text") or "").strip()
                    if text_once:
                        chunks.append(text_once)
                        streamed += text_once
                        yield {"type": "token", "text": text_once}
            except Exception as e:
                last_error = str(e)
            text = "".join(chunks).strip()
            last_meta = holder
            last_error = None if text else (last_error or "empty response")
            if prep["code_prompt"]:
                sc = code_quality_score(text, prompt)
                if sc > best_score:
                    best_text, best_score, best_meta = text, sc, holder
                if sc >= 0.5:
                    break
                if attempt == 0:
                    yield {"type": "reset"}
                    streamed = ""
            elif text:
                break
        if prep["code_prompt"] and best_text:
            text, last_meta = best_text, best_meta

        pred, meta = self._finalize_chat(text, prompt, prep, last_meta, last_error, t0)
        final_answer = pred["answer"]
        if final_answer != streamed:
            yield {"type": "reset"}
            if final_answer:
                yield {"type": "token", "text": final_answer}
        self._finish_outcome(effective_task, decision, entry, pred, meta)
        yield {"type": "done", "decision": self._decision_payload(decision),
               "result": self._result_payload(pred, meta)}

    def _execute_single(self, prompt: str, decision: RouteDecision,
                        entry: AuditEntry, spec=None):
        from pp.space import Genome, build_pipeline

        spec = spec or self.spec
        pool = self._shot_pool(spec)
        # Measured on val-20 (gemma-strict-t02): 0-shot 75% -> 3-shot similar
        # 90% -> 5-shot similar + strict template 100%. Serving uses the best
        # measured config; fall back to 0-shot only if no train pool exists.
        g = Genome(
            model=decision.model,
            n_shots=5 if pool else 0,
            use_schema=True,
            prompt="strict" if pool else "base",
            no_think="qwen" in decision.model.lower(),
            shot_select="similar" if pool else "random",
        )
        pipe = build_pipeline(g, self.runner, spec, shot_pool=pool, logprobs=True)

        last_error = None
        max_retries = self.router.get_max_retries()
        for attempt in range(1, max_retries + 2):
            try:
                t0 = time.perf_counter()
                pred, meta = pipe.run(prompt)
                if spec.name == "invoice_extraction" and pred is not None:
                    pred = normalize_invoice_fields(pred)
                wall = time.perf_counter() - t0

                correct = None
                if pred is not None:
                    fields_ok = all(
                        pred.get(f) is not None and str(pred[f]).strip()
                        for f in spec.output_fields
                    )
                    correct = fields_ok

                self.router.record_success(spec.name, decision.model)

                return pred, {
                    "latency_s": meta["latency_s"],
                    "tokens_per_s": meta.get("tokens_per_s", 0),
                    "output_tokens": meta.get("output_tokens", 0),
                    "prompt_tokens": meta.get("prompt_tokens", 0),
                    "cached": meta.get("cached", False),
                    "wall_s": wall,
                    "correct": correct,
                    "accuracy": float(correct) if correct is not None else None,
                    "speculative": False,
                    "error": None,
                }
            except (requests.exceptions.RequestException, json.JSONDecodeError,
                    KeyError, ValueError, TypeError) as e:
                last_error = e
                self.router.record_retry(spec.name, decision.model, attempt,
                                         max_retries)
                with self._metrics_lock:
                    self.metrics.record_retry()
                if attempt <= max_retries:
                    continue
                self.router.record_failure(spec.name, decision.model, time.time())
                with self._metrics_lock:
                    self.metrics.record_error()
                    self.metrics.record_circuit_breaker_open()
                return None, {
                    "latency_s": 0.0,
                    "tokens_per_s": 0,
                    "output_tokens": 0,
                    "prompt_tokens": 0,
                    "cached": False,
                    "wall_s": 0.0,
                    "correct": None,
                    "accuracy": None,
                    "speculative": False,
                    "error": str(last_error),
                }

    def _execute_speculative(self, prompt: str, decision: RouteDecision,
                             entry: AuditEntry, spec=None):
        from pp.space import Genome, build_pipeline
        from pp.cascade import confident

        spec = spec or self.spec

        parts = decision.model.split("|")
        small_model = parts[0]

        all_models = self.registry.list_models()
        big_model = None
        for m in all_models:
            if m != small_model:
                big_model = m
                break

        if not big_model:
            return self._execute_single(prompt, decision, entry, spec)

        pool = self._shot_pool(spec)
        shots = 5 if pool else 0
        sel = "similar" if pool else "random"
        tmpl = "strict" if pool else "base"
        g_small = Genome(
            model=small_model, n_shots=shots, use_schema=True, prompt=tmpl,
            no_think="qwen" in small_model.lower(), shot_select=sel,
        )
        g_big = Genome(
            model=big_model, n_shots=shots, use_schema=True, prompt=tmpl,
            no_think="qwen" in big_model.lower(), shot_select=sel,
        )
        pipe_small = build_pipeline(g_small, self.runner, spec, shot_pool=pool, logprobs=True)
        pipe_big = build_pipeline(g_big, self.runner, spec, shot_pool=pool, logprobs=True)

        t0 = time.perf_counter()
        pred_small, meta_small = pipe_small.run(prompt)
        if spec.name == "invoice_extraction" and pred_small is not None:
            pred_small = normalize_invoice_fields(pred_small)
        small_latency = time.perf_counter() - t0

        is_confident = confident(
            pred_small, spec,
            meta={"min_logprob": meta_small.get("min_logprob")},
            min_lp=-0.5,
        )

        if is_confident:
            correct = None
            if pred_small is not None:
                correct = all(
                    pred_small.get(f) is not None and str(pred_small[f]).strip()
                    for f in spec.output_fields
                )

            with self._metrics_lock:
                self.metrics.record_speculative(early_return=True)

            return pred_small, {
                "latency_s": meta_small["latency_s"],
                "tokens_per_s": meta_small.get("tokens_per_s", 0),
                "output_tokens": meta_small.get("output_tokens", 0),
                "prompt_tokens": meta_small.get("prompt_tokens", 0),
                "cached": meta_small.get("cached", False),
                "wall_s": time.perf_counter() - t0,
                "correct": correct,
                "accuracy": float(correct) if correct is not None else None,
                "speculative": True,
                "speculative_early_return": True,
                "error": None,
            }

        t0_big = time.perf_counter()
        pred_big, meta_big = pipe_big.run(prompt)
        if spec.name == "invoice_extraction" and pred_big is not None:
            pred_big = normalize_invoice_fields(pred_big)
        big_latency = time.perf_counter() - t0_big

        correct = None
        if pred_big is not None:
            correct = all(
                pred_big.get(f) is not None and str(pred_big[f]).strip()
                for f in spec.output_fields
            )

        with self._metrics_lock:
            self.metrics.record_speculative(early_return=False)

        return pred_big, {
            "latency_s": meta_small["latency_s"] + meta_big["latency_s"],
            "tokens_per_s": meta_big.get("tokens_per_s", 0),
            "output_tokens": meta_small.get("output_tokens", 0) + meta_big.get("output_tokens", 0),
            "prompt_tokens": meta_small.get("prompt_tokens", 0) + meta_big.get("prompt_tokens", 0),
            "cached": meta_small.get("cached", False) and meta_big.get("cached", False),
            "wall_s": time.perf_counter() - t0,
            "correct": correct,
            "accuracy": float(correct) if correct is not None else None,
            "speculative": True,
            "speculative_early_return": False,
            "error": None,
        }

    def validate(self, prompt: str, gold: dict, min_accuracy: Optional[float] = None,
                 max_latency_s: Optional[float] = None, max_cost: Optional[float] = None,
                 force_model: Optional[str] = None,
                 use_lower_bound: bool = True,
                 task_override: Optional[str] = None):
        pred, decision, meta = self.execute(
            prompt,
            min_accuracy=min_accuracy,
            max_latency_s=max_latency_s,
            max_cost=max_cost,
            force_model=force_model,
            use_lower_bound=use_lower_bound,
            task_override=task_override,
        )

        fields = (self.specs.get(decision.task_category) or self.spec).output_fields
        ok_fields = {
            f: (pred is not None and f in pred and norm(pred[f]) == norm(gold[f]))
            for f in fields
        } if pred else {f: False for f in fields}
        correct = all(ok_fields.values()) if pred else False

        meta["correct"] = correct
        meta["field_accuracy"] = ok_fields
        meta["gold"] = gold
        meta["pred"] = pred
        return pred, decision, meta

    def last_decision(self) -> Optional[RouteDecision]:
        return self._last_decision

    def last_classification(self) -> Optional[TaskClassification]:
        return self._last_classification

    def registry_summary(self) -> dict:
        return self.registry.all_stats()

    def metrics_summary(self) -> dict:
        with self._metrics_lock:
            return self.metrics.to_dict()

    def export_metrics_prometheus(self) -> str:
        m = self.metrics_summary()
        lines = [
            f'# HELP pareto_router_decisions_total Total routing decisions',
            f'# TYPE pareto_router_decisions_total counter',
            f'pareto_router_decisions_total {m["decisions_total"]}',
            f'# HELP pareto_router_explorations_total Bandit exploration decisions',
            f'# TYPE pareto_router_explorations_total counter',
            f'pareto_router_explorations_total {m["explorations_total"]}',
            f'# HELP pareto_router_fallbacks_total Fallback decisions (constraints not met)',
            f'# TYPE pareto_router_fallbacks_total counter',
            f'pareto_router_fallbacks_total {m["fallbacks_total"]}',
            f'# HELP pareto_router_retries_total Total retry attempts',
            f'# TYPE pareto_router_retries_total counter',
            f'pareto_router_retries_total {m["retries_total"]}',
            f'# HELP pareto_router_errors_total Total errors',
            f'# TYPE pareto_router_errors_total counter',
            f'pareto_router_errors_total {m["errors_total"]}',
            f'# HELP pareto_router_cost_saved_total Estimated cost saved vs baseline',
            f'# TYPE pareto_router_cost_saved_total counter',
            f'pareto_router_cost_saved_total {m["cost_saved_vs_baseline_total"]}',
            f'# HELP pareto_router_latency_p50_s P50 latency',
            f'# TYPE pareto_router_latency_p50_s gauge',
            f'pareto_router_latency_p50_s {m["latency_p50_s"]}',
            f'# HELP pareto_router_latency_p95_s P95 latency',
            f'# TYPE pareto_router_latency_p95_s gauge',
            f'pareto_router_latency_p95_s {m["latency_p95_s"]}',
            f'# HELP pareto_router_latency_p99_s P99 latency',
            f'# TYPE pareto_router_latency_p99_s gauge',
            f'pareto_router_latency_p99_s {m["latency_p99_s"]}',
        ]
        for model, count in m["decisions_by_model"].items():
            lines.append(f'pareto_router_decisions_by_model{{model="{model}"}} {count}')
        for task, count in m["decisions_by_task"].items():
            lines.append(f'pareto_router_decisions_by_task{{task="{task}"}} {count}')
        return "\n".join(lines) + "\n"
