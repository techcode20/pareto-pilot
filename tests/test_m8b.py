"""M8b: tests for the dynamic cost-aware routing layer."""
import json, pathlib, sys, tempfile, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from pp.spec import load_spec
from pp.data import load_jsonl, split
from pp.model_registry import ModelRegistry, ModelProfile, TaskStats
from pp.task_classifier import TaskClassifier, TaskClassification
from pp.router import CircuitBreakerState, CostAwareRouter, RouteDecision
from pp.routing_pipeline import RoutingPipeline

ROOT = pathlib.Path(__file__).resolve().parent.parent


class FakeRunnerForRouter:
    """Fake runner that returns canned responses for classification and execution."""

    def __init__(self, examples):
        self.lookup = {e["text"]: e["label"] for e in examples}
        self.calls = []

    def chat(self, model, messages, schema=None, options=None, think=None,
             use_cache=True, logprobs=False, **kw):
        self.calls.append((model, messages[-1]["content"] if messages else ""))
        content = messages[-1]["content"] if messages else ""
        lab = dict(self.lookup.get(content, {"vendor": "Acme", "invoice_number": "INV-1",
                                              "date": "2026-01-02", "total": "10.50"}))
        return {"text": json.dumps(lab), "latency_s": 0.5, "tokens_per_s": 10.0,
                "output_tokens": 5, "prompt_tokens": 20, "cached": False, "min_logprob": -0.01}

    def warmup(self, model):
        pass

    def list_models(self):
        return {}

    def model_memory(self, model):
        return {"size_mb": 500.0, "vram_mb": 0.0}


def _setup_registry_with_history():
    """Create a registry with synthetic historical data."""
    registry = ModelRegistry()
    registry.register_model("gemma3-270m-t02", size_mb=270, vram_mb=270)
    registry.register_model("gemma3-1b-t02", size_mb=1000, vram_mb=1000)
    registry.register_model("qwen3-0.6b-q4-t02", size_mb=600, vram_mb=600)
    registry.register_model("qwen3-0.6b-q8-t02", size_mb=800, vram_mb=800)

    # Register task descriptions for cross-task transfer learning
    registry.register_task_description("invoice_extraction",
                                       "Extract vendor, invoice number, date and total from invoice text")
    registry.register_task_description("ticket_urgency",
                                       "Classify customer support ticket urgency level")
    registry.register_task_description("short_qa",
                                       "Answer questions using only the provided context")

    # Invoice task history: Beta(alpha=1+9, beta=1+1) = Beta(10, 2) -> acc ~0.83
    for _ in range(9):
        registry.update_from_run("invoice_extraction", "gemma3-270m-t02", 1.0, 1.0)
    registry.update_from_run("invoice_extraction", "gemma3-270m-t02", 0.0, 1.2)

    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0)

    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q4-t02", 1.0, 2.0)

    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q8-t02", 1.0, 4.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q8-t02", 1.0, 4.0)
    registry.update_from_run("invoice_extraction", "qwen3-0.6b-q8-t02", 1.0, 4.0)

    # Ticket task history
    for _ in range(8):
        registry.update_from_run("ticket_urgency", "gemma3-1b-t02", 1.0, 3.0)
    registry.update_from_run("ticket_urgency", "gemma3-1b-t02", 0.0, 3.0)
    registry.update_from_run("ticket_urgency", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("ticket_urgency", "qwen3-0.6b-q4-t02", 1.0, 2.0)
    registry.update_from_run("ticket_urgency", "qwen3-0.6b-q4-t02", 1.0, 2.0)

    return registry


def test_model_stats_beta_distribution():
    """TaskStats uses Beta distribution for continuous accuracy."""
    st = TaskStats(n=5, alpha=6.0, beta=2.0)
    assert abs(st.acc - 0.75) < 0.001  # 6/(6+2) = 0.75
    assert 0.0 <= st.acc_lower <= st.acc
    assert st.acc <= st.acc_upper <= 1.0


def test_model_registry_register_and_stats():
    registry = _setup_registry_with_history()
    assert "gemma3-270m-t02" in registry.list_models()
    profile = registry.get_profile("gemma3-270m-t02")
    assert profile is not None
    assert profile.size_mb == 270

    st = profile.stats_for("invoice_extraction")
    assert st.n == 10
    # Beta(1+9, 1+1) = Beta(10, 2) -> acc ~0.833
    assert 0.8 < st.acc < 0.85
    assert st.lat_mean > 0


def test_model_registry_best_for_picks_cheapest():
    registry = _setup_registry_with_history()
    result = registry.best_for("invoice_extraction", min_accuracy=0.90,
                               max_latency=10.0, use_lower_bound=False)
    assert result is not None
    model, st = result
    # gemma3-1b-t02: Beta(10,2) acc=0.909, cost=1000*3=3000 -> passes 0.90 filter
    # qwen3-0.6b-q4-t02: Beta(6,2) acc=0.857 < 0.90 -> filtered out
    assert model == "gemma3-1b-t02"


def test_model_registry_best_for_respects_accuracy():
    registry = _setup_registry_with_history()
    result = registry.best_for("invoice_extraction", min_accuracy=0.90,
                               max_latency=10.0, use_lower_bound=False)
    assert result is not None
    model, st = result
    assert st.acc >= 0.90


def test_model_registry_best_for_none_when_no_candidate():
    registry = _setup_registry_with_history()
    result = registry.best_for("invoice_extraction", min_accuracy=1.0,
                               max_latency=0.001, use_lower_bound=False)
    assert result is None


def test_model_registry_blended_stats_sparse_task():
    registry = _setup_registry_with_history()
    st = registry.get_blended_stats("brand_new_task", "gemma3-270m-t02",
                                     min_own_examples=5)
    assert st.n == 0


def test_model_registry_blended_stats_with_neighbors():
    registry = ModelRegistry()
    registry.register_model("test-model", size_mb=500, vram_mb=500)
    registry.register_task_description("invoice_extraction",
                                       "extract customer invoice data from text")
    registry.register_task_description("ticket_urgency",
                                       "classify customer support ticket urgency level")

    for _ in range(20):
        registry.update_from_run("ticket_urgency", "test-model", 1.0, 2.0)

    registry.update_from_run("invoice_extraction", "test-model", 1.0, 1.0)

    own = registry.get_profile("test-model").stats_for("invoice_extraction")
    assert own.n == 1

    blended = registry.get_blended_stats("invoice_extraction", "test-model",
                                          min_own_examples=5)
    assert blended.n > 1


def test_router_selects_cheapest_meeting_constraints():
    registry = _setup_registry_with_history()
    router = CostAwareRouter(registry)
    decision = router.route(
        "Invoice from Acme, INV-100, total $50.00",
        min_accuracy=0.90,
        max_latency_s=10.0,
        known_tasks=["invoice_extraction"],
        use_lower_bound=False,
    )
    # gemma3-1b-t02: Beta(10,2) acc=0.909, passes 0.90 filter
    # qwen3-0.6b-q4-t02: Beta(6,2) acc=0.857, filtered out
    assert decision.model == "gemma3-1b-t02"
    assert not decision.fallback


def test_router_fallback_when_no_candidate():
    registry = _setup_registry_with_history()
    router = CostAwareRouter(registry)
    decision = router.route(
        "Invoice from Acme, INV-100, total $50.00",
        min_accuracy=1.0,
        max_latency_s=0.001,
        known_tasks=["invoice_extraction"],
    )
    assert decision.fallback is True
    assert decision.model is not None


def test_router_force_model_bypasses_classification():
    registry = _setup_registry_with_history()
    router = CostAwareRouter(registry)
    decision = router.route(
        "anything at all",
        force_model="qwen3-0.6b-q8-t02",
        known_tasks=["invoice_extraction"],
    )
    assert decision.model == "qwen3-0.6b-q8-t02"


def test_task_classifier_heuristic_invoice():
    classifier = TaskClassifier(runner=None)
    result = classifier.classify(
        "Invoice from Acme Inc, INV-1042, dated 2026-03-14, total $1,234.50",
        known_tasks=["invoice_extraction", "ticket_urgency", "short_qa"],
    )
    assert result.task_category == "invoice_extraction"
    assert result.confidence > 0
    assert 0.0 <= result.complexity_score <= 1.0


def test_task_classifier_heuristic_ticket():
    classifier = TaskClassifier(runner=None)
    result = classifier.classify(
        "Critical server outage affecting all customers, urgent",
        known_tasks=["invoice_extraction", "ticket_urgency", "short_qa"],
    )
    assert result.task_category == "ticket_urgency"


def test_task_classifier_instruction_is_general():
    """Ask-anything prompts stay general chat even when they mention
    invoice/ticket words — they must not be forced into extraction."""
    classifier = TaskClassifier(runner=None)
    known = ["invoice_extraction", "ticket_urgency", "short_qa", "general"]
    for prompt in [
        "Write a short email asking about invoice INV-1 and its total due date",
        "Explain what an invoice total due date means",
        "What are the best schools in Chennai?",
        "what is today's news in chennai",
        "Explain why the server is down and how to fix the error",
        "What is the total due on invoice INV-4821?",
        "search my files: what fields does the invoice_extraction spec in tasks define?",
    ]:
        result = classifier.classify(prompt, known_tasks=known)
        assert result.task_category == "general", prompt


def test_task_classifier_raw_invoice_document():
    classifier = TaskClassifier(runner=None)
    known = ["invoice_extraction", "ticket_urgency", "short_qa", "general"]
    result = classifier.classify(
        "Bluewave Logistics\nInvoice No: INV-4821\nDate: 8 Aug 2025\nTotal Due: INR 951.83",
        known_tasks=known,
    )
    assert result.task_category == "invoice_extraction"


def test_task_classifier_extraction_request_is_invoice():
    classifier = TaskClassifier(runner=None)
    result = classifier.classify(
        "Extract the vendor, invoice number, date and total from this "
        "invoice: Acme INV-1042 dated 2026-03-14 total $10.50",
        known_tasks=["invoice_extraction", "ticket_urgency", "short_qa", "general"],
    )
    assert result.task_category == "invoice_extraction"


def _general_chat_pipeline():
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    runner = FakeRunnerForRouter(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    return rp


def test_routing_pipeline_general_question_uses_chat():
    """Open-ended questions get a chat answer from a capable model, not an
    invoice-shaped hallucination from the tiny classifier model."""
    rp = _general_chat_pipeline()
    pred, decision, meta = rp.execute(
        "What are the best schools in Chennai?",
        min_accuracy=0.90, max_latency_s=10.0,
    )
    assert decision.task_category == "general"
    assert decision.model == "qwen3-0.6b-q8-t02"
    assert "answer" in pred and pred["answer"]


def test_routing_pipeline_short_qa_override_uses_chat():
    rp = _general_chat_pipeline()
    pred, decision, meta = rp.execute(
        "What is the capital of France?", task_override="short_qa",
    )
    assert decision.task_category == "short_qa"
    assert "answer" in pred and pred["answer"]


def test_news_query_detection_and_snapshot_context():
    from pp.news import is_news_query, load_snapshot, snapshot_context

    assert is_news_query("What is today's news in Chennai?")
    assert is_news_query("Give me the latest headlines")
    assert is_news_query("What happened in Chennai today?")
    assert not is_news_query("Explain what an invoice total due date means")

    snap = {"fetched_at": "2026-12-19T09:00:00+00:00", "query": "Chennai",
            "source": "Google News RSS",
            "items": [{"title": "Chennai metro phase 2 opens", "published": "Sat, 19 Dec 2026", "source": "Example News"}]}
    ctx = snapshot_context(snap)
    assert "2026-12-19" in ctx and "Chennai metro phase 2 opens" in ctx
    assert load_snapshot(pathlib.Path("does-not-exist.json")) is None


def test_routing_pipeline_news_question_uses_snapshot():
    """With a saved snapshot, a news question is answered grounded in those
    headlines (injected into the chat prompt) — fully offline at ask time."""
    rp = _general_chat_pipeline()
    tmp = pathlib.Path(tempfile.mkdtemp()) / "news_cache.json"
    tmp.write_text(json.dumps({
        "fetched_at": "2026-12-19T09:00:00+00:00", "query": "Chennai",
        "source": "Google News RSS",
        "items": [{"title": "Chennai metro phase 2 opens to public",
                   "published": "Sat, 19 Dec 2026", "source": "Example News"}],
    }), encoding="utf-8")
    rp.news_cache_path = tmp

    # Isolate from live web search: this test pins the OFFLINE snapshot path.
    import pp.routing_pipeline as _rp_mod
    _old_web = _rp_mod._settings.WEB_SEARCH_ENABLED
    _rp_mod._settings.WEB_SEARCH_ENABLED = False
    try:
        pred, decision, meta = rp.execute("What is today's news in Chennai?")
    finally:
        _rp_mod._settings.WEB_SEARCH_ENABLED = _old_web
    assert decision.task_category == "general"
    assert "answer" in pred and pred["answer"]
    sent = "\n".join(content for _m, content in rp.runner.calls)
    assert "Chennai metro phase 2 opens to public" in sent
    assert "locally saved news snapshot" in sent


def test_registry_sync_from_ollama_registers_every_local_model():
    """Any user's locally installed models become candidates — no fixed list.
    Existing stats are preserved; only the size is refreshed."""
    registry = _setup_registry_with_history()
    n_before = registry.get_profile("gemma3-1b-t02").stats_for("invoice_extraction").n

    added = registry.sync_from_ollama({
        "gemma3-1b-t02:latest": 806_000_000,
        "llama3.2:3b": 2_000_000_000,
        "some-embed:latest": 100_000_000,
    })

    assert "llama3.2:3b" in added and "some-embed" in added
    assert "gemma3-1b-t02" not in added
    assert registry.get_profile("gemma3-1b-t02").stats_for("invoice_extraction").n == n_before
    assert registry.get_profile("gemma3-1b-t02").size_mb == 806.0
    assert registry.get_profile("llama3.2:3b").size_mb == 2000.0


def test_registry_reload_stats_does_not_double_count():
    registry = ModelRegistry()
    registry.register_model("reload-probe-model", size_mb=500)
    registry.update_from_run("invoice_extraction", "reload-probe-model", 1.0, 1.0)
    assert registry.get_profile("reload-probe-model").stats_for("invoice_extraction").n == 1

    registry.reload_stats()
    # Cleared and replayed from DB: no rows for the probe model -> 0, not 2.
    assert registry.get_profile("reload-probe-model").stats_for("invoice_extraction").n == 0


def test_benchmark_discover_local_models():
    import benchmark as bench
    assert bench.discover_local_models({"b:3b": 2, "a:latest": 1, "a:latest": 1}) == ["a", "b:3b"]
    assert bench.discover_local_models({}) == []


def test_routing_pipeline_general_picks_local_model_when_preferred_absent():
    """On a machine without the preferred chat models, general chat uses the
    best chat-capable model that IS installed (embedding models skipped)."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    runner = FakeRunnerForRouter(examples)
    registry = ModelRegistry()
    registry.models.clear()  # simulate a fresh machine (no DB-loaded models)
    registry.register_model("llama3.2:3b", size_mb=2000)
    registry.register_model("tiny-embed", size_mb=100)
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")

    pred, decision, meta = rp.execute("What are the best schools in Chennai?")
    assert decision.task_category == "general"
    assert decision.model == "llama3.2:3b"
    assert "answer" in pred and pred["answer"]


def test_task_classifier_finance_paragraph_is_general():
    """A paragraph that merely contains totals/dates/amounts (no invoice
    marker) is text to discuss/summarise, not an invoice document."""
    classifier = TaskClassifier(runner=None)
    result = classifier.classify(
        "Grand Total 5,331.30 crore for the period ending September 15, 2025, "
        "including tax of 533.13 crore in the total amount.",
        known_tasks=["invoice_extraction", "ticket_urgency", "short_qa", "general"],
    )
    assert result.task_category == "general"


def test_routing_pipeline_summarize_uses_faithful_prompt():
    """Summarise requests get source-only rules + low temperature so small
    local models stay on-topic instead of paraphrasing the system prompt."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)

    class CapturingRunner(FakeRunnerForRouter):
        def chat(self, model, messages, schema=None, options=None, think=None,
                 use_cache=True, logprobs=False, **kw):
            self.captured_messages = messages
            self.captured_options = options
            return super().chat(model, messages, schema=schema, options=options,
                                think=think, use_cache=use_cache, logprobs=logprobs, **kw)

    runner = CapturingRunner(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    pred, decision, meta = rp.execute(
        "Summarize this paragraph in 3 lines: The metro project costs Rs 100 "
        "crore and will finish in December 2027."
    )
    assert decision.task_category == "general"
    assert pred["answer"]
    system = runner.captured_messages[0]["content"]
    assert "Output ONLY the summary" in system
    assert "do not invent" in system
    assert runner.captured_options.get("temperature") == 0.2


def test_summarize_helpers():
    from pp.summarize import extract_source_text, extractive_summary, is_faithful, split_sentences

    src = extract_source_text(
        "Summarize this in 2 lines: The metro costs Rs 100 crore. "
        "It will finish in 2027. Officials spoke on Tuesday.")
    assert src.startswith("The metro costs")

    src2 = extract_source_text(
        "The metro costs Rs 100 crore. It will finish in 2027. Officials spoke on Tuesday.\n"
        "Summarize the above in 2 lines.")
    assert "Summarize the above" not in src2

    long_src = extract_source_text(
        "Summarize this paragraph in 3-4 lines: The Chennai Metro project costing "
        "Rs 61843 crore will add 118.9 km across three corridors by December 2027. "
        "Madhavaram-Sholinganallur is 38% complete and Light House-Poonamallee is 51% complete.")
    assert long_src.startswith("The Chennai Metro")
    assert "Summarize this paragraph" not in long_src

    sents = split_sentences(
        "Rs. 5 lakh was paid to each shopkeeper. 42 stations are planned. "
        "The minister spoke on Tuesday at length about the history of the city.")
    assert len(sents) == 3

    sel = extractive_summary(
        "The metro costs Rs 100 crore and will finish in December 2027. "
        "It will carry 1.2 million passengers daily. The weather was pleasant on Tuesday. "
        "42 stations are planned.", max_sentences=2)
    joined = " ".join(sel)
    assert "Rs 100 crore" in joined or "42 stations" in joined

    src_text = "The metro costs Rs 100 crore and will finish in 2027."
    assert is_faithful("The metro costs Rs 100 crore and will finish in 2027.", src_text)
    assert not is_faithful("The metro costs Rs 100 crore.", src_text)  # dropped a key number (<90% recall)
    assert not is_faithful("The metro costs Rs 999 crore and will finish in 2027.", src_text)  # invented number
    assert not is_faithful("Something entirely unrelated about cooking pasta tonight.", src_text)

    from pp.summarize import faithfulness_score, key_coverage
    assert faithfulness_score(src_text, src_text) == 1.0
    assert faithfulness_score("The metro costs Rs 999 crore and will finish in 2027.", src_text) < 0.9
    full = ("The metro costs Rs 100 crore and will finish in December 2027. "
            "It will carry 1.2 million passengers daily. The weather was pleasant on Tuesday. "
            "42 stations are planned at Thousand Lights and Teynampet.")
    sel = extractive_summary(full, max_sentences=2)
    assert key_coverage(sel, full) >= 0.5  # greedy picks number/name-rich sentences first


def test_routing_pipeline_general_prefers_measured_quality():
    """With measured stats, general chat picks the best measured lower-bound
    model — preference order only breaks ties (quality is not traded away
    for routing convenience)."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    runner = FakeRunnerForRouter(examples)
    registry = ModelRegistry()
    registry.models.clear()
    registry.register_model("qwen3-0.6b-q8-t02", size_mb=639)
    registry.register_model("gemma3-1b-t02", size_mb=806)
    for _ in range(20):
        registry.update_from_run("general", "qwen3-0.6b-q8-t02", 0.5, 5.0)
        registry.update_from_run("general", "gemma3-1b-t02", 0.95, 5.0)
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    pred, decision, meta = rp.execute("What are the best schools in Chennai?")
    assert decision.task_category == "general"
    assert decision.model == "gemma3-1b-t02"


def test_routing_pipeline_summarize_grounded_fallback():
    """When the LLM compression is unfaithful (here the fake runner returns
    invoice JSON), Ask returns the verbatim extractive summary instead."""
    rp = _general_chat_pipeline()
    text = (
        "The metro project costs Rs 100 crore and will finish in December 2027. "
        "It will add 42 new stations including underground ones at Thousand Lights. "
        "Construction is 38 percent complete on the first corridor. "
        "The weather remained pleasant throughout the week."
    )
    pred, decision, meta = rp.execute("Summarize this paragraph in 2 lines:\n\n" + text)
    assert decision.task_category == "general"
    assert "INV-1" not in pred["answer"]
    assert "Rs 100 crore" in pred["answer"] or "42" in pred["answer"]
    # Extractive fallback is faithful by construction -> measured accuracy 1.0
    assert meta["accuracy"] >= 0.9


def test_extractive_summary_counts_two_digit_numbers():
    """18% / 24% are key facts: the reservoir sentence must be selected even
    though its numbers are two digits (regression: length filter dropped them)."""
    from pp.summarize import extractive_summary
    text = (
        "The shortage deepened this week as rains fell far below normal levels. "
        "Storage at Chembarambakkam fell to 18 percent while Poondi stood at 24 percent. "
        "The minister spoke at length about the long history of water supply in the city over many years. "
        "850 lorries will be deployed from Thursday across north Chennai wards."
    )
    joined = " ".join(extractive_summary(text, max_sentences=2))
    assert "18" in joined and "24" in joined


def test_normalize_invoice_fields():
    from pp.pipeline import normalize_invoice_fields
    out = normalize_invoice_fields({"vendor": "Bluewave Logistics", "invoice_number": "INV-4821",
                                    "date": "8 Aug 2025", "total": "INR 951.83"})
    assert out["date"] == "2025-08-08" and out["total"] == "951.83"
    out2 = normalize_invoice_fields({"date": "16/11/2025", "total": "$1,944.75"})
    assert out2["date"] == "2025-11-16" and out2["total"] == "1944.75"
    assert normalize_invoice_fields({"date": "2025-06-26", "total": "3551.85"})["date"] == "2025-06-26"


def test_news_snapshot_staleness():
    from datetime import datetime, timezone
    from pp.news import is_stale, snapshot_age_hours
    old = {"fetched_at": "2026-12-01T09:00:00+00:00"}
    assert snapshot_age_hours(old) > 24 and is_stale(old)
    fresh = {"fetched_at": datetime.now(timezone.utc).isoformat()}
    assert not is_stale(fresh)
    assert snapshot_age_hours({}) is None


def test_routing_pipeline_decision_carries_measured_runs_and_normalizes():
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)
    rp = _general_chat_pipeline()
    pred, decision, meta = rp.execute(sp["val"][0]["text"],
                                      min_accuracy=0.90, max_latency_s=10.0)
    assert decision.task_category == "invoice_extraction"
    assert decision.measured_runs >= 1
    assert len(pred["date"]) == 10 and pred["date"][4] == "-"
    assert "." in pred["total"] and "," not in pred["total"]


def test_registry_record_latency_no_fake_accuracy():
    """Latency-only recording must not manufacture accuracy stats (the old
    neutral-0.5 recording pinned displayed accuracy at 50% forever)."""
    registry = ModelRegistry()
    registry.register_model("latency-probe", size_mb=500)
    registry.record_latency("general", "latency-probe", 2.0)
    registry.record_latency("general", "latency-probe", 4.0)
    st = registry.get_profile("latency-probe").stats_for("general")
    assert st.n == 0 and st.lat_n == 2
    assert st.lat_mean == 3.0


def test_routing_pipeline_pure_chat_records_no_accuracy():
    """Open chat has no accuracy ground truth: meta accuracy is None and the
    registry gains latency only (measured_runs stays 0)."""
    rp = _general_chat_pipeline()
    pred, decision, meta = rp.execute("What are the best schools in Chennai?")
    assert decision.task_category == "general"
    assert meta["accuracy"] is None
    assert decision.measured_runs == 0
    st = rp.registry.get_profile(decision.model).stats_for("general")
    assert st.n == 0 and st.lat_n >= 1


def test_code_quality_score():
    from pp.code_quality import code_quality_score, is_code_request
    assert is_code_request("write a code to supermarket management")
    assert not is_code_request("What is the capital of France?")
    good = ("```python\nclass Store:\n    def __init__(self):\n        self.items = []\n"
            "    def add(self, item):\n        self.items.append(item)\n\n"
            "store = Store()\nstore.add('milk')\nprint(store.items)\n```")
    assert code_quality_score(good, "write python code") >= 0.85
    broken = "```python\ndef broken(:\n    pass\n```"
    assert code_quality_score(broken, "write python code") < 0.6
    assert code_quality_score("Here is some advice about code in general.", "write code") == 0.15


def test_routing_pipeline_code_prompt_records_quality():
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)

    class CodeRunner(FakeRunnerForRouter):
        def chat(self, model, messages, schema=None, options=None, think=None,
                 use_cache=True, logprobs=False, **kw):
            if schema is None:
                return {"text": "```python\ndef add(a, b):\n    return a + b\n\nprint(add(1, 2))\n```",
                        "latency_s": 0.5, "tokens_per_s": 10.0, "output_tokens": 20,
                        "prompt_tokens": 10, "cached": False}
            return super().chat(model, messages, schema=schema, options=options,
                                think=think, use_cache=use_cache, logprobs=logprobs, **kw)

    runner = CodeRunner(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    pred, decision, meta = rp.execute(
        "write a code to supermarket management: Inventory class with add_item in python")
    assert decision.task_category == "general"
    assert meta["quality_kind"] == "code"
    assert meta["accuracy"] >= 0.8


def test_routing_pipeline_code_retry_keeps_best_attempt():
    """A truncated first code answer (thinking burned the budget) is retried
    once and the better-scoring attempt wins."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)

    class FlakyCodeRunner(FakeRunnerForRouter):
        def __init__(self, examples):
            super().__init__(examples)
            self.n = 0

        def chat(self, model, messages, schema=None, options=None, think=None,
                 use_cache=True, logprobs=False, **kw):
            if schema is None:
                self.n += 1
                text = "Here's a" if self.n == 1 else (
                    "```python\ndef add(a, b):\n    return a + b\n\nprint(add(1, 2))\n```")
                return {"text": text, "latency_s": 0.5, "tokens_per_s": 10.0,
                        "output_tokens": 20, "prompt_tokens": 10, "cached": False}
            return super().chat(model, messages, schema=schema, options=options,
                                think=think, use_cache=use_cache, logprobs=logprobs, **kw)

    runner = FlakyCodeRunner(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    pred, decision, meta = rp.execute("write a code to supermarket management in python")
    assert meta["quality_kind"] == "code"
    assert "def add" in pred["answer"]
    assert meta["accuracy"] >= 0.8


def test_registry_unknown_model_not_registered_on_outcome():
    """A bogus forced model must not pollute the registry (QA-03 phantom)."""
    registry = ModelRegistry()
    registry.models.clear()
    registry.update_from_run("general", "no-such-model-xyz", 0.0, 1.0, create=False)
    registry.record_latency("general", "no-such-model-xyz", 1.0, create=False)
    assert "no-such-model-xyz" not in registry.list_models()
    # Registered models still record normally (create=True default).
    registry.register_model("real-model", size_mb=500)
    registry.update_from_run("general", "real-model", 1.0, 1.0)
    assert registry.get_profile("real-model").stats_for("general").n == 1


def test_strip_narration_preamble():
    from pp.routing_pipeline import _strip_narration_preamble
    text = ("Okay, the user is asking about the capital of France. I need to recall it.\n\n"
            "The capital of France is Paris.")
    assert _strip_narration_preamble(text) == "The capital of France is Paris."
    # Legitimate first paragraphs are untouched.
    assert _strip_narration_preamble("Paris is the capital.\n\nIt has 2M people.").startswith("Paris")
    # Single-paragraph answers are untouched.
    assert _strip_narration_preamble("Okay, I need to write code.") == "Okay, I need to write code."
    # Stray think tags from template artifacts are removed anywhere.
    assert _strip_narration_preamble("</think> The capital is Paris.") == "The capital is Paris."
    assert _strip_narration_preamble("Answer text. </think> More text.") == "Answer text.  More text."
    # Short polite-filler lead-ins are dropped; substantive paragraphs that
    # merely open with a filler word are kept.
    assert _strip_narration_preamble(
        "Sure! Here's a quick answer:\n\nThe capital of France is Paris."
    ) == "The capital of France is Paris."
    assert _strip_narration_preamble(
        "Certainly.\n\nParis is the capital of France and its largest city by population."
    ).startswith("Paris")
    long_filler = ("Sure, the capital of France is Paris, a city known for the "
                   "Eiffel Tower, its museums, and centuries of history.\n\n"
                   "It has about two million residents.")
    assert _strip_narration_preamble(long_filler).startswith("Sure, the capital")


def test_runner_defaults_temperature_for_bare_models(tmp_path, monkeypatch):
    """Bare models have no baked-in temperature (Ollama default 0.8 -> ramble);
    the runner must send 0.2 unless the caller overrides it."""
    import pp.runner as runner_mod

    captured = []

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "hi"}, "load_duration": 0,
                    "eval_count": 1, "eval_duration": 100_000_000,
                    "prompt_eval_count": 1}

    def fake_post(url, json=None, timeout=None):
        captured.append(json)
        return FakeResp()

    monkeypatch.setattr(runner_mod.requests, "post", fake_post)
    runner = runner_mod.OllamaRunner(cache_path=str(tmp_path / "c.sqlite"))
    runner.chat("gemma3:1b", [{"role": "user", "content": "hi"}], use_cache=False)
    assert captured[-1]["options"]["temperature"] == 0.2
    runner.chat("gemma3:1b", [{"role": "user", "content": "hi"}],
                options={"temperature": 0.9}, use_cache=False)
    assert captured[-1]["options"]["temperature"] == 0.9


def test_routing_pipeline_general_chat_brevity_and_temperature():
    """General chat (any picked model) gets brevity rules + temperature 0.2
    so default-temperature models answer directly instead of rambling."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)

    class CapturingRunner(FakeRunnerForRouter):
        def chat(self, model, messages, schema=None, options=None, think=None,
                 use_cache=True, logprobs=False, **kw):
            self.captured_messages = messages
            self.captured_options = options
            return super().chat(model, messages, schema=schema, options=options,
                                think=think, use_cache=use_cache, logprobs=logprobs, **kw)

    runner = CapturingRunner(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    rp.execute("What is the capital of Australia?")
    system = runner.captured_messages[0]["content"]
    assert "ANSWER RULES" in system
    assert "No preamble" in system
    assert runner.captured_options.get("temperature") == 0.2


def test_routing_pipeline_extraction_uses_few_shot():
    """Serving extraction uses 3 similar train examples (measured 75% -> 90%
    on val vs 0-shot): system + 3 shot pairs + user = 8 messages."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    class CapRunner(FakeRunnerForRouter):
        def chat(self, model, messages, schema=None, options=None, think=None,
                 use_cache=True, logprobs=False, **kw):
            self.captured = messages
            return super().chat(model, messages, schema=schema, options=options,
                                think=think, use_cache=use_cache, logprobs=logprobs, **kw)

    runner = CapRunner(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    pred, decision, meta = rp.execute(sp["val"][0]["text"],
                                      min_accuracy=0.90, max_latency_s=10.0)
    assert len(runner.captured) >= 8
    assert runner.captured[1]["role"] == "user"  # first few-shot example


def test_routing_pipeline_execute_stream_events():
    """execute_stream yields decision -> token(s) -> done and records the
    outcome exactly once (latency-only for pure chat)."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)

    class StreamRunner(FakeRunnerForRouter):
        def chat_stream(self, model, messages, options=None, think=None, on_meta=None):
            yield "Hel"
            yield "lo"
            if on_meta:
                on_meta({"latency_s": 0.5, "tokens_per_s": 10.0, "output_tokens": 2,
                         "prompt_tokens": 5, "cached": False})

    runner = StreamRunner(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    events = list(rp.execute_stream("What is the capital of France?"))
    assert events[0]["type"] == "decision"
    assert events[-1]["type"] == "done"
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "Hello"
    assert events[-1]["result"]["prediction"]["answer"] == "Hello"
    st = registry.get_profile(events[-1]["decision"]["model"]).stats_for("general")
    assert st.lat_n >= 1  # latency recorded; accuracy untouched (pure chat)


def test_routing_pipeline_calculator_direct():
    """Arithmetic prompts are answered by the calculator tool exactly,
    without an LLM call (quality_kind=tool, accuracy 1.0)."""
    rp = _general_chat_pipeline()
    pred, decision, meta = rp.execute("calculate 123*45+7")
    assert decision.task_category == "general"
    assert "5542" in pred["answer"]
    assert meta["quality_kind"] == "tool"
    assert meta["accuracy"] == 1.0
    assert meta["tools_used"] == ["calculator"]


def test_routing_pipeline_code_block_runs_in_sandbox():
    """A fenced code block in the prompt is executed by the sandbox tool and
    its output injected into the LLM context."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)

    class CapRunner(FakeRunnerForRouter):
        def chat(self, model, messages, schema=None, options=None, think=None,
                 use_cache=True, logprobs=False, **kw):
            self.captured = messages
            return super().chat(model, messages, schema=schema, options=options,
                                think=think, use_cache=use_cache, logprobs=logprobs, **kw)

    runner = CapRunner(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")
    pred, decision, meta = rp.execute(
        "Run this python code:\n```python\nprint(sum(range(1, 101)))\n```")
    assert "python" in meta["tools_used"]
    user_content = runner.captured[-1]["content"]
    assert "5050" in user_content  # sandbox stdout injected as context


def test_routing_pipeline_execute_with_fake():
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    runner = FakeRunnerForRouter(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")

    pred, decision, meta = rp.execute(
        sp["val"][0]["text"],
        min_accuracy=0.90,
        max_latency_s=10.0,
    )
    assert decision.model is not None
    assert "latency_s" in meta
    assert "correct" in meta


def test_routing_pipeline_no_double_counting():
    """C1: validate() must not double-count outcomes in the registry."""
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    runner = FakeRunnerForRouter(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")

    gold = sp["val"][0]["label"]

    # Get the decision first to know which model will be used
    decision = rp.route(sp["val"][0]["text"], min_accuracy=0.90, max_latency_s=10.0,
                        use_lower_bound=False)
    n_before = registry.get_profile(decision.model).stats_for(spec.name).n

    pred, decision2, meta = rp.validate(
        sp["val"][0]["text"], gold,
        min_accuracy=0.90,
        max_latency_s=10.0,
        use_lower_bound=False,
    )

    n_after = registry.get_profile(decision2.model).stats_for(spec.name).n
    # Should be exactly +1, not +2 (double-counting bug)
    assert n_after == n_before + 1, f"Double-counting: {n_before} -> {n_after}"


def test_routing_pipeline_validate_updates_registry():
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    runner = FakeRunnerForRouter(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")

    gold = sp["val"][0]["label"]
    pred, decision, meta = rp.validate(
        sp["val"][0]["text"], gold,
        min_accuracy=0.90,
        max_latency_s=10.0,
        use_lower_bound=False,
    )
    assert "correct" in meta
    assert "field_accuracy" in meta
    st = registry.get_profile(decision.model).stats_for(spec.name)
    assert st.n >= 1


def test_routing_pipeline_prometheus_export():
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    runner = FakeRunnerForRouter(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         classifier_model="gemma3-270m-t02")

    pred, decision, meta = rp.execute(sp["val"][0]["text"], min_accuracy=0.90, max_latency_s=10.0)
    prom = rp.export_metrics_prometheus()
    assert "pareto_router_decisions_total" in prom
    assert "pareto_router_latency_p50_s" in prom
    assert "pareto_router_cost_saved_total" in prom


def test_circuit_breaker_opens_after_failures():
    registry = _setup_registry_with_history()
    router = CostAwareRouter(registry, circuit_breaker_threshold=2,
                             circuit_breaker_cooldown=60.0)

    now = time.time()
    router.record_failure("invoice_extraction", "gemma3-270m-t02", now)
    router.record_failure("invoice_extraction", "gemma3-270m-t02", now + 1)

    cb_state = router.circuit_state("invoice_extraction")
    assert cb_state["gemma3-270m-t02"]["state"] == "open"
    assert cb_state["gemma3-270m-t02"]["failures"] == 2


def test_circuit_breaker_is_open_is_pure_query():
    """M3: is_open() must not mutate state."""
    cb = CircuitBreakerState()
    cb.record_failure(time.time(), threshold=1, cooldown=60.0)
    assert cb.state == "open"
    # Call is_open() twice - state should not change
    assert cb.is_open(time.time()) is True
    assert cb.state == "open"  # still open, not transitioned


def test_bandit_state_tracking():
    registry = _setup_registry_with_history()
    router = CostAwareRouter(registry, bandit_enabled=True)

    router.record_outcome("invoice_extraction", "gemma3-270m-t02", 1.0, 1.0, True, False)
    router.record_outcome("invoice_extraction", "gemma3-270m-t02", 0.0, 1.0, False, False)
    router.record_outcome("invoice_extraction", "gemma3-1b-t02", 1.0, 3.0, True, False)

    state = router.bandit_state("invoice_extraction")
    assert "gemma3-270m-t02" in state


def test_speculative_execution_flag():
    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    runner = FakeRunnerForRouter(examples)
    registry = _setup_registry_with_history()

    rp_single = RoutingPipeline(runner, spec, registry=registry,
                                enable_speculative=False)
    pred, decision, meta = rp_single.execute(sp["val"][0]["text"], min_accuracy=0.90)
    assert meta["speculative"] == False

    rp_spec = RoutingPipeline(runner, spec, registry=registry,
                              enable_speculative=True)
    pred, decision, meta = rp_spec.execute(sp["val"][0]["text"], min_accuracy=0.90)
    assert meta["speculative"] == True


def test_audit_log_writes():
    import tempfile, os
    tmpdir = tempfile.mkdtemp()
    audit_path = os.path.join(tmpdir, "audit.jsonl")

    spec = load_spec(ROOT / "tasks" / "invoice.yaml")
    examples = load_jsonl(ROOT / spec.data)
    sp = split(examples, spec.split, spec.seed)

    runner = FakeRunnerForRouter(examples)
    registry = _setup_registry_with_history()
    rp = RoutingPipeline(runner, spec, registry=registry,
                         audit_log_path=audit_path)

    pred, decision, meta = rp.execute(sp["val"][0]["text"], min_accuracy=0.90)

    assert os.path.exists(audit_path)
    with open(audit_path) as f:
        lines = f.readlines()
    assert len(lines) >= 1
    entry = json.loads(lines[0])
    assert entry["task"] == "invoice_extraction"
    assert entry["selected_model"] is not None
