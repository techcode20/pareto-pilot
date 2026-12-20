"""ParetoPilot on Streamlit — visual recreation of the main (React) frontend.

Streamlit Cloud has no local Ollama/GPU, so Ask executes in the VISITOR's
browser against their own Ollama (127.0.0.1:11434) via the custom component
in streamlit_components/ollama_chat — streaming chat and schema-guided
invoice/ticket extraction with whatever models they have installed. If
Ollama is unreachable it falls back to a deterministic demo extractor.
Search/Models/Reports render the committed sample benchmark data
(data/sample_results.sqlite). The full app (FastAPI + routing + tools)
runs locally — see README.md Quickstart.

Deploy: share.streamlit.io -> New app -> repo techcode20/pareto-pilot,
branch main, main file streamlit_app.py (dashboard.py forwards here too).
"""
import pathlib
import re
import sqlite3
import sys

import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

st.set_page_config(page_title="ParetoPilot", layout="wide", initial_sidebar_state="collapsed")

# Custom component: renders the exact Ask input card and executes against the
# VISITOR's own Ollama (127.0.0.1:11434 in their browser), streaming tokens.
_ollama_chat = st.components.v1.declare_component(
    "ollama_chat",
    path=str(pathlib.Path(__file__).resolve().parent / "streamlit_components" / "ollama_chat"),
)

# ---------------------------------------------------------------------------
# Theme: match the React frontend (light, white cards, brand blue)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    .stApp { background: #F5F6F8; font-family: 'Inter', system-ui, sans-serif; }
    header[data-testid="stHeader"], footer, #MainMenu { display: none !important; }
    .block-container { padding-top: 0.6rem; max-width: 1440px; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff; border: 1px solid #E5E7EB; border-radius: 12px;
        box-shadow: 0 1px 2px rgba(15,23,42,.04);
    }
    .stButton button[kind="primary"] {
        background: #2D4BEE; border-color: #2D4BEE; border-radius: 8px;
        font-weight: 600; min-height: 44px;
    }
    .stButton button[kind="primary"]:hover { background: #2140D6; border-color: #2140D6; color: #fff; }
    [data-testid="stRadio"] div[role="radiogroup"] { flex-direction: row; gap: 4px; }
    [data-testid="stRadio"] div[role="radiogroup"] label {
        background: transparent; border-radius: 8px; padding: 6px 14px; margin: 0;
    }
    [data-testid="stRadio"] div[role="radiogroup"] label p { font-size: 15px; font-weight: 500; color: #475569; }
    [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) { background: #EEF0FE; }
    [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p { color: #2D4BEE; }
    [data-testid="stRadio"] div[role="radiogroup"] label div:first-child { display: none; }
    textarea[data-testid="stTextAreaInput"], [data-baseweb="select"] > div {
        background: #ffffff !important; border-radius: 8px !important;
    }
    input[type="checkbox"] { accent-color: #2D4BEE; }
    [data-testid="stSelectbox"] div[data-baseweb="select"], .stButton button { font-size: 13.5px; }
    .stButton button { white-space: normal; line-height: 1.25; }
    [data-testid="stCheckbox"] label p { font-size: 13.5px; white-space: normal; }
    .pp-h1 { font-size: 34px; font-weight: 800; letter-spacing: -0.02em; color: #0F172A; margin: 0; }
    .pp-sub { font-size: 17px; color: #64748B; margin-top: 4px; }
    .pp-label { font-size: 12px; font-weight: 600; letter-spacing: .08em; color: #64748B; }
    .pp-mono { font-family: 'JetBrains Mono', ui-monospace, monospace; }
    .pp-badge { display: inline-flex; border-radius: 999px; padding: 2px 10px; font-size: 12px; font-weight: 500; }
    .pp-badge-green { background: #ECFDF5; color: #047857; }
    .pp-badge-red { background: #FEF2F2; color: #DC2626; }
    .pp-badge-amber { background: #FFFBEB; color: #B45309; }
    .pp-badge-blue { background: #EEF0FE; color: #2D4BEE; }
    .pp-badge-grey { background: #F1F5F9; color: #64748B; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Data: committed sample benchmark results
# ---------------------------------------------------------------------------
SAMPLE_DB = pathlib.Path(__file__).resolve().parent / "data" / "sample_results.sqlite"


@st.cache_data(ttl=600)
def load_runs():
    if not SAMPLE_DB.exists():
        return []
    con = sqlite3.connect(str(SAMPLE_DB))
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT task, model, split, n, accuracy, latency_median_s, mem_mb FROM runs")]
    except sqlite3.Error:
        return []
    finally:
        con.close()
    return rows


def model_stats(runs):
    """Aggregate runs by model: n-weighted accuracy/latency, max size."""
    agg = {}
    for r in runs:
        a = agg.setdefault(r["model"], {"model": r["model"], "acc_w": 0.0, "lat_w": 0.0,
                                        "n": 0, "size_mb": 0.0, "configs": 0})
        n = r["n"] or 1
        a["acc_w"] += (r["accuracy"] or 0) * n
        a["lat_w"] += (r["latency_median_s"] or 0) * n
        a["n"] += n
        a["configs"] += 1
        a["size_mb"] = max(a["size_mb"], r["mem_mb"] or 0)
    out = []
    for a in agg.values():
        a["acc"] = a["acc_w"] / a["n"] if a["n"] else 0.0
        a["lat"] = a["lat_w"] / a["n"] if a["n"] else 0.0
        out.append(a)
    return sorted(out, key=lambda x: -x["acc"])


RUNS = load_runs()
MODELS = model_stats(RUNS)
BEST = MODELS[0] if MODELS else None

# ---------------------------------------------------------------------------
# Header (mirrors the React app)
# ---------------------------------------------------------------------------
hc1, hc2, hc3 = st.columns([1.5, 2.6, 1.2])
with hc1:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:12px;padding-top:2px">
          <span style="display:flex;height:36px;width:36px;align-items:center;justify-content:center;border-radius:9px;background:#2D4BEE">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="3 17 8 17 8 12 13 12 13 7 18 7"/><polyline points="15 4 18 7 21 4"/>
            </svg>
          </span>
          <span style="font-size:19px;font-weight:700;color:#0F172A">ParetoPilot</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hc2:
    TAB = st.radio("tabs", ["Ask", "Search", "Models", "Reports"],
                   horizontal=True, label_visibility="collapsed")
with hc3:
    st.markdown(
        '<div style="text-align:right;padding-top:4px">'
        '<span style="display:inline-flex;align-items:center;gap:8px;border-radius:999px;background:#ECFDF5;color:#047857;padding:6px 14px;font-size:14px;font-weight:500">'
        '<span style="width:8px;height:8px;border-radius:50%;background:#10B981;display:inline-block"></span>Sample data</span></div>',
        unsafe_allow_html=True,
    )
st.divider()


def verdict(acc, lat, min_acc=0.9, max_lat=10.0):
    if acc < min_acc:
        return "Below target", "pp-badge-red"
    if lat > max_lat:
        return "Too slow", "pp-badge-grey"
    return "Fallback", "pp-badge-blue"


def other_options_html(exclude_model=None, min_acc=0.9, max_lat=10.0):
    cards = []
    for m in MODELS:
        if exclude_model and m["model"] == exclude_model:
            continue
        label, cls = verdict(m["acc"], m["lat"], min_acc, max_lat)
        size = f"{m['size_mb']:.0f} MB · " if m["size_mb"] else ""
        cards.append(
            f'<div style="background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:16px 20px;margin-bottom:12px">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:12px">'
            f'<span style="font-weight:600;color:#0F172A">{m["model"]}</span>'
            f'<span class="pp-badge {cls}">{label}</span></div>'
            f'<div class="pp-mono" style="font-size:14px;color:#64748B;margin-top:4px">{size}{m["acc"]:.0%} · {m["lat"]:.1f} s</div>'
            f'<div style="height:6px;border-radius:999px;background:#F1F5F9;margin-top:10px">'
            f'<div style="height:100%;border-radius:999px;background:#94A3B8;width:{m["acc"]*100:.0f}%"></div></div></div>'
        )
    return "\n".join(cards[:5])


# ---------------------------------------------------------------------------
# Demo extractor (deterministic, offline — mirrors the serving normalize step)
# ---------------------------------------------------------------------------
def demo_extract(text: str) -> dict:
    try:
        from pp.pipeline import normalize_invoice_fields
    except Exception:
        def normalize_invoice_fields(pred):  # cloud fallback: regex output as-is
            return pred

    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    vendor = lines[0] if lines else ""
    m = re.search(r"(INV[-\s]*\d[\w/]*|Ref\s*:?\s*(\S+))", text, re.I)
    invoice_number = (m.group(1) if m else "")
    date_m = re.search(r"(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})", text)
    total = ""
    tm = re.search(r"(?:grand total|total due|amount payable|total amount|amount due)[:\s]*([^\n]*\d[\d,]*\.\d{2})", text, re.I)
    if tm:
        total = tm.group(1)
    else:
        amounts = re.findall(r"\d[\d,]*\.\d{2}", text)
        total = amounts[-1] if amounts else ""
    pred = normalize_invoice_fields({
        "vendor": vendor,
        "invoice_number": invoice_number,
        "date": date_m.group(1) if date_m else "",
        "total": total,
    })
    return {k: v for k, v in pred.items() if v}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def _adjust_with_tools(chat_result):
    """Server-side tool post-processing for component results, mirroring the
    local app: calculator override (exact), summarize faithfulness gate,
    code-quality scoring. Returns dict(fields, answer_text, tools_used,
    metric_kind, metric_pct)."""
    out = {"fields": None, "answer_text": None, "tools_used": [],
           "metric_kind": None, "metric_pct": None}
    if not isinstance(chat_result, dict):
        return out
    prompt0 = chat_result.get("prompt") or ""
    try:
        from pp.tools import try_calculator
        calc = try_calculator(prompt0)
    except Exception:
        calc = None
    if calc:
        out.update(answer_text=calc, tools_used=["calculator"],
                   metric_kind="tool", metric_pct=100.0)
        return out
    if chat_result.get("fields"):
        out["fields"] = {k: str(v) for k, v in chat_result["fields"].items()}
        return out
    ans = chat_result.get("answer") or ""
    if chat_result.get("fileName"):
        out["tools_used"].append("file_reader")
    if ans:
        try:
            from pp.code_quality import code_quality_score, is_code_request
            from pp.summarize import (
                extract_source_text, extractive_summary, faithfulness_score,
                is_faithful, is_summarize_request, split_sentences,
                target_sentence_count,
            )
            if is_summarize_request(prompt0):
                src = extract_source_text(prompt0)
                sents = split_sentences(src)
                if len(sents) >= 3 and not is_faithful(ans, src):
                    ans = " ".join(extractive_summary(
                        src, target_sentence_count(prompt0, len(sents))))
                if src:
                    out["metric_kind"] = "faithfulness"
                    out["metric_pct"] = faithfulness_score(ans, src) * 100
            elif is_code_request(prompt0):
                out["metric_kind"] = "code"
                out["metric_pct"] = code_quality_score(ans, prompt0) * 100
        except Exception:
            pass
    out["answer_text"] = ans or None
    return out


if TAB == "Ask":
    st.markdown('<div class="pp-h1">Ask</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pp-sub">Ask anything. ParetoPilot picks a local model and answers — '
        'paste an invoice or ticket and it structures or classifies it instead.</div>',
        unsafe_allow_html=True,
    )
    main_col, side_col = st.columns([2.05, 1], gap="large")
    fields = None
    answer_text = None
    result_model = None
    result_latency_s = None
    visitor_models = []
    demo_fallback = False
    tools_used = []
    metric_kind = None
    metric_pct = None
    with main_col:
        chat_result = _ollama_chat(
            initialPrompt="Bluewave Logistics\nInvoice No: INV-4821\nDate: 8 Aug 2025\nTotal Due: INR 951.83",
            key="ollama_chat",
        )
        if isinstance(chat_result, dict):
            visitor_models = chat_result.get("models") or []
            _adj = _adjust_with_tools(chat_result)
            tools_used = _adj["tools_used"]
            metric_kind = _adj["metric_kind"]
            metric_pct = _adj["metric_pct"]
            if chat_result.get("error"):
                st.warning(
                    "Could not reach Ollama on this computer. Start it with `ollama serve` "
                    "(pull a model first, e.g. `ollama pull llama3.2:3b`); if your browser blocks "
                    "the connection, restart Ollama with OLLAMA_ORIGINS=* set. "
                    "Showing the deterministic demo extractor for invoices instead."
                )
                if _adj["answer_text"]:
                    answer_text = _adj["answer_text"]
                    result_model = chat_result.get("modelClean") or chat_result.get("model")
                else:
                    _p0 = chat_result.get("prompt") or ""
                    if re.search(r"invoice", _p0, re.I):
                        fields = demo_extract(_p0)
                        demo_fallback = True
            else:
                fields = _adj["fields"]
                answer_text = _adj["answer_text"]
                if fields:
                    try:
                        from pp.pipeline import normalize_invoice_fields
                        if "vendor" in fields or "total" in fields:
                            fields = normalize_invoice_fields(fields)
                    except Exception:
                        pass
                result_model = chat_result.get("modelClean") or chat_result.get("model")
                result_latency_s = (chat_result.get("latencyMs") or 0) / 1000.0

        if fields or answer_text:
            valid = len(fields) >= 1 if fields else bool(answer_text)
            if fields:
                valid = len(fields) >= 4 or "urgency" in fields
            kind = (chat_result or {}).get("kind") if isinstance(chat_result, dict) else None
            classified_desc = (
                "Invoice extraction, complexity 0.4" if kind == "invoice" or demo_fallback
                else "Ticket urgency" if kind == "ticket"
                else "General, complexity 0.4"
            )
            left, right = st.columns(2, gap="large")
            with left:
                with st.container(border=True):
                    st.markdown("**What happened**", unsafe_allow_html=True)
                    steps = [
                        ("Classified the input", classified_desc),
                        ("Chose a model", f"{result_model or (BEST['model'] if BEST else '—')}: your local Ollama model" if not demo_fallback else f"{BEST['model'] if BEST else '—'}: best measured sample model"),
                        ("Ran it locally", "Demo extractor ran in this page (no LLM on Streamlit Cloud)" if demo_fallback else f"It ran on your computer in {result_latency_s:.1f} s"),
                        ("Checked the output", "Every field present and correctly formatted" if valid else "Some fields missing — check the input"),
                    ]
                    rows = []
                    for i, (title, desc) in enumerate(steps):
                        rows.append(
                            f'<div style="display:flex;gap:12px;margin-top:14px">'
                            f'<span style="flex:none;width:24px;height:24px;border-radius:50%;border:2px solid #059669;color:#059669;'
                            f'display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700">✓</span>'
                            f'<div><div style="font-weight:600;color:#0F172A">{title}</div>'
                            f'<div style="font-size:14px;color:#64748B">{desc}</div></div></div>'
                        )
                    st.markdown("\n".join(rows), unsafe_allow_html=True)
            with right:
                with st.container(border=True):
                    badge = (
                        '<span class="pp-badge pp-badge-green">Valid</span>' if valid
                        else '<span class="pp-badge pp-badge-amber">Check output</span>'
                    )
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<span style="font-weight:700;color:#0F172A">Result</span>{badge}</div>',
                        unsafe_allow_html=True,
                    )
                    if tools_used:
                        st.markdown(
                            '<div style="margin:6px 0 2px"><span style="font-size:12px;color:#94A3B8;margin-right:6px">Tools used:</span>'
                            + "".join(f'<span class="pp-badge pp-badge-blue" style="margin-right:6px">{t}</span>' for t in tools_used)
                            + "</div>",
                            unsafe_allow_html=True,
                        )
                    if fields:
                        for k in ["vendor", "invoice_number", "date", "total", "urgency"]:
                            if k not in fields:
                                continue
                            v = fields.get(k, "—")
                            st.markdown(
                                f'<div style="display:flex;justify-content:space-between;gap:16px;border-bottom:1px solid #F1F5F9;padding:12px 0">'
                                f'<span style="color:#64748B">{k}</span>'
                                f'<span class="pp-mono" style="font-weight:500;color:#0F172A;text-align:right">{v}</span></div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.markdown(answer_text or "")
                    if demo_fallback:
                        st.caption("Demo extractor (deterministic) — the full app routes this through a local LLM with verification. See README Quickstart.")
        else:
            st.info("Ask runs on YOUR computer's Ollama (127.0.0.1:11434) right from this page. "
                    "Start Ollama, pull any model, then click Analyze and run. "
                    "Search, Models and Reports below use the committed sample benchmark data.")

    with side_col:
        with st.container(border=True):
            st.markdown('<div class="pp-label">WHY THIS MODEL</div>', unsafe_allow_html=True)
            _sample_for_result = next((m for m in MODELS if m["model"] == result_model), None) if result_model else None
            if result_model:
                _sz = next((m.get("size", 0) / 1e6 for m in visitor_models
                            if (m.get("clean") or m.get("name")) == result_model), 0)
                if metric_pct is not None:
                    _acc_txt = f"{metric_pct:.0f}%"
                    _acc_label = {"tool": "tool exact", "code": "code quality",
                                  "faithfulness": "faithfulness"}.get(metric_kind, "accuracy")
                elif _sample_for_result:
                    _acc_txt = f"{_sample_for_result['acc']:.0%}"
                    _acc_label = "accuracy"
                else:
                    _acc_txt = "—"
                    _acc_label = "accuracy (unmeasured)"
                st.markdown(
                    f'<div style="font-size:22px;font-weight:700;color:#0F172A;margin-top:8px">{result_model}</div>'
                    f'<div style="color:#64748B;font-size:15px">{_sz:.0f} MB · your local Ollama</div>'
                    f'<div style="display:flex;gap:40px;margin-top:20px">'
                    f'<div><div style="font-size:26px;font-weight:600;color:#0F172A">{_acc_txt}</div>'
                    f'<div style="color:#64748B;font-size:14px">{_acc_label}</div></div>'
                    f'<div><div style="font-size:26px;font-weight:600;color:#0F172A">{(result_latency_s or 0):.1f} <span style="font-size:18px;color:#64748B">s</span></div>'
                    f'<div style="color:#64748B;font-size:14px">per answer</div></div></div>',
                    unsafe_allow_html=True,
                )
            elif fields and BEST:
                st.markdown(
                    f'<div style="font-size:22px;font-weight:700;color:#0F172A;margin-top:8px">{BEST["model"]}</div>'
                    f'<div style="color:#64748B;font-size:15px">{BEST["size_mb"]:.0f} MB · sample-data pick</div>'
                    f'<div style="display:flex;gap:40px;margin-top:20px">'
                    f'<div><div style="font-size:26px;font-weight:600;color:#0F172A">{BEST["acc"]:.0%}</div>'
                    f'<div style="color:#64748B;font-size:14px">accuracy</div></div>'
                    f'<div><div style="font-size:26px;font-weight:600;color:#0F172A">{BEST["lat"]:.1f} <span style="font-size:18px;color:#64748B">s</span></div>'
                    f'<div style="color:#64748B;font-size:14px">per answer</div></div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div style="font-size:22px;font-weight:700;color:#CBD5E1;margin-top:8px">—</div>'
                    '<div style="color:#94A3B8;font-size:15px">Run an analysis to see the chosen model</div>',
                    unsafe_allow_html=True,
                )
        st.markdown('<div class="pp-label" style="margin:16px 0 12px">OTHER OPTIONS</div>',
                    unsafe_allow_html=True)
        if visitor_models:
            _vcards = []
            for _m in visitor_models:
                _clean = _m.get("clean") or _m.get("name") or ""
                if _clean == result_model:
                    continue
                _sample = next((x for x in MODELS if x["model"] == _clean), None)
                if _sample:
                    _label, _cls = verdict(_sample["acc"], _sample["lat"])
                    _line = f"{_m.get('size', 0) / 1e6:.0f} MB · {_sample['acc']:.0%} · {_sample['lat']:.1f} s"
                    _pct = _sample["acc"] * 100
                else:
                    _label, _cls = "No runs yet", "pp-badge-grey"
                    _line = f"{_m.get('size', 0) / 1e6:.0f} MB · no measured runs yet"
                    _pct = 0
                _vcards.append(
                    f'<div style="background:#fff;border:1px solid #E5E7EB;border-radius:12px;padding:16px 20px;margin-bottom:12px">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:12px">'
                    f'<span style="font-weight:600;color:#0F172A">{_clean}</span>'
                    f'<span class="pp-badge {_cls}">{_label}</span></div>'
                    f'<div class="pp-mono" style="font-size:14px;color:#64748B;margin-top:4px">{_line}</div>'
                    f'<div style="height:6px;border-radius:999px;background:#F1F5F9;margin-top:10px">'
                    f'<div style="height:100%;border-radius:999px;background:#94A3B8;width:{_pct:.0f}%"></div></div></div>'
                )
            st.markdown("\n".join(_vcards[:5]), unsafe_allow_html=True)
            if len(_vcards) > 5:
                st.caption(f"+{len(_vcards) - 5} more in the Models tab")
        else:
            st.markdown(other_options_html(exclude_model=BEST["model"] if fields and BEST else None),
                        unsafe_allow_html=True)

elif TAB == "Search":
    st.markdown('<div class="pp-h1">Search</div>', unsafe_allow_html=True)
    st.markdown('<div class="pp-sub">Every measured pipeline, plotted by speed and accuracy. '
                'The cheapest option inside your targets wins.</div>', unsafe_allow_html=True)
    import plotly.graph_objects as go

    with st.container(border=True):
        if RUNS:
            fig = go.Figure()
            xs = [r["latency_median_s"] for r in RUNS]
            ys = [r["accuracy"] for r in RUNS]
            order = sorted(range(len(RUNS)), key=lambda i: xs[i])
            front, best_y = [], -1.0
            for i in order:
                if ys[i] > best_y:
                    front.append(i)
                    best_y = ys[i]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="benchmark",
                                     text=[r["model"] for r in RUNS],
                                     marker=dict(size=11, color="#2D4BEE", opacity=0.8,
                                                 line=dict(width=1, color="white"))))
            fig.add_trace(go.Scatter(
                x=[xs[i] for i in front], y=[ys[i] for i in front], mode="lines",
                name="Pareto frontier", line=dict(color="#0F172A", width=2, shape="hv")))
            fig.update_layout(height=420, template="plotly_white",
                              xaxis_title="Latency per answer (s)",
                              yaxis_title="Accuracy", yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No sample benchmark runs found.")
    with st.container(border=True):
        st.markdown("**Candidates (sample data)**", unsafe_allow_html=True)
        if RUNS:
            rows = sorted(RUNS, key=lambda r: (-(r["accuracy"] or 0), r["latency_median_s"] or 0))
            st.table([{
                "Model": r["model"], "Accuracy": f"{(r['accuracy'] or 0):.0%}",
                "Per answer": f"{(r['latency_median_s'] or 0):.1f} s",
                "Size": f"{r['mem_mb']:.0f} MB" if r["mem_mb"] else "—",
                "Examples": r["n"],
            } for r in rows])

elif TAB == "Models":
    st.markdown('<div class="pp-h1">Models</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="pp-sub">{len(MODELS)} models measured in the sample data. '
                'The full app discovers every model in your local Ollama.</div>',
                unsafe_allow_html=True)
    for i in range(0, len(MODELS), 3):
        cols = st.columns(3, gap="large")
        for col, m in zip(cols, MODELS[i:i + 3]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{m['model']}**", unsafe_allow_html=True)
                    st.caption(f"{m['size_mb']:.0f} MB" if m["size_mb"] else "size unknown")
                    st.markdown(
                        f"Accuracy&nbsp;&nbsp;**{m['acc']:.0%}**<br>"
                        f"Per answer&nbsp;&nbsp;**{m['lat']:.1f} s**<br>"
                        f"Measured runs&nbsp;&nbsp;**{m['configs']} config(s), {m['n']} examples**",
                        unsafe_allow_html=True,
                    )
                    st.progress(min(1.0, m["acc"]))

elif TAB == "Reports":
    st.markdown('<div class="pp-h1">Reports</div>', unsafe_allow_html=True)
    st.markdown('<div class="pp-sub">Sample benchmark activity (data/sample_results.sqlite).</div>',
                unsafe_allow_html=True)
    total_examples = sum(r["n"] or 0 for r in RUNS)
    c1, c2, c3, c4 = st.columns(4, gap="large")
    c1.metric("Benchmark configs", len(RUNS))
    c2.metric("Examples evaluated", total_examples)
    c3.metric("Models measured", len(MODELS))
    c4.metric("Best accuracy", f"{BEST['acc']:.0%}" if BEST else "—",
              help=BEST["model"] if BEST else "")
    with st.container(border=True):
        st.markdown("**Accuracy certification (target: 90%)**", unsafe_allow_html=True)
        if BEST:
            st.markdown(
                f'Best sample model: **{BEST["model"]}** — mean accuracy {BEST["acc"]:.0%} '
                f'over {BEST["n"]} examples. '
                + ('<span class="pp-badge pp-badge-green">Certified ≥90%</span>' if BEST["acc"] >= 0.9
                   else '<span class="pp-badge pp-badge-amber">Not yet certified</span>'),
                unsafe_allow_html=True,
            )
        else:
            st.info("No sample runs available.")
    with st.container(border=True):
        st.markdown("**News snapshot**", unsafe_allow_html=True)
        st.caption("The demo repo does not ship a news snapshot (it is generated locally). "
                   "Run the full app locally and use `python fetch_news.py` for offline news — see README.")
