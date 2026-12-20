"""M6: live Pareto dashboard.  Run:  python -m streamlit run dashboard.py
Start a search in another terminal (python search.py ...) and watch candidates appear."""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pp import dashdata as dd
from pp.spec import load_spec
from pp.data import load_jsonl, split

st.set_page_config(page_title="ParetoPilot", layout="wide")
st.title("ParetoPilot: cost vs accuracy")
st.caption("Local models only. Every point is one pipeline configuration evaluated on your labeled examples.")

with st.sidebar:
    st.header("Data")
    _default_db = "data/sample_results.sqlite" if (
        not pathlib.Path("results/results.sqlite").exists()
        and pathlib.Path("data/sample_results.sqlite").exists()
    ) else "results/results.sqlite"
    db = st.text_input("Results database", _default_db)
    spec_path = st.text_input("Task spec", "tasks/invoice.yaml")
    spec = load_spec(spec_path)
    searches = dd.list_searches(db, spec.name)
    sid = st.selectbox("Search run", [s["search_id"] for s in searches],
                       format_func=lambda i: f"{i} ({next(s['n'] for s in searches if s['search_id'] == i)} candidates)") if searches else None
    inc_bench = st.checkbox("Include benchmark runs (M2)", True)
    inc_casc = st.checkbox("Include cascades (M5)", True)
    show_pruned = st.checkbox("Show stage-1-only candidates", False)
    max_gen = st.number_input("Show up to generation", 0, 99, 99)
    st.header("Constraints")
    min_acc = st.slider("Minimum accuracy", 0.0, 1.0, float(spec.min_accuracy), 0.01)
    max_lat = st.slider("Maximum latency (s)", 1.0, 60.0, 60.0, 0.5)
    max_mem = st.slider("Maximum memory (MB)", 200, 20000, 20000, 100)
    xaxis = st.radio("Cost axis", ["latency", "mem_mb"], format_func=lambda k: {"latency": "Latency (s)", "mem_mb": "Memory (MB)"}[k])
    st.header("Refresh")
    live = st.toggle("Live refresh", True)
    every = st.slider("Seconds", 1, 10, 2)

@st.cache_data
def train_split(path):
    s = load_spec(path)
    return split(load_jsonl(s.data), s.split, s.seed)["train"]

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D"]
SYMBOL = {("search", "evolve"): "circle", ("search", "random"): "diamond",
          ("benchmark", "benchmark"): "square", ("cascade", "cascade"): "triangle-up"}

@st.fragment(run_every=(every if live else None))
def render():
    pts = []
    if sid is not None: pts += dd.load_candidates(db, sid)
    if inc_bench: pts += dd.load_benchmarks(db, spec.name)
    if inc_casc: pts += dd.load_cascade()
    pts = [p for p in pts if p["gen"] <= max_gen and (show_pruned or not p["pruned"])
           and (xaxis == "latency" or p["mem_mb"] is not None)]
    if not pts:
        st.info("Waiting for results. Run `python search.py` (or `benchmark.py`) in another terminal.")
        return
    xk = "latency" if xaxis == "latency" else "mem_mb"
    models = sorted({p["config"].get("model", "cascade") for p in pts})
    color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
    fr = dd.frontier(pts, xk)
    win = dd.winner(pts, min_acc, max_lat, max_mem)

    fig = go.Figure()
    xmax = max(p[xk] for p in pts) * 1.08
    if xaxis == "latency":
        fig.add_shape(type="rect", x0=0, x1=min(max_lat, xmax), y0=min_acc, y1=1.03,
                      fillcolor="rgba(84,162,75,0.10)", line=dict(width=0), layer="below")
    groups = {}
    for i, p in enumerate(pts): groups.setdefault((p["kind"], p["method"]), []).append(i)
    for (kind, method), idx in groups.items():
        sub = [pts[i] for i in idx]
        fig.add_trace(go.Scatter(
            x=[p[xk] for p in sub], y=[p["accuracy"] for p in sub], mode="markers", name=f"{kind}: {method}",
            marker=dict(size=11, symbol=SYMBOL.get((kind, method), "circle"),
                        color=[color[p["config"].get("model", "cascade")] for p in sub],
                        opacity=[0.95 if dd.feasible(p, min_acc, max_lat, max_mem) else 0.28 for p in sub],
                        line=dict(width=1, color="white")),
            text=[p["label"] for p in sub], hovertemplate="%{text}<br>accuracy %{y:.0%}<br>cost %{x:.2f}<extra></extra>"))
    fs = sorted((pts[i] for i in fr), key=lambda p: p[xk])
    fig.add_trace(go.Scatter(x=[p[xk] for p in fs], y=[p["accuracy"] for p in fs], mode="lines", name="Pareto frontier",
                             line=dict(color="#222", width=2, shape="hv"), hoverinfo="skip"))
    if win and win[xk] is not None:
        fig.add_trace(go.Scatter(x=[win[xk]], y=[win["accuracy"]], mode="markers", name="winner",
                                 marker=dict(size=22, symbol="star", color="gold", line=dict(width=1.5, color="#222")),
                                 text=[win["label"]], hovertemplate="WINNER %{text}<extra></extra>"))
    fig.add_annotation(x=0, y=1.0, xref="x", yref="y", text="ideal corner", showarrow=False,
                       xanchor="left", yanchor="bottom", font=dict(color="#888"))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(tickformat=".0%", range=[0, 1.05], title="Accuracy"),
                      xaxis=dict(title="Latency (s)" if xaxis == "latency" else "Memory (MB)", range=[0, xmax]),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{len(pts)} candidates shown. Green area = feasible region. Faded points violate a constraint.")

    base = dd.baseline_point(pts)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Baseline")
        if base: st.metric(base["label"], f"{base['accuracy']:.0%}", f"{base['latency']:.2f}s", delta_color="off")
        else: st.write("No 0-shot point yet.")
    with c2:
        st.subheader("Winner")
        if win: st.metric(win["label"], f"{win['accuracy']:.0%}", f"{win['latency']:.2f}s", delta_color="off")
        else: st.warning("No candidate meets the constraints yet.")
    with c3:
        st.subheader("Change")
        if base and win:
            d = dd.compare(base, win)
            st.metric("Accuracy", f"{d['acc_delta']:+.0%}")
            if d["speedup"]: st.metric("Speed", f"{d['speedup']:.2f}x", f"{d['latency_saving']:+.0%} latency", delta_color="off")

    if win:
        st.download_button("Export winner config (JSON)", json.dumps(
            {"config": win["config"], "accuracy": win["accuracy"], "latency_s": win["latency"],
             "constraints": {"min_accuracy": min_acc, "max_latency_s": max_lat, "max_memory_mb": max_mem}}, indent=2),
            file_name="winner.json", mime="application/json")

    with st.expander("All candidates"):
        df = pd.DataFrame([{"label": p["label"], "kind": p["kind"], "method": p["method"], "gen": p["gen"],
                            "accuracy": p["accuracy"], "latency_s": p["latency"], "memory_mb": p["mem_mb"],
                            "on_frontier": i in fr} for i, p in enumerate(pts)])
        st.dataframe(df.sort_values(["accuracy", "latency_s"], ascending=[False, True]), use_container_width=True)

    with st.expander("Prompt inspector"):
        single = [p for p in pts if "model" in p["config"]]
        if single:
            pick = st.selectbox("Candidate", [p["label"] for p in single], key="inspect")
            p = next(p for p in single if p["label"] == pick)
            train = train_split(spec_path)
            msgs = dd.prompt_preview(p["config"], spec, train, "<your input text here>")
            st.markdown("**System prompt**"); st.code(msgs[0]["content"])
            st.write(f"{(len(msgs) - 2) // 2} few-shot examples, then the input.")

render()
