import { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../lib/api';
import { fmtPct, fmtSec, loadRuns } from '../lib/helpers';

function StatCard({ label, value, sub }) {
  return (
    <div className="card px-5 py-4">
      <div className="text-[13px] font-semibold tracking-wide text-slate-500">{label}</div>
      <div className="mt-1.5 text-[26px] font-semibold leading-none text-slate-900">{value}</div>
      {sub && <div className="mt-1.5 text-sm text-slate-400">{sub}</div>}
    </div>
  );
}

export function ReportsPage({ registryRows = [] }) {
  const [metrics, setMetrics] = useState(null);
  const [error, setError] = useState('');
  const [runs] = useState(loadRuns);
  const [news, setNews] = useState(null);

  useEffect(() => {
    api.newsStatus().then(setNews).catch(() => setNews(null));
  }, []);

  // Best measured model per task vs the 90% certification target (lower bound).
  const certRows = useMemo(() => {
    const byTask = new Map();
    for (const r of registryRows) {
      if (!r.task || !r.n) continue;
      const cur = byTask.get(r.task);
      if (!cur || (r.accLower ?? 0) > (cur.accLower ?? 0)) byTask.set(r.task, r);
    }
    return [...byTask.values()].sort((a, b) => (b.accLower ?? 0) - (a.accLower ?? 0));
  }, [registryRows]);

  const load = useCallback(async () => {
    try {
      setMetrics(await api.metrics());
      setError('');
    } catch (e) {
      setError(e.message);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  const download = () => {
    const blob = new Blob([JSON.stringify({ metrics, runs }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'paretopilot-report.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-w-0">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[34px] font-extrabold tracking-tight text-slate-900">Reports</h1>
          <p className="mt-1 text-[17px] text-slate-500">Routing activity since the API server started.</p>
        </div>
        <div className="mt-2 flex gap-3">
          <button type="button" className="btn-outline" onClick={load}>Refresh</button>
          <button type="button" className="btn-outline" onClick={download} disabled={!metrics}>Export JSON</button>
        </div>
      </div>

      {error ? (
        <div className="mt-6 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">{error}</div>
      ) : !metrics ? (
        <p className="mt-6 text-sm text-slate-400">Loading metrics…</p>
      ) : (
        <>
          <div className="mt-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard label="DECISIONS" value={metrics.decisions_total ?? 0} sub="questions routed" />
            <StatCard label="EXPLORATIONS" value={metrics.explorations_total ?? 0} sub="bandit tried a non-cheapest model" />
            <StatCard label="FALLBACKS" value={metrics.fallbacks_total ?? 0} sub="no model met the targets" />
            <StatCard label="ERRORS" value={metrics.errors_total ?? 0} sub={`${metrics.retries_total ?? 0} retries`} />
            <StatCard label="P50 PER ANSWER" value={fmtSec(metrics.latency_p50_s)} />
            <StatCard label="P95 PER ANSWER" value={fmtSec(metrics.latency_p95_s)} />
            <StatCard label="P99 PER ANSWER" value={fmtSec(metrics.latency_p99_s)} />
            <StatCard label="SPECULATIVE RUNS" value={metrics.speculative_executions_total ?? 0} sub={`${metrics.speculative_early_returns_total ?? 0} early returns`} />
          </div>

          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            <div className="card px-6 py-5">
              <h2 className="text-[17px] font-bold text-slate-900">Decisions by model</h2>
              <div className="mt-4 space-y-3">
                {Object.entries(metrics.decisions_by_model || {}).length === 0 && <p className="text-sm text-slate-400">No decisions yet — ask a question first.</p>}
                {Object.entries(metrics.decisions_by_model || {}).sort((a, b) => b[1] - a[1]).map(([model, n]) => (
                  <div key={model} className="flex items-baseline justify-between gap-4">
                    <span className="break-all font-mono text-sm text-slate-700">{model}</span>
                    <span className="font-mono text-sm font-medium text-slate-900">{n}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="card px-6 py-5">
              <h2 className="text-[17px] font-bold text-slate-900">Decisions by task</h2>
              <div className="mt-4 space-y-3">
                {Object.entries(metrics.decisions_by_task || {}).length === 0 && <p className="text-sm text-slate-400">No decisions yet — ask a question first.</p>}
                {Object.entries(metrics.decisions_by_task || {}).sort((a, b) => b[1] - a[1]).map(([task, n]) => (
                  <div key={task} className="flex items-baseline justify-between gap-4">
                    <span className="text-sm text-slate-700">{task}</span>
                    <span className="font-mono text-sm font-medium text-slate-900">{n}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <div className="card px-6 py-5">
          <h2 className="text-[17px] font-bold text-slate-900">Accuracy certification (target: 90%)</h2>
          <p className="mt-1 text-sm text-slate-400">Best measured model per task. Certified means its 90% confidence lower bound meets the target.</p>
          <div className="mt-4 space-y-3">
            {certRows.length === 0 && <p className="text-sm text-slate-400">No measured runs yet — benchmark your models or ask questions to accumulate evidence.</p>}
            {certRows.map((r) => {
              const certified = (r.accLower ?? 0) >= 0.9;
              return (
                <div key={r.task} className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 last:border-b-0 last:pb-0">
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-slate-800">{r.task}</div>
                    <div className="break-all font-mono text-xs text-slate-500">{r.model}</div>
                  </div>
                  <div className="text-right text-sm">
                    <div className="font-mono text-slate-700">mean {fmtPct(r.acc)} · lower {fmtPct(r.accLower)} · {r.n} runs</div>
                    <span className={`badge mt-1 ${certified ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                      {certified ? 'Certified ≥90%' : 'Not yet certified'}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card px-6 py-5">
          <h2 className="text-[17px] font-bold text-slate-900">News snapshot</h2>
          <p className="mt-1 text-sm text-slate-400">Headlines saved locally for offline news answers. Refresh while online:</p>
          <p className="mt-2 font-mono text-sm text-slate-600">python fetch_news.py</p>
          <div className="mt-4">
            {!news || !news.available ? (
              <span className="badge bg-slate-100 text-slate-500">No snapshot saved yet</span>
            ) : (
              <div className="space-y-2 text-sm">
                <div className="flex items-center justify-between">
                  <span className="text-slate-500">Fetched</span>
                  <span className="font-mono text-slate-700">{news.fetched_at || '—'}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-500">Age / headlines</span>
                  <span className="font-mono text-slate-700">{news.age_hours != null ? `${news.age_hours} h` : '—'} · {news.count}</span>
                </div>
                <span className={`badge ${news.stale ? 'bg-amber-50 text-amber-700' : 'bg-emerald-50 text-emerald-700'}`}>
                  {news.stale ? 'Stale (>24h) — refresh advised' : 'Fresh (<24h)'}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="card mt-6 overflow-x-auto">
        <div className="px-6 pt-5"><h2 className="text-[17px] font-bold text-slate-900">Recent runs on this device</h2></div>
        <table className="mt-3 w-full min-w-[680px] text-left text-sm">
          <thead>
            <tr className="border-b border-line text-xs uppercase tracking-wider text-slate-500">
              <th className="px-6 py-3 font-semibold">Time</th>
              <th className="px-6 py-3 font-semibold">Model</th>
              <th className="px-6 py-3 font-semibold">Task</th>
              <th className="px-6 py-3 font-semibold">Est. accuracy</th>
              <th className="px-6 py-3 font-semibold">Per answer</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r, i) => (
              <tr key={i} className="border-b border-slate-100 last:border-b-0">
                <td className="px-6 py-3 font-mono text-xs text-slate-500">{new Date(r.at).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</td>
                <td className="px-6 py-3 font-mono text-slate-800">{r.model || '—'}</td>
                <td className="px-6 py-3 text-slate-600">{r.task || '—'}</td>
                <td className="px-6 py-3 font-mono text-slate-600">{fmtPct(r.accuracy)}</td>
                <td className="px-6 py-3 font-mono text-slate-600">{fmtSec(r.latency)}</td>
              </tr>
            ))}
            {runs.length === 0 && (
              <tr><td colSpan={5} className="px-6 py-6 text-center text-slate-400">No runs yet on this device. Send a question from the Ask tab.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
