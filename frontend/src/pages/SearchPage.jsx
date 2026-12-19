import { useMemo, useState } from 'react';
import { fmtPct, fmtSec } from '../lib/helpers';

const W = 720;
const H = 380;
const PAD = { l: 56, r: 16, t: 16, b: 44 };

export function SearchPage({ registryRows }) {
  const tasks = useMemo(
    () => [...new Set(registryRows.map((r) => r.task).filter(Boolean))],
    [registryRows]
  );
  const [task, setTask] = useState('invoice_extraction');
  const [minAcc, setMinAcc] = useState(0.9);
  const [maxSec, setMaxSec] = useState(10);

  const points = useMemo(
    () => registryRows.filter((r) => r.task === task && r.acc != null && r.latMean != null),
    [registryRows, task]
  );

  const winner = useMemo(() => {
    const feasible = points
      .filter((p) => p.acc >= minAcc && p.latMean <= maxSec)
      .sort((a, b) => a.latMean - b.latMean);
    return feasible[0] || null;
  }, [points, minAcc, maxSec]);

  const frontier = useMemo(() => {
    const sorted = [...points].sort((a, b) => a.latMean - b.latMean || b.acc - a.acc);
    const out = [];
    let best = -Infinity;
    for (const p of sorted) {
      if (p.acc > best) { out.push(p); best = p.acc; }
    }
    return out;
  }, [points]);

  const xMax = Math.max(1, ...points.map((p) => p.latMean)) * 1.15;
  const x = (v) => PAD.l + (v / xMax) * (W - PAD.l - PAD.r);
  const y = (v) => H - PAD.b - v * (H - PAD.t - PAD.b);

  return (
    <div className="min-w-0">
      <h1 className="text-[34px] font-extrabold tracking-tight text-slate-900">Search</h1>
      <p className="mt-1 text-[17px] text-slate-500">
        Every registered pipeline, plotted by speed and accuracy. The cheapest option inside your targets wins.
      </p>

      <div className="card mt-6 flex flex-wrap items-end gap-4 px-5 py-4">
        <div className="w-full sm:w-[220px]">
          <label className="field-label" htmlFor="search-task">Task</label>
          <select id="search-task" className="select" value={task} onChange={(e) => setTask(e.target.value)}>
            {tasks.length === 0 && <option value={task}>{task}</option>}
            {tasks.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>
        <div className="w-full sm:w-[200px]">
          <label className="field-label" htmlFor="search-acc">Accuracy at least</label>
          <select id="search-acc" className="select" value={minAcc} onChange={(e) => setMinAcc(Number(e.target.value))}>
            {[0.5, 0.7, 0.8, 0.9, 0.95, 0.99].map((v) => <option key={v} value={v}>{Math.round(v * 100)}%</option>)}
          </select>
        </div>
        <div className="w-full sm:w-[200px]">
          <label className="field-label" htmlFor="search-lat">Answer within</label>
          <select id="search-lat" className="select" value={maxSec} onChange={(e) => setMaxSec(Number(e.target.value))}>
            {[5, 10, 30, 60].map((v) => <option key={v} value={v}>{v} s</option>)}
          </select>
        </div>
        {winner ? (
          <div className="ml-auto rounded-lg bg-emerald-50 px-4 py-2.5 text-sm text-emerald-800">
            <span className="font-semibold">Winner:</span> <span className="font-mono">{winner.model}</span>
            <span className="text-emerald-600"> · {fmtPct(winner.acc)} · {fmtSec(winner.latMean)}</span>
          </div>
        ) : (
          <div className="ml-auto rounded-lg bg-amber-50 px-4 py-2.5 text-sm text-amber-800">No candidate meets these targets yet</div>
        )}
      </div>

      <div className="card mt-6 overflow-x-auto px-5 py-4">
        {points.length === 0 ? (
          <p className="py-10 text-center text-sm text-slate-400">
            No measured candidates for this task yet. Run a benchmark (<span className="font-mono">python benchmark.py</span>) to populate results.
          </p>
        ) : (
          <svg viewBox={`0 0 ${W} ${H}`} className="min-w-[560px] w-full" role="img" aria-label="Accuracy versus latency scatter plot">
            <rect x={x(0)} y={y(1)} width={x(Math.min(maxSec, xMax)) - x(0)} height={y(minAcc) - y(1)} fill="#059669" opacity="0.07" />
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} stroke="#E5E7EB" strokeWidth="1" />
                <text x={PAD.l - 8} y={y(v) + 4} textAnchor="end" fontSize="11" fill="#94A3B8">{Math.round(v * 100)}%</text>
              </g>
            ))}
            {[0, 0.5, 1].map((f) => (
              <text key={f} x={x(xMax * f * 0.87)} y={H - 18} textAnchor="middle" fontSize="11" fill="#94A3B8">
                {(xMax * f * 0.87).toFixed(0)}s
              </text>
            ))}
            <text x={PAD.l + 4} y={y(1) - 4} fontSize="11" fill="#94A3B8">ideal corner</text>
            <text x={(W + PAD.l) / 2} y={H - 2} textAnchor="middle" fontSize="12" fill="#64748B">Latency per answer (s)</text>
            <polyline
              points={frontier.map((p) => `${x(p.latMean)},${y(p.acc)}`).join(' ')}
              fill="none" stroke="#0F172A" strokeWidth="2"
            />
            {points.map((p) => {
              const feasible = p.acc >= minAcc && p.latMean <= maxSec;
              const isWinner = winner && p.model === winner.model && p.latMean === winner.latMean;
              const nearRight = x(p.latMean) > W - 240;
              return (
                <g key={`${p.model}-${p.task}`}>
                  <circle cx={x(p.latMean)} cy={y(p.acc)} r={isWinner ? 9 : 6} fill={isWinner ? '#F59E0B' : '#2D4BEE'} opacity={feasible ? 0.95 : 0.55} stroke="white" strokeWidth="1.5">
                    <title>{`${p.model}\naccuracy ${fmtPct(p.acc)} · ${fmtSec(p.latMean)}`}</title>
                  </circle>
                  <text
                    x={nearRight ? x(p.latMean) - 10 : x(p.latMean) + 10}
                    y={y(p.acc) + 4}
                    textAnchor={nearRight ? 'end' : 'start'}
                    fontSize="11"
                    fill="#475569"
                  >
                    {p.model}
                  </text>
                </g>
              );
            })}
          </svg>
        )}
        <p className="mt-2 text-sm text-slate-400">Green area = inside your targets. Dark line = Pareto frontier. Gold point = winner.</p>
      </div>

      <div className="card mt-6 overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-sm">
          <thead>
            <tr className="border-b border-line text-xs uppercase tracking-wider text-slate-500">
              <th className="px-5 py-3 font-semibold">Model</th>
              <th className="px-5 py-3 font-semibold">Accuracy</th>
              <th className="px-5 py-3 font-semibold">Per answer</th>
              <th className="px-5 py-3 font-semibold">Size</th>
              <th className="px-5 py-3 font-semibold">Runs</th>
              <th className="px-5 py-3 font-semibold">Status</th>
            </tr>
          </thead>
          <tbody>
            {[...points].sort((a, b) => b.acc - a.acc || a.latMean - b.latMean).map((p) => {
              const feasible = p.acc >= minAcc && p.latMean <= maxSec;
              return (
                <tr key={`${p.model}-${p.task}`} className="border-b border-slate-100 last:border-b-0">
                  <td className="px-5 py-3 font-mono text-slate-800">{p.model}</td>
                  <td className="px-5 py-3 font-mono text-slate-600">{fmtPct(p.acc)}</td>
                  <td className="px-5 py-3 font-mono text-slate-600">{fmtSec(p.latMean)}</td>
                  <td className="px-5 py-3 font-mono text-slate-600">{p.sizeMb ? `${Math.round(p.sizeMb)} MB` : '—'}</td>
                  <td className="px-5 py-3 font-mono text-slate-600">{p.n}</td>
                  <td className="px-5 py-3">
                    <span className={`badge ${feasible ? 'bg-emerald-50 text-emerald-700' : 'bg-slate-100 text-slate-500'}`}>
                      {feasible ? 'Meets targets' : 'Outside targets'}
                    </span>
                  </td>
                </tr>
              );
            })}
            {points.length === 0 && (
              <tr><td colSpan={6} className="px-5 py-6 text-center text-slate-400">No candidates measured for this task yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
