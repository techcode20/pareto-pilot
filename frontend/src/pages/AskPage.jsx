import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../lib/api';
import { fmtPct, fmtSec, modelMeta, optionVerdict, saveRun, statsFor } from '../lib/helpers';

const EXAMPLE_INPUT = `Bluewave Logistics
Invoice No: INV-4821
Date: 8 Aug 2025
Total Due: INR 951.83`;

const FIELD_ORDER = ['vendor', 'invoice_number', 'date', 'total'];

const prettyTask = (t) =>
  ({ invoice_extraction: 'Invoice extraction', ticket_urgency: 'Ticket urgency', short_qa: 'Short QA', general: 'General' }[t] || t || '—');

function orderedFields(prediction) {
  if (!prediction || typeof prediction !== 'object') return [];
  const keys = Object.keys(prediction);
  const ordered = [...FIELD_ORDER.filter((f) => keys.includes(f)), ...keys.filter((k) => !FIELD_ORDER.includes(k))];
  return ordered.map((k) => [k, prediction[k]]);
}

const FIELD_PATTERNS = {
  date: /^\d{4}-\d{2}-\d{2}$/,
  total: /^\d+(\.\d{1,2})?$/,
  urgency: /^(low|medium|high|critical)$/,
};

function checkOutput(prediction) {
  if (typeof prediction === 'string') return prediction.trim().length > 0;
  if (!prediction || typeof prediction !== 'object') return false;
  const entries = Object.entries(prediction);
  if (entries.length === 0) return false;
  return entries.every(([k, v]) => {
    if (v === null || v === undefined || String(v).trim() === '') return false;
    const pat = FIELD_PATTERNS[k];
    return !pat || pat.test(String(v).trim());
  });
}

/** Fields shown as placeholders before a run, per selected task. */
const TASK_FIELDS = {
  invoice_extraction: FIELD_ORDER,
  short_qa: ['answer'],
  ticket_urgency: ['urgency'],
  general: ['answer'],
};

function StepIcon({ state }) {
  if (state === 'done')
    return (
      <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border-2 border-emerald-600 bg-white">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#059669" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
          <polyline points="20 6 9 17 4 12" />
        </svg>
      </span>
    );
  if (state === 'active')
    return (
      <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border-2 border-brand bg-white">
        <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-brand" />
      </span>
    );
  return <span className="h-6 w-6 shrink-0 rounded-full border-2 border-slate-300 bg-white" />;
}

export function AskPage({ registryRows, refreshRegistry }) {
  const [input, setInput] = useState(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get('q') || (params.has('example') ? EXAMPLE_INPUT : '');
  });
  const [task, setTask] = useState('auto');
  const [minAcc, setMinAcc] = useState(0.9);
  const [maxSec, setMaxSec] = useState(10);
  const [autoRun, setAutoRun] = useState(true);

  const [phase, setPhase] = useState('idle'); // idle | running | done | error
  const [activeStep, setActiveStep] = useState(-1);
  const [stepTimes, setStepTimes] = useState([null, null, null, null]);
  const [elapsed, setElapsed] = useState(0);
  const [data, setData] = useState(null); // { decision, result }
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const [liveAnswer, setLiveAnswer] = useState('');

  const timers = useRef([]);
  const hasRun = useRef(false);

  const clearTimers = () => { timers.current.forEach(clearTimeout); timers.current = []; };

  const run = useCallback(async (forceModel) => {
    const prompt = input.trim();
    if (!prompt || phase === 'running') return;
    clearTimers();
    setError('');
    setCopied(false);
    setLiveAnswer('');
    setPhase('running');
    setActiveStep(0);
    setStepTimes([null, null, null, null]);
    const t0 = performance.now();
    const mark = (idx) => {
      setStepTimes((prev) => {
        const next = [...prev];
        next[idx] = Math.max(0, (performance.now() - t0) / 1000);
        return next;
      });
    };
    // Visual progress while the single /route call runs server-side.
    timers.current.push(setTimeout(() => { mark(0); setActiveStep(1); }, 250));
    timers.current.push(setTimeout(() => { mark(1); setActiveStep(2); }, 500));
    const ticker = setInterval(() => setElapsed((performance.now() - t0) / 1000), 100);
    timers.current.push({ ticker }); // cleared below via clearInterval guard

    try {
      const payload = {
        prompt,
        min_accuracy: minAcc,
        max_latency_s: maxSec,
        ...(task !== 'auto' ? { task } : {}),
        ...(forceModel ? { force_model: forceModel } : {}),
      };
      // Stream tokens live when available; fall back to buffered /route.
      let res = null;
      try {
        res = await api.routeStream(payload, {
          onDecision: (evt) => {
            mark(1); setActiveStep(2);
            if (evt?.decision) setData({ decision: evt.decision, result: undefined });
          },
          onToken: (t) => setLiveAnswer((prev) => prev + t),
          onReset: () => setLiveAnswer(''),
        });
      } catch { res = null; }
      if (!res) res = await api.route(payload);
      clearInterval(ticker);
      clearTimers();
      const wall = (performance.now() - t0) / 1000;
      const latency = res.result?.latency_s ?? wall;
      // Server model time = latency_s; everything before it (classification,
      // routing) is wall - latency. Choice + output check are instantaneous.
      setStepTimes([Math.max(0, wall - latency), 0, latency, 0]);
      setElapsed(wall);
      setActiveStep(3);
      setData(res);
      setPhase('done');
      hasRun.current = true;
      saveRun({
        at: new Date().toISOString(),
        prompt: prompt.slice(0, 200),
        model: res.decision?.model,
        task: res.decision?.task_category,
        accuracy: res.decision?.estimated_accuracy,
        latency: res.result?.latency_s,
        prediction: res.result?.prediction,
      });
      refreshRegistry?.();
    } catch (e) {
      clearInterval(ticker);
      clearTimers();
      setPhase('error');
      setActiveStep(-1);
      setError(e.message || 'Something went wrong while running your input.');
    }
  }, [input, minAcc, maxSec, task, phase, refreshRegistry]);

  // "Run automatically": re-run when targets change after a first run.
  const firstRender = useRef(true);
  useEffect(() => {
    if (firstRender.current) { firstRender.current = false; return; }
    if (autoRun && hasRun.current && phase !== 'running') {
      const id = setTimeout(() => run(), 600);
      return () => clearTimeout(id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [minAcc, maxSec, task]);

  // Optional demo: ?example=1 auto-runs the prefilled invoice on load.
  useEffect(() => {
    if (new URLSearchParams(window.location.search).has('example')) run();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => () => clearTimers(), []);

  const decision = data?.decision;
  const result = data?.result;
  const prediction = result?.prediction;
  const valid = phase === 'done'
    ? checkOutput(prediction)
      && (result?.quality_kind !== 'code' || (result?.accuracy ?? 0) >= 0.5)
    : false;

  const chosenProfile = useMemo(
    () => registryRows.find((r) => r.model === decision?.model) || null,
    [registryRows, decision]
  );

  const otherOptions = useMemo(() => {
    const byModel = new Map();
    for (const row of registryRows) {
      if (decision && row.model === decision.model) continue;
      if (!byModel.has(row.model)) byModel.set(row.model, row);
    }
    const rank = { Fallback: 0, 'Too slow': 1, 'Below target': 2, 'No runs yet': 3 };
    return [...byModel.values()]
      .map((row) => {
        const s = statsFor(registryRows, row.model, decision?.task_category || 'invoice_extraction') || row;
        return { ...row, acc: s.acc, latMean: s.latMean, n: s.n, verdict: optionVerdict(s, minAcc, maxSec) };
      })
      .sort((a, b) => (rank[a.verdict.label] ?? 9) - (rank[b.verdict.label] ?? 9) || (b.acc || 0) - (a.acc || 0));
  }, [registryRows, decision, minAcc, maxSec]);

  const biggerModel = useMemo(() => {
    if (!decision) return null;
    // Prefer the strongest measured chat/summary models actually installed,
    // not merely the largest file (extraction-tuned variants can be bigger
    // yet worse at open-ended answers). Fall back to largest-by-size.
    const QUALITY_ORDER = [
      'hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0', 'qwen3-0.6b-q8-t02',
      'gemma3-1b-t02', 'gemma3:1b',
      'hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M', 'qwen3-0.6b-q4-t02',
      'gemma-strict-t02', 'gemma-strict',
    ];
    const installed = new Set(registryRows.map((r) => r.model));
    const preferred = QUALITY_ORDER.find((m) => m !== decision.model && installed.has(m));
    if (preferred) return preferred;
    const chosenSize = chosenProfile?.sizeMb || 0;
    return [...new Map(registryRows.map((r) => [r.model, r.sizeMb || 0]))]
      .filter(([name, size]) => name !== decision.model && size > chosenSize)
      .sort((a, b) => b[1] - a[1])[0]?.[0] || null;
  }, [registryRows, decision, chosenProfile]);

  const steps = [
    {
      title: 'Classified the input',
      desc: decision ? `${prettyTask(decision.task_category)}, complexity ${Number(decision.complexity_score || 0).toFixed(1)}` : 'Waiting for your input',
    },
    {
      title: 'Chose a model',
      desc: decision
        ? decision.task_category === 'general'
          ? 'Answered as a general question — no extraction task matched.'
          : decision.fallback
            ? 'No model met your targets — picked the closest available.'
            : `${decision.model}: the fastest option at or above ${fmtPct(minAcc)}`
        : '—',
    },
    {
      title: 'Ran it locally',
      desc: decision
        ? result?.cached
          ? 'Served from the local cache — no model call needed.'
          : result?.speculative
            ? 'The small model was confident, so no bigger model was needed.'
            : 'It ran on this computer — nothing left your machine.'
        : '—',
    },
    {
      title: 'Checked the output',
      desc: phase === 'done' ? (valid ? 'Every field present and correctly formatted' : 'Some fields look off — worth a second look') : '—',
    },
  ];

  const totalLabel =
    phase === 'running' ? `${elapsed.toFixed(1)} s total`
    : phase === 'done' ? `${fmtSec(Math.max(elapsed, result?.latency_s || 0))} total`
    : '';

  // General questions (and short_qa) come back as a single "answer" — render
  // it as prose, not as invoice key/value rows.
  const answerText =
    phase !== 'done' ? null
    : typeof prediction === 'string' ? prediction
    : prediction && typeof prediction === 'object' && Object.keys(prediction).length === 1 && 'answer' in prediction
      ? String(prediction.answer ?? '')
      : null;
  const placeholderFields = TASK_FIELDS[task] || FIELD_ORDER;

  const copyJson = async () => {
    try {
      const text = answerText !== null ? answerText : JSON.stringify(prediction ?? {}, null, 2);
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* clipboard unavailable */ }
  };

  const confidence = decision?.estimated_accuracy ?? 0;
  const unmeasured = (decision?.measured_runs ?? 0) === 0;
  // Chat tasks have no benchmark accuracy: show THIS run's measured
  // faithfulness (summaries) instead of the 50% Beta prior. Pure chat
  // (explain/write/ask) is unmeasured by definition -> "—", never a fake %.
  const isChatTask = !!decision && (decision.task_category === 'general' || decision.task_category === 'short_qa');
  const faithfulness = isChatTask ? (result?.accuracy ?? null) : null;
  const displayAcc = isChatTask ? faithfulness : (unmeasured ? null : confidence);
  const accLabel = isChatTask
    ? (faithfulness == null ? 'accuracy (unmeasured)'
       : (result?.quality_kind === 'code' ? 'code quality'
          : result?.quality_kind === 'tool' ? 'tool exact' : 'faithfulness'))
    : (unmeasured ? 'accuracy (unmeasured)' : 'accuracy');

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
      {/* ---------- Main column ---------- */}
      <div className="min-w-0">
        <h1 className="text-[34px] font-extrabold tracking-tight text-slate-900">Ask</h1>
        <p className="mt-1 text-[17px] leading-relaxed text-slate-500">
          Ask anything. ParetoPilot picks a local model and answers — paste an invoice or ticket and it structures or classifies it instead.
        </p>

        {/* Input card */}
        <div className="card mt-6 overflow-hidden focus-within:border-brand/40">
          <div className="px-5 pt-4 sm:px-6">
            <label htmlFor="ask-input" className="text-sm font-semibold tracking-wide text-slate-500">INPUT</label>
            <textarea
              id="ask-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              rows={4}
              spellCheck={false}
              placeholder="Ask anything — paste an invoice/ticket, ask to calculate, run code, search your files, or summarize a PDF/Word file by name."
              className="mt-2 w-full resize-none bg-transparent font-mono text-[15px] leading-[1.65] text-slate-900 outline-none placeholder:text-slate-400"
            />
          </div>
          <div className="flex flex-wrap items-center gap-3 border-t border-line px-5 py-3.5 sm:px-6">
            <div className="w-full sm:w-[190px]">
              <select className="select" value={task} onChange={(e) => setTask(e.target.value)} aria-label="Task">
                <option value="auto">Task: auto-detect</option>
                <option value="invoice_extraction">Task: Invoice extraction</option>
                <option value="ticket_urgency">Task: Ticket urgency</option>
                <option value="short_qa">Task: Short QA</option>
                <option value="general">Task: General question</option>
              </select>
            </div>
            <div className="w-full sm:w-[210px]">
              <select className="select" value={minAcc} onChange={(e) => setMinAcc(Number(e.target.value))} aria-label="Minimum accuracy">
                {[0.5, 0.7, 0.8, 0.9, 0.95, 0.99].map((v) => (
                  <option key={v} value={v}>Accuracy at least {Math.round(v * 100)}%</option>
                ))}
              </select>
            </div>
            <div className="w-full sm:w-[190px]">
              <select className="select" value={maxSec} onChange={(e) => setMaxSec(Number(e.target.value))} aria-label="Maximum answer time">
                {[5, 10, 30, 60].map((v) => (
                  <option key={v} value={v}>Answer within {v} s</option>
                ))}
              </select>
            </div>
            <label className="ml-auto flex cursor-pointer items-center gap-2.5">
              <input
                type="checkbox"
                checked={autoRun}
                onChange={(e) => setAutoRun(e.target.checked)}
                className="h-[18px] w-[18px] rounded accent-[#2D4BEE]"
              />
              <span className="text-[15px] leading-[1.25] text-slate-700">Run<br />automatically</span>
            </label>
            <button type="button" className="btn-primary h-11 min-w-[118px] px-4" disabled={phase === 'running' || !input.trim()} onClick={() => run()}>
              {phase === 'running' ? 'Analyzing…' : <>Analyze<br />and run</>}
            </button>
          </div>
        </div>

        {phase === 'error' && (
          <div className="mt-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm leading-relaxed text-red-700">
            <span className="font-semibold">Could not run this input. </span>
            {error}
          </div>
        )}

        {/* What happened + Result */}
        <div className="mt-6 grid gap-6 md:grid-cols-2">
          <div className="card px-6 py-5">
            <div className="flex items-baseline justify-between">
              <h2 className="text-[17px] font-bold text-slate-900">What happened</h2>
              <span className="font-mono text-sm text-slate-400">{totalLabel}</span>
            </div>
            <ol className="mt-5 space-y-5">
              {steps.map((step, i) => {
                const state = phase === 'done' ? 'done' : phase === 'running' ? (i < activeStep ? 'done' : i === activeStep ? 'active' : 'idle') : 'idle';
                return (
                  <li key={step.title} className="relative flex gap-3.5">
                    {i < steps.length - 1 && (
                      <span className={`absolute left-[11px] top-6 h-[calc(100%-12px)] w-px ${state === 'done' ? 'bg-emerald-200' : 'bg-slate-200'}`} />
                    )}
                    <StepIcon state={state} />
                    <div className="min-w-0 flex-1">
                      <div className={`text-[15px] font-semibold ${state === 'idle' ? 'text-slate-400' : 'text-slate-900'}`}>{step.title}</div>
                      <div className="mt-0.5 text-sm leading-relaxed text-slate-500">{step.desc}</div>
                    </div>
                    <span className="pt-0.5 font-mono text-sm text-slate-400">
                      {phase === 'done' || (phase === 'running' && stepTimes[i] != null) ? fmtSec(stepTimes[i]) : ''}
                    </span>
                  </li>
                );
              })}
            </ol>
          </div>

          <div className="card px-6 py-5">
            <div className="flex items-center justify-between">
              <h2 className="text-[17px] font-bold text-slate-900">Result</h2>
              {phase === 'done' && (
                <span className={`badge ${valid ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'}`}>
                  {valid ? 'Valid' : 'Check output'}
                </span>
              )}
            </div>
            {result?.tools_used?.length > 0 && (
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <span className="text-xs font-medium text-slate-400">Tools used:</span>
                {result.tools_used.map((t) => (
                  <span key={t} className="badge bg-brand-soft text-brand">{t}</span>
                ))}
              </div>
            )}
            <div className="mt-3">
              {phase === 'running' && liveAnswer ? (
                <p className="whitespace-pre-wrap break-words py-2 text-[15px] leading-relaxed text-slate-800">
                  {liveAnswer}<span className="animate-pulse text-brand">▌</span>
                </p>
              ) : answerText !== null ? (
                <p className="whitespace-pre-wrap break-words py-2 text-[15px] leading-relaxed text-slate-800">
                  {answerText || <span className="text-slate-400">The model returned no text.</span>}
                </p>
              ) : phase === 'done' && prediction ? (
                orderedFields(prediction).map(([k, v]) => (
                  <div key={k} className="flex items-baseline justify-between gap-4 border-b border-slate-100 py-3 last:border-b-0">
                    <span className="text-[15px] text-slate-500">{k}</span>
                    <span className="text-right font-mono text-[15px] font-medium text-slate-900">{String(v)}</span>
                  </div>
                ))
              ) : task === 'auto' || task === 'general' || task === 'short_qa' ? (
                <p className="py-2 text-[15px] leading-relaxed text-slate-400">
                  Your answer will appear here. Ask anything — or paste an invoice or ticket and it will be structured instead.
                </p>
              ) : (
                placeholderFields.map((k) => (
                  <div key={k} className="flex items-baseline justify-between gap-4 border-b border-slate-100 py-3 last:border-b-0">
                    <span className="text-[15px] text-slate-500">{k}</span>
                    <span className="font-mono text-[15px] text-slate-300">—</span>
                  </div>
                ))
              )}
            </div>
            <div className="mt-4 flex flex-wrap gap-3">
              <button type="button" className="btn-outline" disabled={phase !== 'done'} onClick={copyJson}>
                {copied ? 'Copied!' : answerText !== null ? 'Copy answer' : 'Copy JSON'}
              </button>
              <button
                type="button"
                className="btn-outline"
                disabled={phase !== 'done' || phase === 'running' || !biggerModel}
                title={biggerModel ? `Re-run on ${biggerModel}` : 'No bigger model available'}
                onClick={() => run(biggerModel)}
              >
                Run on bigger model
              </button>
            </div>
            {phase === 'done' && biggerModel && (
              <p className="mt-3 text-sm text-slate-400">Bigger option: <span className="font-mono text-slate-500">{biggerModel}</span></p>
            )}
          </div>
        </div>
      </div>

      {/* ---------- Sidebar ---------- */}
      <aside className="space-y-4 lg:sticky lg:top-[92px]">
        <div className="card px-6 py-5">
          <div className="text-[13px] font-bold tracking-[0.08em] text-slate-500">WHY THIS MODEL</div>
          {decision ? (
            <>
              <div className="mt-2 break-words text-[22px] font-bold leading-tight text-slate-900">{decision.model}</div>
              <div className="mt-1 text-[15px] text-slate-500">
                {modelMeta(decision.model, chosenProfile?.sizeMb) || 'Runs locally'}
                {decision.fallback ? ' · fallback pick' : ''}
              </div>
              <div className="mt-5 flex gap-10">
                <div>
                  <div className="text-[26px] font-semibold leading-none text-slate-900">{displayAcc == null ? '—' : fmtPct(displayAcc)}</div>
                  <div className="mt-1.5 text-sm text-slate-500">{accLabel}</div>
                </div>
                <div>
                  <div className="text-[26px] font-semibold leading-none text-slate-900">
                    {decision.estimated_latency != null ? (
                      <>{Number(decision.estimated_latency).toFixed(1)} <span className="text-[18px] font-medium text-slate-500">s</span></>
                    ) : '—'}
                  </div>
                  <div className="mt-1.5 text-sm text-slate-500">per answer</div>
                </div>
              </div>
              <div className="mt-5">
                <div className="flex items-baseline justify-between text-sm">
                  <span className="text-slate-500">Model confidence</span>
                  <span className="font-mono text-slate-700">{displayAcc == null ? '—' : displayAcc.toFixed(2)}</span>
                </div>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100">
                  <div className="h-full rounded-full bg-brand transition-all duration-500" style={{ width: `${displayAcc == null ? 0 : Math.round(displayAcc * 100)}%` }} />
                </div>
              </div>
            </>
          ) : (
            <>
              <div className="mt-2 text-[22px] font-bold text-slate-300">—</div>
              <div className="mt-1 text-[15px] text-slate-400">Run an analysis to see the chosen model</div>
              <div className="mt-5 flex gap-10 text-slate-300">
                <div><div className="text-[26px] font-semibold leading-none">—</div><div className="mt-1.5 text-sm text-slate-400">accuracy</div></div>
                <div><div className="text-[26px] font-semibold leading-none">—</div><div className="mt-1.5 text-sm text-slate-400">per answer</div></div>
              </div>
            </>
          )}
        </div>

        <h3 className="pt-2 text-sm font-bold tracking-[0.08em] text-slate-600">OTHER OPTIONS</h3>
        {otherOptions.length === 0 ? (
          <div className="card px-5 py-4 text-sm text-slate-400">
            No other models registered yet. Run a benchmark to populate the registry.
          </div>
        ) : (
          otherOptions.slice(0, 5).map((opt) => (
            <div key={opt.model} className="card px-5 py-4">
              <div className="flex items-center justify-between gap-3">
                <span className="break-all text-[15px] font-semibold text-slate-900">{opt.model}</span>
                <span className={`badge ${opt.verdict.cls}`}>{opt.verdict.label}</span>
              </div>
              <div className="mt-1.5 font-mono text-sm text-slate-500">
                {opt.acc != null ? `${fmtPct(opt.acc)} · ${fmtSec(opt.latMean)}` : opt.sizeMb ? `${Math.round(opt.sizeMb)} MB · no runs yet` : 'no runs yet'}
              </div>
              <div className="mt-2.5 h-1.5 overflow-hidden rounded-full bg-slate-100">
                <div className="h-full rounded-full bg-slate-400" style={{ width: `${Math.round((opt.acc || 0) * 100)}%` }} />
              </div>
            </div>
          ))
        )}
        {otherOptions.length > 5 && (
          <p className="text-sm text-slate-400">+{otherOptions.length - 5} more in the Models tab</p>
        )}
      </aside>
    </div>
  );
}
