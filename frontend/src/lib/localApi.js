// Browser-direct ("local") mode: used when the built frontend is embedded
// in Streamlit (or opened with ?local=1). There is no FastAPI backend in
// this context, so execution runs against the VISITOR's own Ollama
// (127.0.0.1:11434) directly from the browser, with registry/metrics data
// from the committed sample snapshot (public/sample.json) plus run records
// kept in localStorage. Mirrors the backend semantics as closely as plain
// JS allows: model preference pick, invoice/ticket schema extraction,
// grounded summarization with faithfulness gate, code-quality scoring,
// calculator short-circuit, news from the sample snapshot.

const BASES = ['http://127.0.0.1:11434', 'http://localhost:11434'];
const PREF = [
  'qwen3-0.6b-q8-t02', 'hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0', 'gemma3-1b-t02', 'gemma3:1b',
  'qwen3-0.6b-q4-t02', 'hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M', 'gemma-strict-t02', 'gemma-strict',
];
const RECORDS_KEY = 'pareto_local_records';
const STOP = new Set(('the a an and or but of to in on for with as at by is are was were has have had will would can could its it this that these those from into over under said says also than then when while please what where when which does do did tell me about my files file documents document notes project repo find search look').split(' '));

const cleanName = (n) => (n && n.endsWith(':latest') ? n.slice(0, -7) : n);

let sampleCache = null;
async function sample() {
  if (!sampleCache) {
    sampleCache = fetch('./sample.json').then((r) => r.json())
      .catch(() => ({ registry: {}, news: { fetched_at: null, query: null, items: [] } }));
  }
  return sampleCache;
}

function loadRecords() {
  try { return JSON.parse(localStorage.getItem(RECORDS_KEY) || '[]'); } catch { return []; }
}
function saveRecord(rec) {
  const rs = [rec, ...loadRecords()].slice(0, 200);
  try { localStorage.setItem(RECORDS_KEY, JSON.stringify(rs)); } catch { /* full/blocked */ }
}

async function discover() {
  let lastErr = null;
  for (const base of BASES) {
    try {
      const res = await fetch(base + '/api/tags');
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const data = await res.json();
      return { base, models: (data.models || []).map((m) => ({ name: m.name, clean: cleanName(m.name), size: m.size || 0 })) };
    } catch (e) { lastErr = e; }
  }
  throw lastErr || new Error('Ollama not reachable');
}

function pickModel(models, force, task = null, reg = null) {
  if (force) {
    return models.find((m) => m.clean === force || m.name === force) || { name: force, clean: force, size: 0 };
  }
  // Task-aware pick (mirrors the backend router): among installed models
  // with measured stats for THIS task, take the most accurate (fastest on
  // ties). E.g. invoice extraction picks the measured extraction leader,
  // general chat falls through to the preference order below.
  if (task && reg) {
    const rank = (name) => { const i = PREF.indexOf(name); return i >= 0 ? i : 99; };
    const measured = models
      .filter((m) => !m.clean.toLowerCase().includes('embed'))
      .map((m) => ({ m, st: reg[m.clean] && reg[m.clean].task_stats ? reg[m.clean].task_stats[task] : null }))
      .filter((x) => x.st && x.st.n > 0);
    if (measured.length) {
      measured.sort((a, b) => (b.st.acc - a.st.acc)
        || ((a.st.lat_mean || 0) - (b.st.lat_mean || 0))
        || (rank(a.m.clean) - rank(b.m.clean)));
      return measured[0].m;
    }
  }
  for (const p of PREF) {
    const hit = models.find((m) => m.clean === p);
    if (hit) return hit;
  }
  const usable = models.filter((m) => !m.clean.toLowerCase().includes('embed'));
  const qwen = usable.filter((m) => m.clean.toLowerCase().includes('qwen') && m.size <= 12e9)
    .sort((a, b) => b.size - a.size);
  if (qwen.length) return qwen[0];
  const chatty = usable.filter((m) => m.size >= 200e6 && m.size <= 12e9)
    .sort((a, b) => Math.abs(a.size / 1e6 - 2000) - Math.abs(b.size / 1e6 - 2000));
  if (chatty.length) return chatty[0];
  return usable.sort((a, b) => a.size - b.size)[0] || null;
}

// ---------- calculator (safe: validated charset + Function on sanitized expr) ----------
function tryCalculator(prompt) {
  const t = (prompt || '').trim();
  if (!t || t.includes('```')) return null;
  const low = t.toLowerCase();
  const statWords = [['average', 'Average'], ['mean', 'Average'], ['median', 'Median'],
    ['sum', 'Sum'], ['total', 'Sum'], ['maximum', 'Max'], ['max', 'Max'], ['minimum', 'Min'], ['min', 'Min']];
  const stat = statWords.find(([w]) => new RegExp(`\\b${w}\\b(?!\\s*\\()`).test(low));
  const nums = (t.replace(/,/g, '').match(/-?\d+(?:\.\d+)?/g) || []).map(Number);
  if (stat && nums.length >= 2 && t.length < 500) {
    const sorted = [...nums].sort((a, b) => a - b);
    const v = stat[1] === 'Average' ? nums.reduce((a, b) => a + b, 0) / nums.length
      : stat[1] === 'Median' ? (sorted.length % 2 ? sorted[sorted.length >> 1] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2)
      : stat[1] === 'Sum' ? nums.reduce((a, b) => a + b, 0)
      : stat[1] === 'Max' ? Math.max(...nums) : Math.min(...nums);
    return `${stat[1]} = ${fmtNum(v)} (from ${nums.length} numbers)`;
  }
  let expr = t.replace(/\?$/, '').trim()
    .replace(/^(calculate|compute|evaluate|solve|what is|what's)\s+/i, '');
  if (!expr || !/[+\-*/%]/.test(expr)) return null;
  const words = new Set((expr.toLowerCase().match(/[a-z]+/g) || []));
  const allowed = new Set(['sqrt', 'sin', 'cos', 'tan', 'log', 'ln', 'exp', 'abs', 'round', 'min', 'max', 'pow', 'pi', 'e', 'tau']);
  if ([...words].some((w) => !allowed.has(w))) return null;
  if (!/^[0-9\s+\-*/%().,a-z]+$/.test(expr)) return null;
  const jsExpr = expr
    .replace(/\b(sqrt|sin|cos|tan|log|exp|abs|round|min|max|pow)\s*\(/g, 'Math.$1(')
    .replace(/\bln\s*\(/g, 'Math.log(')
    .replace(/\bpi\b/g, 'Math.PI').replace(/\btau\b/g, '(2*Math.PI)').replace(/\be\b/g, 'Math.E');
  try {
    const v = Function(`"use strict"; return (${jsExpr})`)();
    if (typeof v !== 'number' || !Number.isFinite(v) || Math.abs(v) >= 1e15) return null;
    return `${expr} = ${fmtNum(v)}`;
  } catch { return null; }
}
function fmtNum(v) {
  return Number.isInteger(v) ? String(v) : String(parseFloat(v.toPrecision(6)));
}

// ---------- text helpers (summarize grounding, narration strip, scores) ----------
const NARRATION = ['the user is', 'the user wants', 'the user asked', 'the user wrote',
  "let me think", "let me see", "let's see", 'let me check', 'let me plan', 'let me start by',
  'let me explain', 'i need to recall', 'i need to check', 'i need to write', "okay, i need",
  "okay, let's", 'i should outline', "first, i should", "first, i'll", 'first, let me'];
function stripNarration(text) {
  let t = (text || '').replace(/<\/?think>/g, '');
  const paras = t.split('\n\n');
  while (paras.length > 1) {
    const first = paras[0].trim().toLowerCase();
    if (NARRATION.some((m) => first.slice(0, 90).includes(m))) paras.shift();
    else break;
  }
  return paras.join('\n\n').trim();
}
function isSummarize(prompt) {
  const t = (prompt || '').toLowerCase();
  return /(^|[^\w])summar|(^|[^\w])in short|(^|[^\w])briefly|(^|[^\w])shorten|(^|[^\w])condense|tl;dr|(^|[^\w])key points|(^|[^\w])main points|(^|[^\w])gist|(^|[^\w])make it shorter|(^|[^\w])short version|one-line summary|in a nutshell|(^|[^\w])precis/.test(t);
}
function splitSentences(text) {
  const t = (text || '').replace(/\b(Rs|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc)\./g, '$1')
    .replace(/\s+/g, ' ').trim();
  if (!t) return [];
  return t.split(/(?<=[.!?])\s+(?=[A-Z0-9"'])/).map((s) => s.trim()).filter((s) => s.split(/\s+/).length >= 4);
}
function extractSourceText(prompt) {
  const lines = (prompt || '').trim().split(/\n+/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) return '';
  while (lines.length > 1 && isSummarize(lines[lines.length - 1]) && lines[lines.length - 1].length < 200) lines.pop();
  if (lines.length) {
    const first = lines[0];
    const ci = first.indexOf(':');
    if (ci > 0) {
      const head = first.slice(0, ci);
      if (isSummarize(head) && head.trim().length <= 120) {
        lines[0] = first.slice(ci + 1).trim();
        if (!lines[0]) lines.shift();
      }
    }
  }
  return lines.join('\n');
}
function tokensOf(s) { return (s.toLowerCase().match(/[a-z0-9]+/g) || []); }
function selectSentences(source, k) {
  const sents = splitSentences(source);
  if (sents.length <= k) return sents;
  const freq = {};
  for (const s of sents) for (const tok of tokensOf(s)) {
    if (tok.length > 2 && !STOP.has(tok)) freq[tok] = (freq[tok] || 0) + 1;
  }
  const scored = sents.map((s, i) => {
    const toks = tokensOf(s);
    let sc = toks.reduce((a, tok) => a + (STOP.has(tok) || tok.length <= 2 ? 0 : (freq[tok] || 0)), 0) / Math.sqrt(Math.max(1, toks.length));
    if (/\d/.test(s)) sc *= 1.3;
    if (i === 0) sc *= 1.25;
    return [sc, i];
  });
  const chosen = scored.sort((a, b) => b[0] - a[0]).slice(0, k).map((x) => x[1]).sort((a, b) => a - b);
  return chosen.map((i) => sents[i]);
}
function numSet(text) {
  const out = new Set();
  for (const m of (text.match(/\d[\d,]*\.?\d*/g) || [])) {
    const n = m.replace(/,/g, '').replace(/\.$/, '');
    if (n) out.add(n);
  }
  return out;
}
function faithScore(output, source) {
  if (!output) return 0;
  const on = numSet(output), sn = numSet(source);
  let f1 = 1;
  if (sn.size || on.size) {
    const inter = [...on].filter((x) => sn.has(x)).length;
    const p = on.size ? inter / on.size : 0;
    const r = sn.size ? inter / sn.size : 1;
    f1 = p + r ? (2 * p * r) / (p + r) : 0;
  }
  const srcWords = new Set(tokensOf(source));
  const outWords = tokensOf(output).filter((t) => !STOP.has(t) && t.length > 2);
  const prec = outWords.length ? outWords.filter((t) => srcWords.has(t)).length / outWords.length : 0;
  const names = new Set((source.match(/\b[A-Z][a-z]+\b|\b[A-Z]{2,}\b/g) || []).map((x) => x.toLowerCase()));
  const outToks = new Set(tokensOf(output));
  const nameRec = names.size ? [...names].filter((n) => outToks.has(n)).length / names.size : 1;
  return Math.round((0.5 * f1 + 0.3 * nameRec + 0.2 * prec) * 10000) / 10000;
}
function isFaithful(output, source) {
  if (!output || !output.trim()) return false;
  const on = numSet(output), sn = numSet(source);
  if ([...on].some((n) => !sn.has(n))) return false;
  if (sn.size && [...sn].filter((n) => on.has(n)).length < 0.9 * sn.size) return false;
  return faithScore(output, source) >= 0.5;
}
function codeScore(text) {
  const m = (text || '').match(/```(\w*)\n([\s\S]*?)```/);
  if (!m) return text ? 0.15 : 0;
  const code = m[2];
  let score = 0.3;
  const pairs = { '{': '}', '(': ')', '[': ']' };
  const stack = [];
  let balanced = true;
  for (const ch of code) {
    if (pairs[ch]) stack.push(pairs[ch]);
    else if (ch === '}' || ch === ')' || ch === ']') { if (stack.pop() !== ch) { balanced = false; break; } }
  }
  if (balanced && !stack.length) score += 0.4;
  if (/\b(def|class|function|public|main|import|from|#include|SELECT)\b/.test(code)) score += 0.15;
  const lines = code.split('\n').filter((l) => l.trim()).length;
  score += 0.15 * Math.min(1, lines / 20);
  return Math.min(1, Math.round(score * 10000) / 10000);
}
function isCodeRequest(prompt) {
  const t = (prompt || '').toLowerCase();
  return /(^|[^\w])(code|program|function|script|python|java|javascript|typescript|c\+\+|html|css|sql|algorithm|implementation)([^\w]|$)/.test(t);
}
function normalizeInvoice(pred) {
  if (!pred || typeof pred !== 'object') return pred;
  const out = { ...pred };
  const months = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };
  if (out.date) {
    const s = String(out.date).trim();
    let m;
    if ((m = s.match(/^(\d{4})-(\d{2})-(\d{2})$/))) out.date = s;
    else if ((m = s.match(/^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$/)) && months[m[2].slice(0, 3).toLowerCase()])
      out.date = `${m[3]}-${String(months[m[2].slice(0, 3).toLowerCase()]).padStart(2, '0')}-${String(Number(m[1])).padStart(2, '0')}`;
    else if ((m = s.match(/^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$/)) && months[m[1].slice(0, 3).toLowerCase()])
      out.date = `${m[3]}-${String(months[m[1].slice(0, 3).toLowerCase()]).padStart(2, '0')}-${String(Number(m[2])).padStart(2, '0')}`;
    else if ((m = s.match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})$/)))
      out.date = `${m[3]}-${m[2].padStart(2, '0')}-${m[1].padStart(2, '0')}`;
  }
  if (out.total != null && String(out.total).trim()) {
    const mm = String(out.total).replace(/,/g, '').match(/\d+(?:\.\d+)?/);
    if (mm) out.total = Number(mm[0]).toFixed(2);
  }
  return out;
}

// ---------- registry / metrics from sample + local records ----------
function betaLower(alpha, beta) {
  const mean = alpha / (alpha + beta);
  const variance = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1));
  return Math.max(0, mean - 1.96 * Math.sqrt(variance));
}
async function buildRegistry(discovered) {
  const s = await sample();
  const reg = JSON.parse(JSON.stringify(s.registry || {}));
  for (const m of discovered || []) {
    if (!reg[m.clean]) reg[m.clean] = { size_mb: m.size / 1e6, vram_mb: 0, task_stats: {} };
    else reg[m.clean].size_mb = m.size / 1e6;
  }
  for (const rec of loadRecords()) {
    const prof = reg[rec.model];
    if (!prof) continue;
    const st = prof.task_stats[rec.task] || { n: 0, alpha: 1, beta: 1, latency_sum: 0, latency_sq: 0, cost_sum: 0, lat_n: 0 };
    if (rec.accuracy != null) { st.alpha += rec.accuracy; st.beta += 1 - rec.accuracy; st.n += 1; }
    if (rec.latency != null) { st.latency_sum += rec.latency; st.latency_sq += rec.latency * rec.latency; st.lat_n += 1; st.cost_sum += (prof.size_mb || 500) * rec.latency; }
    prof.task_stats[rec.task] = st;
  }
  const out = {};
  for (const [name, p] of Object.entries(reg)) {
    const ts = {};
    for (const [task, st] of Object.entries(p.task_stats || {})) {
      const alpha = st.alpha ?? 1, beta = st.beta ?? 1;
      const denom = st.lat_n || st.n || 1;
      ts[task] = {
        n: st.n || 0, acc: alpha / (alpha + beta), acc_lower: betaLower(alpha, beta),
        lat_mean: st.latency_sum ? st.latency_sum / denom : 0, cost_mean: st.cost_sum ? st.cost_sum / denom : 0,
      };
    }
    out[name] = { size_mb: p.size_mb || 0, vram_mb: p.vram_mb || 0, task_stats: ts };
  }
  return out;
}
function localStatsFor(model, task) {
  const recs = loadRecords().filter((r) => r.model === model && r.task === task && r.accuracy != null);
  return { n: recs.length, acc: recs.length ? recs.reduce((a, r) => a + r.accuracy, 0) / recs.length : 0.5 };
}

// ---------- core local execution ----------
async function runLocal(payload, hooks = {}) {
  const prompt = (payload.prompt || '').trim();
  const t0 = performance.now();
  // Task detection first (mirrors backend routing): extraction tasks must
  // never be hijacked by the calculator — "Total Due: 951.83" on an invoice
  // would otherwise trigger its "total"-stat branch and sum the numbers.
  const taskSel = payload.task && payload.task !== 'auto' ? payload.task : null;
  const isInvoice = taskSel === 'invoice_extraction'
    || (!taskSel && /invoice/i.test(prompt) && /(INV[-\s]?\d|invoice\s*(no|number))/i.test(prompt)
        && !/(explain|summar|write|translate|calculate)/i.test(prompt));
  const isTicket = taskSel === 'ticket_urgency';
  const calc = (isInvoice || isTicket) ? null : tryCalculator(prompt);
  const task = isInvoice ? 'invoice_extraction' : isTicket ? 'ticket_urgency' : (taskSel === 'short_qa' ? 'short_qa' : 'general');
  let discovered = null;
  let picked = null;
  if (!calc) {
    discovered = await discover(); // throws if Ollama unreachable
    const reg = await buildRegistry(discovered.models).catch(() => null);
    picked = pickModel(discovered.models, payload.force_model, task, reg);
    if (!picked) throw new Error('No models installed in Ollama (run: ollama pull llama3.2:3b)');
  }
  const modelName = picked ? picked.clean : 'calculator';
  const measuredRuns = localStatsFor(modelName, task).n;
  const decision = {
    model: modelName, task_category: task, complexity_score: 0.4,
    estimated_accuracy: localStatsFor(modelName, task).acc,
    estimated_latency: 0, estimated_cost: 0,
    reason: calc ? 'calculator (built-in)' : `local mode: ${modelName}`,
    fallback: measuredRuns === 0, exploration: false, candidates_considered: 1,
    measured_runs: measuredRuns,
  };
  hooks.onDecision?.(decision);

  const finish = (prediction, accuracy, quality_kind, tools_used) => {
    const latency = (performance.now() - t0) / 1000;
    decision.estimated_latency = latency;
    const result = {
      prediction, latency_s: latency, correct: !!prediction,
      accuracy: accuracy ?? null, quality_kind: quality_kind || null,
      tools_used: tools_used || [], cached: false, speculative: false, error: null,
    };
    if (accuracy != null) saveRecord({ model: modelName, task, accuracy, latency, at: new Date().toISOString() });
    else saveRecord({ model: modelName, task, accuracy: null, latency, at: new Date().toISOString() });
    return { decision, result };
  };

  if (calc) {
    hooks.onToken?.(calc);
    return finish({ answer: calc }, 1.0, 'tool', ['calculator']);
  }

  const base = discovered.base;
  const summarize = isSummarize(prompt);
  let userContent = prompt;
  let grounded = null;
  let sourceForScore = null;
  if (summarize) {
    const source = extractSourceText(prompt);
    const sents = splitSentences(source);
    if (sents.length >= 3) {
      const src = source;
      const m = prompt.match(/(\d+)\s*(?:lines?|sentences?)/i);
      const target = m ? Math.max(1, Math.min(8, Number(m[1]))) : Math.max(2, Math.min(5, Math.round(sents.length * 0.35)));
      const k = Math.min(sents.length, target + 2, Math.max(target, Math.ceil(sents.length * 0.6)));
      grounded = selectSentences(src, k).join(' ');
      sourceForScore = grounded;
      userContent = 'Summarize ONLY the following text. Output only the summary, no preamble:\n\n' + grounded;
    } else if (source) {
      sourceForScore = source;
    }
  }
  const lower = prompt.toLowerCase();
  if (!grounded && /news|headline/.test(lower)) {
    const s = await sample();
    const items = (s.news && s.news.items) || [];
    if (items.length) {
      userContent += '\n\nCurrent-events context — a locally saved news snapshot fetched at '
        + (s.news.fetched_at || 'unknown') + '. Base current-events claims ONLY on these headlines and state the date:\n'
        + items.slice(0, 10).map((it, i) => `${i + 1}. ${it.title} (${it.published} | ${it.source})`).join('\n');
    }
  }

  let system = 'You are a helpful assistant running locally. Do whatever the user asks: answer questions, explain concepts, write or edit text and code, summarise or translate pasted material, make lists/plans, and solve problems. Follow the requested format and length; use their language. Plain text or markdown — no JSON unless asked.';
  if (summarize) {
    system += ' SUMMARY RULES: Output ONLY the summary itself — no preamble, no commentary. Use ONLY facts present in their text: do not invent names, numbers, dates or opinions. Preserve important names, places, dates and numbers exactly. Cover ALL main points in logical order. Match the requested length/format.';
  }
  const codeReq = isCodeRequest(prompt);
  if (codeReq && !sourceForScore) {
    system += ' CODE RULES: Output the code FIRST in a single fenced code block with a language tag, preceded by at most one short sentence. No long planning discussion before the code. Keep any explanation after the code brief.';
  }
  if (modelName.toLowerCase().includes('qwen')) userContent += '\n/no_think';

  const body = {
    model: picked.name,
    messages: [{ role: 'system', content: system }, { role: 'user', content: userContent }],
    stream: !!hooks.stream,
    options: { num_predict: summarize ? 1024 : (payload.max_latency_s && payload.max_latency_s <= 10 && !codeReq ? 512 : 1024) },
  };
  if (isInvoice) {
    body.messages = [
      { role: 'system', content: 'You are a precise information-extraction engine. Task: Extract the vendor name, invoice number, invoice date (ISO format YYYY-MM-DD) and total amount (number only, 2 decimals, no currency symbol) from invoice text. Rules: copy values exactly as written; normalize dates to ISO and totals to plain decimals; never invent values. Output ONLY a JSON object with exactly these keys: vendor, invoice_number, date, total. All values are strings.' },
      { role: 'user', content: prompt },
    ];
    body.format = { type: 'object', properties: { vendor: { type: 'string' }, invoice_number: { type: 'string' }, date: { type: 'string' }, total: { type: 'string' } }, required: ['vendor', 'invoice_number', 'date', 'total'] };
  } else if (isTicket) {
    body.messages = [
      { role: 'system', content: 'Classify the urgency of this customer support ticket as exactly one of: low, medium, high, critical. Output ONLY a JSON object with key "urgency".' },
      { role: 'user', content: prompt },
    ];
    body.format = { type: 'object', properties: { urgency: { type: 'string' } }, required: ['urgency'] };
  }
  if (modelName.toLowerCase().includes('qwen')) body.think = false;

  let full = '';
  const thinkStrip = (() => {
    let inThink = false;
    return (delta) => {
      let out = '';
      while (delta) {
        if (inThink) {
          const end = delta.indexOf('</think>');
          if (end === -1) return out;
          delta = delta.slice(end + 8); inThink = false;
        } else if (delta.includes('<think>')) {
          const idx = delta.indexOf('<think>');
          out += delta.slice(0, idx); delta = delta.slice(idx + 7); inThink = true;
        } else { out += delta; delta = ''; }
      }
      return out.replace(/<\/?think>/g, '');
    };
  })();
  const emit = (delta) => { if (delta) hooks.onToken?.(delta); };

  if (hooks.stream) {
    const res = await fetch(base + '/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!res.ok || !res.body) throw new Error('Ollama chat failed HTTP ' + res.status);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, idx).trim(); buf = buf.slice(idx + 1);
        if (!line) continue;
        try {
          const chunk = JSON.parse(line);
          const delta = thinkStrip((chunk.message && chunk.message.content) || '');
          if (delta) { full += delta; emit(delta); }
        } catch { /* partial line */ }
      }
    }
  } else {
    body.stream = false;
    const res = await fetch(base + '/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!res.ok) throw new Error('Ollama chat failed HTTP ' + res.status);
    const data = await res.json();
    full = thinkStrip((data.message && data.message.content) || '');
    emit(full);
  }

  let text = stripNarration(full.trim());
  if (isInvoice || isTicket) {
    let pred = null;
    try { pred = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)); } catch { pred = null; }
    if (pred && isInvoice) pred = normalizeInvoice(pred);
    const acc = pred ? (isTicket ? (['low', 'medium', 'high', 'critical'].includes(pred.urgency) ? 1 : 0)
      : ['vendor', 'invoice_number', 'date', 'total'].filter((k) => pred[k]).length / 4) : 0;
    return finish(pred || { answer: text }, isInvoice || isTicket ? acc : null,
      isInvoice || isTicket ? 'faithfulness' : null, []);
  }
  if (grounded && !isFaithful(text, grounded)) {
    hooks.onReset?.();
    text = grounded;
    emit(text);
    sourceForScore = grounded;
  }
  let accuracy = null, qualityKind = null;
  if (sourceForScore) { accuracy = faithScore(text, sourceForScore); qualityKind = 'faithfulness'; }
  else if (codeReq) { accuracy = codeScore(text); qualityKind = 'code'; }
  return finish({ answer: text }, accuracy, qualityKind, []);
}

export const localApi = {
  health: async () => { await discover(); return { status: 'ok' }; },
  models: async () => {
    try {
      const { models } = await discover();
      return models.map((m) => m.clean);
    } catch {
      const s = await sample();
      return Object.keys(s.registry || {});
    }
  },
  refreshModels: async () => {
    const { models } = await discover();
    const names = models.map((m) => m.clean);
    return { added: [], ollama_models: names, models: names };
  },
  registry: async () => {
    let discovered = [];
    try { discovered = (await discover()).models; } catch { /* sample only */ }
    return buildRegistry(discovered);
  },
  metrics: async () => {
    const recs = loadRecords();
    const lats = recs.map((r) => r.latency).filter((x) => x != null).sort((a, b) => a - b);
    const pct = (p) => (lats.length ? lats[Math.min(lats.length - 1, Math.floor(p * lats.length))] : 0);
    const byModel = {}, byTask = {};
    for (const r of recs) {
      byModel[r.model] = (byModel[r.model] || 0) + 1;
      byTask[r.task] = (byTask[r.task] || 0) + 1;
    }
    return {
      decisions_total: recs.length, decisions_by_model: byModel, decisions_by_task: byTask,
      explorations_total: 0, fallbacks_total: 0, retries_total: 0,
      speculative_executions_total: 0, speculative_early_returns_total: 0,
      cost_saved_vs_baseline_total: 0, errors_total: recs.filter((r) => r.accuracy === 0).length,
      latency_p50_s: pct(0.5), latency_p95_s: pct(0.95), latency_p99_s: pct(0.99),
    };
  },
  newsStatus: async () => {
    const s = await sample();
    const items = (s.news && s.news.items) || [];
    let age = null;
    if (s.news && s.news.fetched_at) {
      const dt = new Date(s.news.fetched_at);
      if (!Number.isNaN(dt.getTime())) age = Math.round(Math.max(0, (Date.now() - dt.getTime()) / 360000) * 10) / 10;
    }
    return {
      available: items.length > 0, fetched_at: s.news?.fetched_at || null,
      age_hours: age, stale: age != null && age > 24, count: items.length,
      query: s.news?.query || null,
    };
  },
  route: (payload) => runLocal(payload, {}),
  routeStream: async (payload, handlers = {}) => {
    const res = await runLocal(payload, {
      stream: true,
      onDecision: (d) => handlers.onDecision?.({ type: 'decision', decision: d }),
      onToken: (t) => handlers.onToken?.(t),
      onReset: () => handlers.onReset?.(),
    });
    return { type: 'done', decision: res.decision, result: res.result };
  },
};
