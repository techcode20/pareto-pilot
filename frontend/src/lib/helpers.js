export const fmtPct = (v) => (v == null || Number.isNaN(v) ? '—' : `${Math.round(v * 100)}%`);
export const fmtSec = (v) => (v == null || Number.isNaN(v) ? '—' : `${v.toFixed(1)} s`);
export const fmtSec2 = (v) => (v == null || Number.isNaN(v) ? '—' : `${v.toFixed(2)} s`);

/** "qwen3-0.6b-q4-t02" -> subtitle parts used in the model card. */
export function modelMeta(name, sizeMb) {
  const parts = [];
  if (name && /qwen/i.test(name)) parts.push('thinking off');
  if (sizeMb) parts.push(`${Math.round(sizeMb)} MB`);
  return parts.join(', ');
}

/**
 * Flatten GET /registry into rows:
 * { model, sizeMb, vramMb, task, n, acc, accLower, latMean, costMean }
 */
export function flattenRegistry(registry) {
  const rows = [];
  for (const [rawModel, profile] of Object.entries(registry || {})) {
    const model = rawModel.endsWith(':latest') ? rawModel.slice(0, -7) : rawModel;
    const tasks = profile.task_stats || {};
    const taskNames = Object.keys(tasks);
    if (taskNames.length === 0) {
      rows.push({ model, sizeMb: profile.size_mb, vramMb: profile.vram_mb, task: null, n: 0, acc: null, accLower: null, latMean: null, costMean: null });
    } else {
      for (const task of taskNames) {
        const s = tasks[task];
        rows.push({
          model, sizeMb: profile.size_mb, vramMb: profile.vram_mb, task,
          n: s.n, acc: s.acc, accLower: s.acc_lower, latMean: s.lat_mean, costMean: s.cost_mean,
        });
      }
    }
  }
  return rows;
}

/** Stats for one (model, task); falls back to the model's best-known task. */
export function statsFor(rows, model, task) {
  const forModel = rows.filter((r) => r.model === model && r.n > 0);
  return forModel.find((r) => r.task === task) || forModel.sort((a, b) => b.n - a.n)[0] || null;
}

/**
 * Classify why a non-chosen model was not picked, given the current targets.
 * Mirrors the badges in the reference design.
 */
export function optionVerdict(row, minAcc, maxSec) {
  if (!row || row.acc == null) return { label: 'No runs yet', cls: 'bg-slate-100 text-slate-500' };
  if (row.acc < minAcc) return { label: 'Below target', cls: 'bg-red-50 text-red-600' };
  if (row.latMean != null && row.latMean > maxSec) return { label: 'Too slow', cls: 'bg-slate-100 text-slate-500' };
  return { label: 'Fallback', cls: 'bg-brand-soft text-brand' };
}

/** Run history persisted in localStorage (Reports page). */
const RUNS_KEY = 'pareto_runs';
export function loadRuns() {
  try {
    return JSON.parse(localStorage.getItem(RUNS_KEY) || '[]');
  } catch {
    return [];
  }
}
export function saveRun(run) {
  const runs = [run, ...loadRuns()].slice(0, 50);
  localStorage.setItem(RUNS_KEY, JSON.stringify(runs));
  return runs;
}
