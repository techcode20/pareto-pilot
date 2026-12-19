import { useState } from 'react';
import { api } from '../lib/api';
import { fmtPct, fmtSec } from '../lib/helpers';

export function ModelsPage({ registryRows, refreshRegistry }) {
  const [discovering, setDiscovering] = useState(false);
  const models = [...new Map(registryRows.map((r) => [r.model, r])).values()]
    .sort((a, b) => (b.sizeMb || 0) - (a.sizeMb || 0));

  // Re-scan local Ollama (picks up models pulled since startup) and reload
  // benchmark stats, then refresh the registry view.
  const discover = async () => {
    setDiscovering(true);
    try {
      await api.refreshModels();
    } catch { /* offline: fall through to a plain registry refetch */ }
    try {
      await refreshRegistry();
    } finally {
      setDiscovering(false);
    }
  };

  return (
    <div className="min-w-0">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-[34px] font-extrabold tracking-tight text-slate-900">Models</h1>
          <p className="mt-1 text-[17px] text-slate-500">
            {models.length} model{models.length === 1 ? '' : 's'} installed in your local Ollama.
            Benchmark to measure each one — routing then picks the best fit per task.
          </p>
        </div>
        <button type="button" className="btn-outline mt-2" disabled={discovering} onClick={discover}>
          {discovering ? 'Discovering…' : 'Discover my models'}
        </button>
      </div>

      {models.length === 0 ? (
        <div className="card mt-6 px-6 py-10 text-center text-sm text-slate-400">
          No local models found yet. Install one with <span className="font-mono text-slate-500">ollama pull llama3.2</span>,
          then click <span className="font-medium text-slate-500">Discover my models</span>.
        </div>
      ) : (
        <div className="mt-6 grid gap-5 sm:grid-cols-2 xl:grid-cols-3">
          {models.map((m) => {
            const rows = registryRows.filter((r) => r.model === m.model && r.n > 0);
            const best = rows.sort((a, b) => b.acc - a.acc)[0];
            return (
              <div key={m.model} className="card px-5 py-5">
                <div className="break-all text-base font-bold text-slate-900">{m.model}</div>
                <div className="mt-1 text-sm text-slate-500">
                  {m.sizeMb ? `${Math.round(m.sizeMb)} MB` : 'size unknown'}
                  {m.vramMb ? ` · ${Math.round(m.vramMb)} MB VRAM` : ''}
                </div>
                {best ? (
                  <div className="mt-4 space-y-2.5 text-sm">
                    <div className="flex justify-between"><span className="text-slate-500">Accuracy</span><span className="font-mono font-medium text-slate-900">{fmtPct(best.acc)}</span></div>
                    <div className="flex justify-between"><span className="text-slate-500">Per answer</span><span className="font-mono font-medium text-slate-900">{fmtSec(best.latMean)}</span></div>
                    <div className="flex justify-between"><span className="text-slate-500">Measured runs</span><span className="font-mono font-medium text-slate-900">{best.n}</span></div>
                    <div className="h-1.5 overflow-hidden rounded-full bg-slate-100">
                      <div className="h-full rounded-full bg-brand" style={{ width: `${Math.round((best.acc || 0) * 100)}%` }} />
                    </div>
                    {rows.length > 1 && (
                      <div className="pt-1 font-mono text-xs leading-relaxed text-slate-400">
                        {rows.map((r) => `${r.task}: ${fmtPct(r.acc)} · ${fmtSec(r.latMean)}`).join('  ·  ')}
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="mt-4 text-sm text-slate-400">No measured runs yet.</p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
