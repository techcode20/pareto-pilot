import { useEffect, useState } from 'react';
import { KeyRound } from 'lucide-react';
import { api } from '../lib/api';

const TABS = [
  { id: 'ask', label: 'Ask' },
  { id: 'search', label: 'Search' },
  { id: 'models', label: 'Models' },
  { id: 'reports', label: 'Reports' },
];

function Logo() {
  return (
    <span className="flex h-9 w-9 items-center justify-center rounded-[9px] bg-brand">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <polyline points="3 17 8 17 8 12 13 12 13 7 18 7" />
        <polyline points="15 4 18 7 21 4" />
      </svg>
    </span>
  );
}

export function Header({ tab, setTab, onKeyChanged }) {
  const [online, setOnline] = useState(null); // null=checking, true/false
  const [keyOpen, setKeyOpen] = useState(false);
  const [keyDraft, setKeyDraft] = useState(() => localStorage.getItem('pareto_api_key') || '');
  const [hasKey, setHasKey] = useState(() => !!localStorage.getItem('pareto_api_key'));

  const saveKey = () => {
    const v = keyDraft.trim();
    if (v) localStorage.setItem('pareto_api_key', v);
    else localStorage.removeItem('pareto_api_key');
    setHasKey(!!v);
    setKeyOpen(false);
    onKeyChanged?.();
  };

  useEffect(() => {
    let live = true;
    const ping = async () => {
      try {
        await api.health();
        if (live) setOnline(true);
      } catch {
        if (live) setOnline(false);
      }
    };
    ping();
    const id = setInterval(ping, 15000);
    return () => { live = false; clearInterval(id); };
  }, []);

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-white">
      <div className="mx-auto flex h-[68px] max-w-[1440px] items-center gap-3 px-4 sm:px-6 lg:px-10">
        <a href="#" onClick={(e) => { e.preventDefault(); setTab('ask'); }} className="flex items-center gap-3">
          <Logo />
          <span className="text-[19px] font-bold tracking-tight text-slate-900">ParetoPilot</span>
        </a>

        <nav className="ml-4 flex items-center gap-1 sm:ml-8 sm:gap-2">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className={
                tab === t.id
                  ? 'rounded-lg bg-brand-soft px-4 py-2 text-[15px] font-medium text-brand'
                  : 'px-4 py-2 text-[15px] font-medium text-slate-600 transition-colors hover:text-slate-900'
              }
            >
              {t.label}
            </button>
          ))}
        </nav>

        <div className="relative ml-auto flex items-center gap-2">
          <button
            type="button"
            onClick={() => setKeyOpen((o) => !o)}
            className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 px-3 py-1.5 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900"
            title="API key for your own isolated workspace (stats, cache, routing)"
          >
            <KeyRound size={15} />
            API key
            {hasKey && <span className="h-2 w-2 rounded-full bg-emerald-500" />}
          </button>
          {keyOpen && (
            <div className="card absolute right-0 top-full z-50 mt-2 w-72 p-4 shadow-lg">
              <div className="text-sm font-semibold text-slate-800">Your API key</div>
              <p className="mt-1 text-xs leading-relaxed text-slate-500">
                Leave empty for local single-user mode. A key gives you an isolated
                workspace: your own routing stats, model cache, and metrics.
              </p>
              <input
                type="password"
                value={keyDraft}
                onChange={(e) => setKeyDraft(e.target.value)}
                placeholder="Paste API key (optional)"
                className="mt-3 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm outline-none focus:border-brand focus:ring-2 focus:ring-brand/20"
              />
              <div className="mt-3 flex items-center justify-end gap-2">
                <button
                  type="button"
                  className="btn-outline px-3 py-1.5 text-sm"
                  onClick={() => { setKeyDraft(''); localStorage.removeItem('pareto_api_key'); setHasKey(false); setKeyOpen(false); onKeyChanged?.(); }}
                >
                  Clear
                </button>
                <button type="button" className="btn-primary px-3 py-1.5 text-sm" onClick={saveKey}>
                  Save
                </button>
              </div>
            </div>
          )}
          {online ? (
            <span className="inline-flex items-center gap-2 rounded-full bg-emerald-50 px-3.5 py-1.5 text-sm font-medium text-emerald-700">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              Runs on this computer
            </span>
          ) : (
            <span
              className={`inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-sm font-medium ${
                online === false ? 'bg-red-50 text-red-600' : 'bg-slate-100 text-slate-500'
              }`}
            >
              <span className={`h-2 w-2 rounded-full ${online === false ? 'bg-red-500' : 'bg-slate-400'}`} />
              {online === false ? 'Backend offline' : 'Connecting…'}
            </span>
          )}
        </div>
      </div>
    </header>
  );
}
