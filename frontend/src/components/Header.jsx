import { useEffect, useState } from 'react';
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

export function Header({ tab, setTab }) {
  const [online, setOnline] = useState(null); // null=checking, true/false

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

        <div className="ml-auto">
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
