import { useCallback, useEffect, useMemo, useState } from 'react';
import { Header } from './components/Header';
import { AskPage } from './pages/AskPage';
import { SearchPage } from './pages/SearchPage';
import { ModelsPage } from './pages/ModelsPage';
import { ReportsPage } from './pages/ReportsPage';
import { api } from './lib/api';
import { flattenRegistry } from './lib/helpers';

export default function App() {
  const [tab, setTab] = useState(() => {
    const t = new URLSearchParams(window.location.search).get('tab');
    return ['ask', 'search', 'models', 'reports'].includes(t) ? t : 'ask';
  });
  const [registry, setRegistry] = useState({});

  const refreshRegistry = useCallback(async () => {
    try {
      setRegistry(await api.registry());
    } catch {
      // Backend offline: pages render their empty states.
    }
  }, []);

  useEffect(() => { refreshRegistry(); }, [refreshRegistry]);

  const registryRows = useMemo(() => flattenRegistry(registry), [registry]);

  return (
    <div className="min-h-screen">
      <Header tab={tab} setTab={setTab} onKeyChanged={() => refreshRegistry()} />
      <main className="mx-auto max-w-[1440px] px-4 pb-16 pt-8 sm:px-6 lg:px-10">
        {tab === 'ask' && <AskPage registryRows={registryRows} refreshRegistry={refreshRegistry} />}
        {tab === 'search' && <SearchPage registryRows={registryRows} />}
        {tab === 'models' && <ModelsPage registryRows={registryRows} refreshRegistry={refreshRegistry} />}
        {tab === 'reports' && <ReportsPage registryRows={registryRows} />}
      </main>
    </div>
  );
}
