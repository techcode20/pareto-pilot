// Thin fetch wrapper around the ParetoPilot FastAPI backend.
// Same-origin by default: Vite proxies API paths in dev, FastAPI serves
// the built frontend in production. Set VITE_API_URL to override.
const BASE = import.meta.env.VITE_API_URL || '';

async function request(path, options = {}) {
  const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
  const apiKey = localStorage.getItem('pareto_api_key');
  if (apiKey) headers['X-API-Key'] = apiKey;

  let res;
  try {
    res = await fetch(BASE + path, { ...options, headers });
  } catch {
    throw new Error(`Cannot reach the backend at ${BASE || window.location.origin}. Is the API server running?`);
  }
  if (!res.ok) {
    let detail = '';
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      detail = await res.text().catch(() => '');
    }
    throw new Error(`Request failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export const api = {
  health: () => request('/health'),
  models: () => request('/models'),
  refreshModels: () => request('/models/refresh', { method: 'POST' }),
  registry: () => request('/registry'),
  metrics: () => request('/pipeline/metrics'),
  newsStatus: () => request('/news/status'),
  route: (payload) => request('/route', { method: 'POST', body: JSON.stringify(payload) }),
};
