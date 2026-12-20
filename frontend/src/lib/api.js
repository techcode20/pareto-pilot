// Thin fetch wrapper around the ParetoPilot FastAPI backend.
// Same-origin by default: Vite proxies API paths in dev, FastAPI serves
// the built frontend in production. Set VITE_API_URL to override.
import { localApi } from './localApi.js';

const BASE = import.meta.env.VITE_API_URL || '';

// Embedded/local mode: the built app inside the Streamlit component (served
// under /component/) or opened explicitly with ?local=1 has no FastAPI
// backend — delegate to localApi, which talks to the visitor's own Ollama.
// Normal localhost/production builds use the backend unchanged.
export const LOCAL_MODE =
  import.meta.env.VITE_LOCAL_MODE === '1' ||
  window.location.pathname.includes('/component/') ||
  new URLSearchParams(window.location.search).has('local');

function buildHeaders(extra = {}) {
  const headers = { 'Content-Type': 'application/json', ...extra };
  const apiKey = localStorage.getItem('pareto_api_key');
  if (apiKey) headers['X-API-Key'] = apiKey;
  return headers;
}

async function request(path, options = {}) {
  const headers = buildHeaders(options.headers || {});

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
  health: () => (LOCAL_MODE ? localApi.health() : request('/health')),
  models: () => (LOCAL_MODE ? localApi.models() : request('/models')),
  refreshModels: () => (LOCAL_MODE ? localApi.refreshModels() : request('/models/refresh', { method: 'POST' })),
  registry: () => (LOCAL_MODE ? localApi.registry() : request('/registry')),
  metrics: () => (LOCAL_MODE ? localApi.metrics() : request('/pipeline/metrics')),
  newsStatus: () => (LOCAL_MODE ? localApi.newsStatus() : request('/news/status')),
  route: (payload) => (LOCAL_MODE ? localApi.route(payload) : request('/route', { method: 'POST', body: JSON.stringify(payload) })),

  // SSE streaming route: decision -> token* -> done events via fetch reader.
  // Resolves with the done event {decision, result}; throws on any failure
  // so callers can fall back to the buffered /route endpoint.
  async routeStream(payload, handlers = {}) {
    if (LOCAL_MODE) return localApi.routeStream(payload, handlers);
    let res;
    try {
      res = await fetch(BASE + '/route/stream', {
        method: 'POST',
        headers: buildHeaders(),
        body: JSON.stringify(payload),
      });
    } catch {
      throw new Error('Cannot reach the backend streaming endpoint.');
    }
    if (!res.ok || !res.body) throw new Error(`Streaming failed (${res.status})`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    let doneEvent = null;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const line = chunk.split('\n').find((l) => l.startsWith('data: '));
        if (!line) continue;
        let evt;
        try { evt = JSON.parse(line.slice(6)); } catch { continue; }
        if (evt.type === 'decision') handlers.onDecision?.(evt);
        else if (evt.type === 'token') handlers.onToken?.(evt.text || '');
        else if (evt.type === 'reset') handlers.onReset?.();
        else if (evt.type === 'done') doneEvent = evt;
        else if (evt.type === 'error') throw new Error(evt.detail || 'stream error');
      }
    }
    if (!doneEvent) throw new Error('stream ended without result');
    return doneEvent;
  },
};
