// Smoke check against a RUNNING server (built frontend served by FastAPI):
//   npm run build && npm run smoke
// Override target with SMOKE_BASE=http://localhost:5173 (vite dev server).
const BASE = process.env.SMOKE_BASE || 'http://127.0.0.1:8000';

async function check(path, label) {
  const res = await fetch(BASE + path);
  if (!res.ok) throw new Error(`${label}: GET ${path} -> ${res.status}`);
  return res;
}

const page = await (await check('/', 'index')).text();
if (!page.includes('id="root"')) throw new Error('index: #root div missing');
const assets = [...page.matchAll(/(?:src|href)="(\.\/assets\/[^"]+)"/g)].map((m) => m[1]);
if (assets.length === 0) throw new Error('index: no built assets referenced');
for (const a of assets) await check('/' + a.replace('./', ''), `asset ${a}`);

const health = await (await check('/health', 'health')).json();
if (health.status !== 'ok') throw new Error(`health: unexpected ${JSON.stringify(health)}`);

const models = await (await check('/models', 'models')).json();
if (!Array.isArray(models) || models.length === 0) throw new Error('models: registry empty');

const news = await (await check('/news/status', 'news status')).json();
if (typeof news.available !== 'boolean') throw new Error(`news status: unexpected ${JSON.stringify(news)}`);

console.log(`SMOKE OK base=${BASE} assets=${assets.length} models=${models.length} news.available=${news.available}`);
