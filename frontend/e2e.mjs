// Browser E2E smoke test: drives the real UI in Edge/Chrome (system
// install, no browser download via playwright-core) against a RUNNING
// server. Usage: npm run build && npm run e2e   (server on :8000)
// Overrides: SMOKE_BASE=http://127.0.0.1:8000  EDGE_PATH=C:\path\to\msedge.exe
import { chromium } from 'playwright-core';
import fs from 'node:fs';

const BASE = process.env.SMOKE_BASE || 'http://127.0.0.1:8000';
const CANDIDATES = [
  process.env.EDGE_PATH,
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
].filter(Boolean);
const executablePath = CANDIDATES.find((p) => fs.existsSync(p));
if (!executablePath) throw new Error('No Edge/Chrome executable found; set EDGE_PATH');

const browser = await chromium.launch({ executablePath, headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  page.setDefaultTimeout(120_000);

  // ?example=1 auto-runs the prefilled Bluewave invoice on load.
  await page.goto(BASE + '/?example=1', { waitUntil: 'domcontentloaded' });
  await page.getByText('INV-4821').first().waitFor({ state: 'visible', timeout: 120_000 });
  await page.getByText('Bluewave Logistics').first().waitFor({ state: 'visible' });
  await page.getByText('Valid', { exact: true }).waitFor({ state: 'visible' });
  await page.getByText('What happened').waitFor({ state: 'visible' });

  if (process.env.E2E_SHOT) {
    await page.screenshot({ path: process.env.E2E_SHOT, fullPage: false });
  }
  console.log(`E2E OK base=${BASE} browser=${executablePath}`);
} finally {
  await browser.close();
}
