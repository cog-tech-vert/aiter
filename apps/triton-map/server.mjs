import express from 'express';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { fetchSnapshot, persistSnapshot } from './sync.mjs';

const root = fileURLToPath(new URL('.', import.meta.url));
const cache = resolve(root, '.cache');
let snapshot;
try { snapshot = JSON.parse(await readFile(resolve(cache, 'snapshot.json'), 'utf8')); }
catch { snapshot = JSON.parse(await readFile(resolve(root, 'data/snapshot.json'), 'utf8')); }
let refreshing = null;
let lastAttempt = 0;
let refreshError = null;

async function refresh() {
  if (refreshing) return refreshing;
  if (Date.now() - lastAttempt < 60000) return;
  lastAttempt = Date.now();
  refreshing = (async () => {
    try {
      const next = await fetchSnapshot();
      await persistSnapshot(next, cache);
      snapshot = next;
      refreshError = null;
    } catch {
      refreshError = 'GitHub refresh unavailable. Showing the last successful snapshot.';
      console.error(refreshError);
    } finally { refreshing = null; }
  })();
  return refreshing;
}

const app = express();
app.disable('x-powered-by');
app.use((_req, res, next) => { res.set('X-Content-Type-Options', 'nosniff'); next(); });
const respond = (_req, res) => res.set('Cache-Control', 'no-store').json({ ...snapshot, refreshing: Boolean(refreshing), refreshError });
app.get('/api/issues', respond);
app.post('/api/refresh', async (req, res) => { await refresh(); respond(req, res); });
app.get('/api/health', (_req, res) => res.json({ ok: true, updatedAt: snapshot.updatedAt }));
app.use(express.static(resolve(root, 'dist')));
app.get('/{*path}', (_req, res) => res.sendFile(resolve(root, 'dist/index.html')));
const port = Number(process.env.PORT || 4173);
app.listen(port, '0.0.0.0', () => console.log(`aiter Triton map ready on ${port}`));
void refresh();
setInterval(() => void refresh(), 15 * 60 * 1000).unref();
