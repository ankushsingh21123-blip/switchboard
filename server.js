// HTTP API for Switchboard. Plain node:http with no dependencies, so `npm start`
// works on a clean clone with no install step.
import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { Router, unpackModel } from './core.js';

const root = path.dirname(fileURLToPath(import.meta.url));
const MAX_BODY = 64 * 1024;
const MAX_TEXT = 2000;

const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.md': 'text/markdown; charset=utf-8',
};

// The model files sit next to this file in a clone and in a local server. On Vercel the
// function bundle may not carry them, so fall back to the deployment's own static copies.
export async function loadRouter(dir = root) {
  try {
    const [metaRaw, packed] = await Promise.all([
      readFile(path.join(dir, 'model.json'), 'utf8'),
      readFile(path.join(dir, 'model.bin')),
    ]);
    return unpackModel(JSON.parse(metaRaw), packed);
  } catch (err) {
    // VERCEL_PROJECT_PRODUCTION_URL is the public production domain; the per-deployment
    // VERCEL_URL sits behind deployment protection, so it cannot serve these files.
    const host = process.env.VERCEL_PROJECT_PRODUCTION_URL || process.env.VERCEL_URL;
    if (err.code !== 'ENOENT' || !host) throw err;
    const base = `https://${host}`;
    const [meta, bin] = await Promise.all([
      fetch(`${base}/model.json`).then((r) => r.json()),
      fetch(`${base}/model.bin`).then((r) => r.arrayBuffer()),
    ]);
    return unpackModel(meta, new Uint8Array(bin));
  }
}

function send(res, status, body, type = 'application/json; charset=utf-8') {
  const payload = typeof body === 'string' ? body : JSON.stringify(body);
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store' });
  res.end(payload);
}

function fail(res, status, code, message) {
  send(res, status, { error: { code, message } });
}

async function readObject(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BODY) throw Object.assign(new Error('request body too large'), { status: 413 });
    chunks.push(chunk);
  }
  if (chunks.length === 0) throw Object.assign(new Error('request body is empty'), { status: 400 });
  let body;
  try {
    body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw Object.assign(new Error('request body is not valid JSON'), { status: 400 });
  }
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw Object.assign(new Error('request body must be a JSON object'), { status: 400 });
  }
  return body;
}

function checkText(value, field) {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw Object.assign(new Error(`${field} must be a non-empty string`), { status: 400 });
  }
  if (value.length > MAX_TEXT) {
    throw Object.assign(new Error(`${field} is longer than ${MAX_TEXT} characters`), { status: 400 });
  }
  return value;
}

export function createApp(router) {
  return createServer(async (req, res) => {
    const url = new URL(req.url, 'http://localhost');
    const route = `${req.method} ${url.pathname}`;
    try {
      if (route === 'GET /api/health') {
        return send(res, 200, {
          status: 'ok',
          model: { intents: router.labels.length, features: router.featureCount, threshold: router.threshold },
        });
      }
      if (route === 'GET /api/model') {
        return send(res, 200, {
          name: 'Switchboard intent router',
          task: 'single-label intent classification over 150 support intents, plus an out-of-scope decision',
          dataset: router.metrics.dataset,
          training: {
            method: 'TF-IDF (word unigrams and bigrams) + multinomial logistic regression',
            library: 'scikit-learn 1.7.2',
            export: 'int8 quantised weights, served by a dependency-free JavaScript implementation',
            features: router.featureCount,
            intents: router.labels.length,
          },
          metrics: router.metrics,
          licences: [
            { item: 'CLINC150 dataset', licence: 'CC BY 3.0', source: 'https://github.com/clinc/oos-eval' },
            { item: 'scikit-learn (training only)', licence: 'BSD-3-Clause', source: 'https://scikit-learn.org' },
          ],
        });
      }
      if (route === 'GET /api/intents') {
        return send(res, 200, { count: router.labels.length, intents: router.labels });
      }
      if (route === 'GET /api/evaluation') {
        return send(res, 200, { metrics: router.metrics });
      }
      if (route === 'POST /api/route') {
        const body = await readObject(req);
        const text = checkText(body.text, 'text');
        return send(res, 200, router.predict(text, { k: 3 }));
      }
      // /api/batch is the hosted path: Vercel's api/[...path] catch-all only matches one
      // segment, so the two-segment path below works on the local server only.
      if (route === 'POST /api/route/batch' || route === 'POST /api/batch') {
        const body = await readObject(req);
        if (!Array.isArray(body.messages) || body.messages.length === 0) {
          return fail(res, 400, 'invalid_request', 'messages must be a non-empty array');
        }
        if (body.messages.length > 200) {
          return fail(res, 400, 'invalid_request', 'messages is limited to 200 items per request');
        }
        const texts = body.messages.map((m, i) =>
          checkText(typeof m === 'string' ? m : m?.text, `messages[${i}].text`));
        const items = texts.map((text, index) => ({ index, text, ...router.predict(text, { k: 3 }) }));
        const auto = items.filter((i) => i.decision === 'auto_route').length;
        return send(res, 200, {
          count: items.length,
          summary: {
            auto_routed: auto,
            escalated: items.length - auto,
            auto_routed_share: Math.round((auto / items.length) * 10000) / 10000,
          },
          items,
        });
      }
      if (url.pathname.startsWith('/api/')) {
        return fail(res, 404, 'not_found', `no route for ${req.method} ${url.pathname}`);
      }
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        return fail(res, 405, 'method_not_allowed', `${req.method} is not allowed here`);
      }
      const rel = url.pathname === '/' ? '/index.html' : url.pathname;
      const file = path.join(root, path.normalize(rel));
      if (!file.startsWith(root)) return fail(res, 403, 'forbidden', 'path outside the project');
      const info = await stat(file).catch(() => null);
      if (!info || !info.isFile()) return fail(res, 404, 'not_found', `no file ${url.pathname}`);
      const body = await readFile(file);
      res.writeHead(200, {
        'content-type': TYPES[path.extname(file)] || 'application/octet-stream',
        'content-length': body.length,
      });
      return res.end(req.method === 'HEAD' ? undefined : body);
    } catch (err) {
      const status = err.status || 500;
      if (status === 500) console.error(err);
      return fail(res, status, status === 500 ? 'internal_error' : 'invalid_request', err.message);
    }
  });
}

export async function start(port = process.env.PORT || 3000) {
  const router = await loadRouter();
  const server = createApp(router);
  await new Promise((resolve) => server.listen(Number(port), resolve));
  console.log(`Switchboard listening on http://localhost:${server.address().port}`);
  return { server, router };
}

if (process.argv[1] && process.argv[1].endsWith('server.js')) start();
