// Tests for Switchboard. Run with `npm test` (node --test). No dependencies.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { normalise, tokenize, termCounts, unpackModel } from './core.js';
import { loadRouter, createApp } from './server.js';

const router = await loadRouter();
const golden = JSON.parse(await readFile(new URL('./golden.json', import.meta.url), 'utf8'));

test('normalise strips accents and case', () => {
  assert.equal(normalise('Café RÉSUMÉ'), 'cafe resume');
});

test('tokenize splits on punctuation and keeps numbers', () => {
  assert.deepEqual(tokenize("what's my balance, 2 days ago?"), ['what', 's', 'my', 'balance', '2', 'days', 'ago']);
});

test('termCounts builds unigrams and bigrams', () => {
  const c = termCounts('cancel my card');
  assert.equal(c.get('cancel'), 1);
  assert.equal(c.get('cancel my'), 1);
  assert.equal(c.get('card'), 1);
  assert.equal(c.size, 5);
});

test('vectorize returns an L2-normalised sparse vector', () => {
  const { idx, val } = router.vectorize('how much did i spend at whole foods last month');
  assert.ok(idx.length > 5);
  const norm = Math.sqrt(val.reduce((s, v) => s + v * v, 0));
  assert.ok(Math.abs(norm - 1) < 1e-9);
});

test('probabilities are a distribution over the 150 intents', () => {
  const p = router.probabilities('change the pin on my debit card');
  assert.equal(p.length, 150);
  const sum = p.reduce((s, v) => s + v, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9);
  assert.ok(Math.min(...p) >= 0);
});

test('predict returns a sorted top-3 and a decision consistent with the threshold', () => {
  const r = router.predict('what is my account balance');
  assert.equal(r.top.length, 3);
  assert.ok(r.top[0].probability >= r.top[1].probability);
  assert.ok(r.top[1].probability >= r.top[2].probability);
  assert.equal(r.intent, r.top[0].intent);
  assert.equal(r.decision, r.confidence >= router.threshold ? 'auto_route' : 'escalate');
  assert.equal(r.threshold, 0.59);
});

test('known messages land on the right intent', () => {
  const cases = [
    ['what is my account balance', 'balance'],
    ['change my pin number', 'pin_change'],
    ['book a table for two tomorrow at seven', 'restaurant_reservation'],
    ['what is the exchange rate for euros', 'exchange_rate'],
    ['turn on the lights in the living room', 'smart_home'],
    ['where is my package', 'order_status'],
  ];
  for (const [text, expected] of cases) {
    assert.equal(router.predict(text).intent, expected, text);
  }
});

test('an ambiguous message is escalated rather than mis-filed', () => {
  const r = router.predict('my card was stolen and i need a new one');
  assert.equal(r.decision, 'escalate');
  assert.ok(r.confidence < router.threshold);
});

test('a message with nothing to learn from is escalated', () => {
  const r = router.predict('zzqx vrutal plimbersnorf');
  assert.equal(r.decision, 'escalate');
  assert.ok(r.confidence < router.threshold);
});

test('predictions are deterministic', () => {
  assert.deepEqual(router.predict('where is my package'), router.predict('where is my package'));
});

test('the JavaScript implementation matches the Python model it was exported from', () => {
  let labelAgree = 0;
  let decisionAgree = 0;
  let confDiff = 0;
  for (const row of golden) {
    const r = router.predict(row.text, { k: 1 });
    if (r.intent === row.pred) labelAgree += 1;
    if (r.decision === row.decision) decisionAgree += 1;
    confDiff += Math.abs(r.confidence - row.confidence);
  }
  const n = golden.length;
  assert.equal(n, 400);
  assert.ok(labelAgree / n >= 0.99, `label agreement ${labelAgree}/${n}`);
  assert.ok(decisionAgree / n >= 0.99, `decision agreement ${decisionAgree}/${n}`);
  assert.ok(confDiff / n < 0.01, `mean confidence difference ${confDiff / n}`);
});

test('the exported model files are internally consistent', () => {
  assert.equal(router.labels.length, 150);
  assert.equal(router.featureCount, 12000);
  assert.equal(router.weights.length, 150 * 12000);
  const m = router.metrics;
  for (const key of ['test_accuracy', 'test_macro_f1', 'test_auto_route_precision', 'oos_auroc']) {
    assert.ok(m[key] > 0 && m[key] <= 1, key);
  }
  assert.ok(m.temperature > 0 && m.threshold > 0 && m.threshold < 1);
});

test('unpackModel rejects a file that is not a model', () => {
  assert.throws(() => unpackModel({ labels: [], scale: [], bias: [] }, new Uint8Array([1, 2, 3, 4, 0, 0, 0, 0])), /magic/);
});

test('HTTP API: health, model card and intents', async () => {
  const server = createApp(router);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const h = await (await fetch(`${base}/api/health`)).json();
    assert.equal(h.status, 'ok');
    assert.equal(h.model.intents, 150);
    const card = await (await fetch(`${base}/api/model`)).json();
    assert.equal(card.metrics.test_accuracy, 0.91);
    assert.match(card.dataset, /CLINC150/);
    assert.ok(card.licences.some((l) => /CC BY 3.0/.test(l.licence)));
    const intents = await (await fetch(`${base}/api/intents`)).json();
    assert.equal(intents.count, 150);
    assert.ok(intents.intents.includes('balance'));
  } finally {
    server.close();
  }
});

test('HTTP API: routing one message and rejecting bad input', async () => {
  const server = createApp(router);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const post = (p, body) =>
    fetch(`${base}${p}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: typeof body === 'string' ? body : JSON.stringify(body) });
  try {
    const ok = await post('/api/route', { text: 'what is my account balance' });
    assert.equal(ok.status, 200);
    const body = await ok.json();
    assert.equal(body.intent, 'balance');
    assert.equal(body.decision, 'auto_route');
    assert.equal((await post('/api/route', { text: '   ' })).status, 400);
    assert.equal((await post('/api/route', 'not json')).status, 400);
    assert.equal((await post('/api/route', {})).status, 400);
    assert.equal((await fetch(`${base}/api/nope`)).status, 404);
    assert.equal((await fetch(`${base}/api/route`)).status, 404);
  } finally {
    server.close();
  }
});

test('HTTP API: JSON null and non-object bodies are client errors on every prediction route', async (t) => {
  const server = createApp(router);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  for (const path of ['route', 'batch', 'route/batch']) {
    for (const body of ['null', 'false', '42', '[]', '"message"']) {
      const res = await fetch(`http://127.0.0.1:${server.address().port}/api/${path}`, {
        method: 'POST', headers: { 'content-type': 'application/json' }, body,
      });
      assert.equal(res.status, 400, path + ' ' + body);
      assert.equal((await res.json()).error.code, 'invalid_request');
    }
  }
});

test('HTTP API: validation finishes before scoring any item in an invalid batch', async (t) => {
  let calls = 0;
  const server = createApp({ predict(text) { calls += 1; return router.predict(text); } });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const messages = [...Array(199).fill({ text: 'book a table' }), { text: ' ' }];
  const res = await fetch(`http://127.0.0.1:${server.address().port}/api/batch`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ messages }),
  });
  assert.equal(res.status, 400);
  assert.match((await res.json()).error.message, /messages\[199\]/);
  assert.equal(calls, 0);
});

test('HTTP API: the single-segment batch alias returns the same summary', async () => {
  const server = createApp(router);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const res = await fetch(`${base}/api/batch`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ messages: ['what is my account balance', 'zzqx vrutal plimbersnorf'] }),
    });
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.count, 2);
    assert.equal(body.items[0].intent, 'balance');
    assert.equal(body.items[1].decision, 'escalate');
  } finally {
    server.close();
  }
});

test('HTTP API: batch routing reports an honest summary', async () => {
  const server = createApp(router);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const res = await fetch(`${base}/api/route/batch`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ messages: ['what is my account balance', 'cancel my debit card', 'zzqx vrutal plimbersnorf'] }),
    });
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.equal(body.count, 3);
    assert.equal(body.summary.auto_routed + body.summary.escalated, 3);
    assert.equal(body.items[2].decision, 'escalate');
    const bad = await fetch(`${base}/api/route/batch`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ messages: [] }),
    });
    assert.equal(bad.status, 400);
  } finally {
    server.close();
  }
});

test('HTTP API: serves the demo page and the model file', async () => {
  const server = createApp(router);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const page = await fetch(`${base}/`);
    assert.equal(page.status, 200);
    assert.match(await page.text(), /Switchboard/);
    const model = await fetch(`${base}/model.bin`);
    assert.equal(model.status, 200);
    assert.equal((await model.arrayBuffer()).byteLength, 1848012);
    const escape = await fetch(`${base}/%2e%2e/%2e%2e/etc/passwd`);
    assert.ok([403, 404].includes(escape.status), `traversal returned ${escape.status}`);
  } finally {
    server.close();
  }
});
