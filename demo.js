import { Tokenizer } from './tokenizer.js';
import { GPT2, LIMITS } from './engine.js';

const $ = id => document.getElementById(id);
const btn = $('run'), status = $('status'), out = $('out'), promptEl = $('prompt');
const stat = { pre: $('s-pre'), dec: $('s-dec'), gpu: $('s-gpu') };
const NEW_TOKENS = 200;
let model = null, tok = null, running = false;

const fmt = n => n >= 100 ? Math.round(n).toLocaleString('en-US') : n.toFixed(1);

if (!navigator.gpu) {
  btn.disabled = true;
  status.textContent = 'WebGPU is not available in this browser.';
}

// Keep the weights in the browser's Cache Storage so later visits skip the download.
async function cached(url) {
  let c = null;
  try { c = await caches.open('gpt2-weights-v2'); const hit = await c.match(url); if (hit) return hit; } catch (e) { c = null; }
  const r = await fetch(url);
  if (c && r.ok) c.put(url, r.clone()).catch(() => {});
  return r;
}

async function load() {
  btn.disabled = true;
  const base = new URL('./', import.meta.url);
  const [vocab, merges, man] = await Promise.all([
    fetch(new URL('vocab.json', base)).then(r => r.json()),
    fetch(new URL('merges.txt', base)).then(r => r.text()),
    fetch(new URL('weights/manifest.json', base)).then(r => r.json()),
  ]);
  tok = new Tokenizer(vocab, merges);
  const buf = new Uint8Array(man.total);
  let got = 0;
  const shardSize = 24 * 1024 * 1024;
  await Promise.all(man.shards.map(async (name, i) => {
    const r = await cached(new URL('weights/' + name, base));
    const reader = r.body.getReader();
    let o = i * shardSize;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf.set(value, o); o += value.length; got += value.length;
      status.textContent = `Downloading weights… ${Math.round(100 * got / man.total)}%`;
    }
  }));
  status.textContent = 'Compiling kernels…';
  model = await GPT2.create(buf.buffer, man);
  status.textContent = 'Warming up\u2026';
  for await (const _ of model.generate([LIMITS.EOT], { maxNew: 2, batch: 1, temp: 0 })) {}
  const info = model.adapter.info || {};
  stat.gpu.textContent = info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'unknown';
  status.textContent = 'Ready.';
  btn.textContent = 'Generate';
  btn.disabled = false;
}

async function generate() {
  running = true;
  btn.textContent = 'Stop';
  let ids = tok.encode(promptEl.value);
  if (ids.length === 0) ids = [LIMITS.EOT];
  out.textContent = '';
  const shown = document.createElement('span'); shown.className = 'p';
  shown.textContent = promptEl.value; out.append(shown);
  const gen = document.createElement('span'); out.append(gen);
  const dec = new TextDecoder();
  stat.pre.textContent = stat.dec.textContent = '\u2026';

  let n = 0, t0 = 0, first = true;
  const onPrefill = ms => { stat.pre.textContent = Math.round(ms) + ' ms'; };
  for await (const toks of model.generate(ids, { maxNew: NEW_TOKENS, onPrefill })) {
    let end = false, text = '';
    for (const t of toks) {
      if (t === LIMITS.EOT) { end = true; break; }
      text += dec.decode(tok.bytes(t), { stream: true });
    }
    gen.textContent += text;
    if (first) { first = false; t0 = performance.now(); }
    else { n += toks.length; stat.dec.textContent = fmt(n / ((performance.now() - t0) / 1000)); }
    if (end) model.stop();
  }
  gen.textContent += dec.decode();
  running = false;
  btn.textContent = 'Generate';
}

// Start downloading as soon as the page opens, unless the visitor is saving data or on cellular.
let loading = null;
const startLoad = () => loading ??= load();
const conn = navigator.connection;
if (navigator.gpu && !(conn && (conn.saveData || conn.type === 'cellular' || /2g|3g/.test(conn.effectiveType || '')))) {
  startLoad().catch(fail);
}

function fail(e) {
  console.error(e);
  status.textContent = e.message === 'no-webgpu' ? 'WebGPU is not available in this browser.' : 'Something went wrong: ' + e.message;
  running = false; loading = null; btn.disabled = false;
  btn.textContent = model ? 'Generate' : 'Load model';
}

btn.addEventListener('click', async () => {
  try {
    if (!model) return await startLoad();
    if (running) { model.stop(); return; }
    await generate();
  } catch (e) { fail(e); }
});
