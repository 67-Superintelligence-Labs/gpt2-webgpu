// GPT-2 small on WebGPU.
// int4 transformer weights (fp16 scale per 32 rows), int8 embedding, fp32 math, KV cache.
// Decode runs entirely on the GPU: each step samples its token on the GPU and the next
// step reads it from there, so many steps go out in one submission with no CPU round trip.
const D = 768, H = 12, L = 12, F = 3072, V = 50257, VP = 50260, CTX = 1024;
export const MAXM = 512;
const SLOT = 256;
const KV4 = L * CTX * D / 4; // V half of the KV buffer starts here (in vec4s)

const COMMON = /* wgsl */`
struct P { M: u32, N: u32, K: u32, flags: u32, pos0: u32, layer: u32, xrow: u32, dyn: u32 };
struct S { pos: u32, seed: u32, a: u32, b: u32 };
@group(0) @binding(0) var<uniform> p: P;
fn i8(w: u32, j: u32) -> f32 { return f32(bitcast<i32>(w << (24u - 8u * j)) >> 24u); }
fn unpack(w: u32) -> vec4f { return vec4f(i8(w, 0u), i8(w, 1u), i8(w, 2u), i8(w, 3u)); }
fn i4(w: u32, j: u32) -> f32 { return f32(bitcast<i32>(w << (28u - 4u * j)) >> 28u); }
fn lo4(w: u32) -> vec4f { return vec4f(i4(w, 0u), i4(w, 1u), i4(w, 2u), i4(w, 3u)); }
fn hi4(w: u32) -> vec4f { return vec4f(i4(w, 4u), i4(w, 5u), i4(w, 6u), i4(w, 7u)); }
fn gelu(v: f32) -> f32 { let u = clamp(0.7978845608 * (v + 0.044715 * v * v * v), -15.0, 15.0); return 0.5 * v * (1.0 + tanh(u)); }
`;

// Token embedding + position embedding. Tokens come from the on-GPU token list.
const EMBED = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> st: S;
@group(0) @binding(2) var<storage, read> gen: array<u32>;
@group(0) @binding(3) var<storage, read> wq: array<u32>;
@group(0) @binding(4) var<storage, read> ws: array<f32>;
@group(0) @binding(5) var<storage, read> wpe: array<f32>;
@group(0) @binding(6) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= p.M * ${D}u) { return; }
  let r = i / ${D}u; let k = i % ${D}u;
  let pos = select(p.pos0, st.pos, p.dyn != 0u) + r;
  let t = gen[pos];
  x[i] = i8(wq[(k / 4u) * ${VP}u + t], k % 4u) * ws[t] + wpe[pos * ${D}u + k];
}`;

// Prefill only: LayerNorm over each row. ln holds gain then bias.
const LAYERNORM = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ln: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;
fn total(v: f32, t: u32) -> f32 {
  red[t] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { red[t] += red[t + s]; } workgroupBarrier(); }
  let out = red[0]; workgroupBarrier(); return out;
}
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  if (wg.x >= p.M) { return; }
  let base = wg.x * ${D}u;
  var v: array<f32, 3>;
  var s = 0.0;
  for (var j = 0u; j < 3u; j++) { v[j] = x[base + t + j * 256u]; s += v[j]; }
  let mean = total(s, t) / ${D}.0;
  var q = 0.0;
  for (var j = 0u; j < 3u; j++) { let d = v[j] - mean; q += d * d; }
  let rstd = inverseSqrt(total(q, t) / ${D}.0 + 1e-5);
  for (var j = 0u; j < 3u; j++) { let k = t + j * 256u; y[base + k] = (v[j] - mean) * rstd * ln[k] + ln[${D}u + k]; }
}`;

// Prefill matmul: y[M,N] (=|+=) act(x[M,K] @ W + b). 64 columns x 4 K-splits per workgroup, 8 rows each.
// bits 8: int8 weights, one f32 scale per column. bits 4: int4, 8 per word, fp16 scale per 32 rows of K.
// flags: 1 bias, 2 GELU, 4 add into y.
const MATMUL = bits => COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> wq: array<u32>;
@group(0) @binding(3) var<storage, read> ws: array<${bits === 8 ? 'f32' : 'u32'}>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 2048>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let lx = t % 64u; let ks = t / 64u;
  let n = wg.x * 64u + lx; let r0 = wg.y * 8u;
  let rows = min(8u, p.M - r0); let K4 = p.K / 4u;
  var acc: array<f32, 8>;
  if (n < p.N) {${bits === 8 ? `
    for (var kb = ks; kb < K4; kb += 4u) {
      let w = unpack(wq[kb * p.N + n]);
      for (var r = 0u; r < rows; r++) { acc[r] += dot(x[(p.xrow + r0 + r) * K4 + kb], w); }
    }` : `
    for (var kb = ks; kb < p.K / 8u; kb += 4u) {
      let wv = wq[kb * p.N + n];
      let a = lo4(wv); let b = hi4(wv);
      let sc = unpack2x16float(ws[(kb / 4u) * (p.N / 2u) + n / 2u])[n % 2u];
      for (var r = 0u; r < rows; r++) {
        let xi = (p.xrow + r0 + r) * K4 + 2u * kb;
        acc[r] += (dot(x[xi], a) + dot(x[xi + 1u], b)) * sc;
      }
    }`}
  }
  for (var r = 0u; r < 8u; r++) { red[(ks * 8u + r) * 64u + lx] = acc[r]; }
  workgroupBarrier();
  if (n >= p.N) { return; }
  for (var r = ks; r < rows; r += 4u) {
    var v = red[r * 64u + lx] + red[(8u + r) * 64u + lx] + red[(16u + r) * 64u + lx] + red[(24u + r) * 64u + lx];
    ${bits === 8 ? 'v *= ws[n];' : ''}
    if ((p.flags & 1u) != 0u) { v += bias[n]; }
    if ((p.flags & 2u) != 0u) { v = gelu(v); }
    let o = (r0 + r) * p.N + n;
    if ((p.flags & 4u) != 0u) { y[o] += v; } else { y[o] = v; }
  }
}`;

// Decode matrix-vector product for one row. Each thread owns 4 adjacent columns and reads their
// weights as one 16-byte load; 8 column groups x 32 K-splits per workgroup.
// flags: 1 bias, 2 GELU, 4 add into y, 8 LayerNorm the input first (ln = gain, bias),
//        16 also write K and V into the cache (the QKV projection).
const GEMV = bits => COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> st: S;
@group(0) @binding(2) var<storage, read> x: array<vec4f>;
@group(0) @binding(3) var<storage, read> wq: array<vec4u>;
@group(0) @binding(4) var<storage, read> ws: array<${bits === 8 ? 'vec4f' : 'u32'}>;
@group(0) @binding(5) var<storage, read> bias: array<vec4f>;
@group(0) @binding(6) var<storage, read> ln: array<f32>;
@group(0) @binding(7) var<storage, read_write> kv: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> y: array<vec4f>;
var<workgroup> xs: array<vec4f, ${D / 4}>;
var<workgroup> red: array<vec4f, 256>;
var<workgroup> rs: array<f32, 256>;
fn total(v: f32, t: u32) -> f32 {
  rs[t] = v; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { rs[t] += rs[t + s]; } workgroupBarrier(); }
  let out = rs[0]; workgroupBarrier(); return out;
}
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let useLN = (p.flags & 8u) != 0u;
  if (useLN) {
    var v = vec4f(0.0);
    if (t < ${D / 4}u) { v = x[t]; }
    let mean = total(v.x + v.y + v.z + v.w, t) / ${D}.0;
    var d = v - vec4f(mean);
    if (t >= ${D / 4}u) { d = vec4f(0.0); }
    let rstd = inverseSqrt(total(dot(d, d), t) / ${D}.0 + 1e-5);
    if (t < ${D / 4}u) {
      let k = t * 4u;
      xs[t] = d * rstd * vec4f(ln[k], ln[k + 1u], ln[k + 2u], ln[k + 3u])
            + vec4f(ln[${D}u + k], ln[${D}u + k + 1u], ln[${D}u + k + 2u], ln[${D}u + k + 3u]);
    }
    workgroupBarrier();
  }
  let cg = t % 8u; let ks = t / 8u;
  let N4 = p.N / 4u; let K4 = p.K / 4u;
  let n4 = wg.x * 8u + cg;
  var acc = vec4f(0.0);
  if (n4 < N4) {${bits === 8 ? `
    for (var kb = ks; kb < K4; kb += 32u) {
      var xv: vec4f;
      if (useLN) { xv = xs[kb]; } else { xv = x[kb]; }
      let w = wq[kb * N4 + n4];
      acc += vec4f(dot(xv, unpack(w.x)), dot(xv, unpack(w.y)), dot(xv, unpack(w.z)), dot(xv, unpack(w.w)));
    }` : `
    for (var kb = ks; kb < p.K / 8u; kb += 32u) {
      var xa: vec4f; var xb: vec4f;
      if (useLN) { xa = xs[2u * kb]; xb = xs[2u * kb + 1u]; } else { xa = x[2u * kb]; xb = x[2u * kb + 1u]; }
      let w = wq[kb * N4 + n4];
      let si = (kb / 4u) * (p.N / 2u) + 2u * n4;
      let sc = vec4f(unpack2x16float(ws[si]), unpack2x16float(ws[si + 1u]));
      acc += vec4f(dot(xa, lo4(w.x)) + dot(xb, hi4(w.x)), dot(xa, lo4(w.y)) + dot(xb, hi4(w.y)),
                   dot(xa, lo4(w.z)) + dot(xb, hi4(w.z)), dot(xa, lo4(w.w)) + dot(xb, hi4(w.w))) * sc;
    }`}
  }
  red[ks * 8u + cg] = acc;
  workgroupBarrier();
  if (t >= 8u) { return; }
  let o4 = wg.x * 8u + t;
  if (o4 >= N4) { return; }
  var v = vec4f(0.0);
  for (var k = 0u; k < 32u; k++) { v += red[k * 8u + t]; }
  ${bits === 8 ? 'v *= ws[o4];' : ''}
  if ((p.flags & 1u) != 0u) { v += bias[o4]; }
  if ((p.flags & 2u) != 0u) { v = vec4f(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w)); }
  if ((p.flags & 4u) != 0u) { y[o4] += v; } else { y[o4] = v; }
  if ((p.flags & 16u) != 0u && o4 >= ${D / 4}u) {
    let row = (p.layer * ${CTX}u + st.pos) * ${D / 4}u;
    if (o4 < ${D / 2}u) { kv[row + o4 - ${D / 4}u] = v; } else { kv[${KV4}u + row + o4 - ${D / 2}u] = v; }
  }
}`;

// Prefill only: copy K and V rows into the cache.
const KVWRITE = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read_write> kv: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= p.M * ${D}u) { return; }
  let r = i / ${D}u; let c = i % ${D}u;
  let o = (p.layer * ${CTX}u + p.pos0 + r) * ${D}u + c;
  kv[o] = qkv[r * ${3 * D}u + ${D}u + c];
  kv[${KV4 * 4}u + o] = qkv[r * ${3 * D}u + ${2 * D}u + c];
}`;

// Causal attention over the cache: one workgroup of 256 threads per (head, query row).
const ATTN = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read> st: S;
@group(0) @binding(2) var<storage, read> qkv: array<f32>;
@group(0) @binding(3) var<storage, read> kv: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;
var<workgroup> q: array<vec4f, 16>;
var<workgroup> sc: array<f32, ${CTX}>;
var<workgroup> red: array<f32, 256>;
var<workgroup> red4: array<vec4f, 256>;
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let h = wg.x; let r = wg.y;
  let T = select(p.pos0, st.pos, p.dyn != 0u) + r + 1u;
  let cbase = p.layer * ${CTX}u;
  if (t < 16u) {
    let b = r * ${3 * D}u + h * 64u + t * 4u;
    q[t] = vec4f(qkv[b], qkv[b + 1u], qkv[b + 2u], qkv[b + 3u]) * 0.125;
  }
  workgroupBarrier();
  var mx = -1e30;
  for (var j = t; j < T; j += 256u) {
    let kb = (cbase + j) * ${D / 4}u + h * 16u;
    var s = 0.0;
    for (var d = 0u; d < 16u; d++) { s += dot(q[d], kv[kb + d]); }
    sc[j] = s; mx = max(mx, s);
  }
  red[t] = mx; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { red[t] = max(red[t], red[t + s]); } workgroupBarrier(); }
  mx = red[0]; workgroupBarrier();
  var sm = 0.0;
  for (var j = t; j < T; j += 256u) { let e = exp(sc[j] - mx); sc[j] = e; sm += e; }
  red[t] = sm; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { red[t] += red[t + s]; } workgroupBarrier(); }
  let inv = 1.0 / red[0];
  // 16 dimension groups (vec4) x 16 position partitions
  let dg = t % 16u; let pp = t / 16u;
  var acc = vec4f(0.0);
  for (var j = pp; j < T; j += 16u) { acc += sc[j] * kv[${KV4}u + (cbase + j) * ${D / 4}u + h * 16u + dg]; }
  red4[t] = acc;
  workgroupBarrier();
  if (t < 16u) {
    var v = vec4f(0.0);
    for (var k = 0u; k < 16u; k++) { v += red4[k * 16u + t]; }
    v *= inv;
    let ob = r * ${D}u + h * 64u + t * 4u;
    o[ob] = v.x; o[ob + 1u] = v.y; o[ob + 2u] = v.z; o[ob + 3u] = v.w;
  }
}`;

// Pick the next token on the GPU and append it to the token list.
// N = temperature bits, K = ln(min-p) bits. Temperature 0 means greedy.
// Sampling keeps tokens with probability >= min-p x the top token's, then uses the Gumbel-max trick.
const SAMPLE = COMMON + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> st: S;
@group(0) @binding(2) var<storage, read_write> gen: array<u32>;
@group(0) @binding(3) var<storage, read> logits: array<f32>;
var<workgroup> rv: array<f32, 256>;
var<workgroup> ri: array<u32, 256>;
var<workgroup> cur: u32;
fn hash(x0: u32) -> u32 { var x = x0 * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { cur = select(p.pos0 + p.M - 1u, st.pos, p.dyn != 0u); }
  let temp = bitcast<f32>(p.N); let lnminp = bitcast<f32>(p.K);
  var mx = -1e30;
  for (var i = t; i < ${V}u; i += 256u) { mx = max(mx, logits[i]); }
  rv[t] = mx; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { rv[t] = max(rv[t], rv[t + s]); } workgroupBarrier(); }
  mx = rv[0]; let pos = cur; workgroupBarrier();
  let seed = hash(st.seed ^ hash(pos));
  var bv = -1e30; var bi = 0u;
  for (var i = t; i < ${V}u; i += 256u) {
    let l = logits[i];
    var sc = l;
    if (temp > 0.0) {
      if (l < mx + temp * lnminp) { continue; }
      let u = (f32(hash(seed ^ (i * 2654435761u)) >> 8u) + 0.5) / 16777216.0;
      sc = l / temp - log(-log(u));
    }
    if (sc > bv) { bv = sc; bi = i; }
  }
  rv[t] = bv; ri[t] = bi; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (t < s && (rv[t + s] > rv[t] || (rv[t + s] == rv[t] && ri[t + s] < ri[t]))) { rv[t] = rv[t + s]; ri[t] = ri[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) { gen[pos + 1u] = ri[0]; st.pos = pos + 1u; }
}`;

export class GPT2 {
  static async create(weightsBuf, manifest) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no-webgpu');
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024),
      },
    });
    if (device.limits.maxStorageBufferBindingSize < 64 * 1024 * 1024) throw new Error('limits');
    const m = new GPT2(); m.adapter = adapter; m.device = device;
    m.init(weightsBuf, manifest);
    return m;
  }

  init(buf, manifest) {
    const dev = this.device, S = GPUBufferUsage.STORAGE, C = GPUBufferUsage.COPY_DST, R = GPUBufferUsage.COPY_SRC;
    const w = this.w = {};
    for (const [name, t] of Object.entries(manifest.tensors)) {
      const b = dev.createBuffer({ size: Math.max(16, Math.ceil(t.bytes / 16) * 16), usage: S | C });
      dev.queue.writeBuffer(b, 0, buf, t.offset, t.bytes);
      w[name] = b;
    }
    const act = n => dev.createBuffer({ size: Math.ceil(n / 4) * 16, usage: S | C | R });
    this.a = {
      st: act(4), gen: act(CTX + 64), x: act(MAXM * D), h: act(MAXM * D), qkv: act(MAXM * 3 * D), att: act(MAXM * D),
      fc: act(MAXM * F), kv: act(2 * L * CTX * D), logits: act(VP), dummy: act(4),
    };
    this.params = dev.createBuffer({ size: 256 * SLOT, usage: GPUBufferUsage.UNIFORM | C });
    this.pdata = new Uint32Array(256 * SLOT / 4);
    const pipe = code => dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    this.P = { embed: pipe(EMBED), ln: pipe(LAYERNORM), mm: pipe(MATMUL(4)), mm8: pipe(MATMUL(8)), gemv: pipe(GEMV(4)), gemv8: pipe(GEMV(8)), kv: pipe(KVWRITE), attn: pipe(ATTN), sample: pipe(SAMPLE) };
    this.slot = 0;
    this.prefill = this.buildPrefill();
    this.decode = this.buildDecode();
    this.reads = [0, 1, 2].map(() => dev.createBuffer({ size: 4 * 64, usage: GPUBufferUsage.MAP_READ | C }));
  }

  op(ops, kind, bufs, grid, set) {
    const s = this.slot++;
    const entries = [{ binding: 0, resource: { buffer: this.params, offset: s * SLOT, size: 32 } }]
      .concat(bufs.map((b, i) => ({ binding: i + 1, resource: { buffer: b } })));
    ops.push({ pipe: this.P[kind], bg: this.device.createBindGroup({ layout: this.P[kind].getBindGroupLayout(0), entries }), grid, set, slot: s });
  }

  buildPrefill() {
    const ops = [], w = this.w, a = this.a, ceil = (x, y) => Math.ceil(x / y);
    const op = (...args) => this.op(ops, ...args);
    const mm = (xb, name, N, K, yb, flags) => op('mm',
      [xb, w[name + '.q'], w[name + '.s'], (flags & 1) ? w[name.replace('weight', 'bias')] : a.dummy, yb],
      s => [ceil(N, 64), ceil(s.M, 8)], s => [s.M, N, K, flags, 0, 0, 0, 0]);
    op('embed', [a.st, a.gen, w['wte.q'], w['wte.s'], w['wpe'], a.x], s => [ceil(s.M * D, 256)], s => [s.M, 0, 0, 0, s.pos0, 0, 0, 0]);
    for (let i = 0; i < L; i++) {
      const pfx = `h.${i}.`;
      op('ln', [a.x, w[pfx + 'ln_1'], a.h], s => [s.M], s => [s.M]);
      mm(a.h, pfx + 'attn.c_attn.weight', 3 * D, D, a.qkv, 1);
      op('kv', [a.qkv, a.kv], s => [ceil(s.M * D, 256)], s => [s.M, 0, 0, 0, s.pos0, i, 0, 0]);
      op('attn', [a.st, a.qkv, a.kv, a.att], s => [H, s.M], s => [s.M, 0, 0, 0, s.pos0, i, 0, 0]);
      mm(a.att, pfx + 'attn.c_proj.weight', D, D, a.x, 1 | 4);
      op('ln', [a.x, w[pfx + 'ln_2'], a.h], s => [s.M], s => [s.M]);
      mm(a.h, pfx + 'mlp.c_fc.weight', F, D, a.fc, 1 | 2);
      mm(a.fc, pfx + 'mlp.c_proj.weight', D, F, a.x, 1 | 4);
    }
    op('ln', [a.x, w['ln_f'], a.h], s => [s.M], s => [s.M]);
    op('mm8', [a.h, w['wte.q'], w['wte.s'], a.dummy, a.logits], () => [ceil(VP, 64), 1], s => [1, VP, D, 0, 0, 0, s.M - 1, 0]);
    op('sample', [a.st, a.gen, a.logits], () => [1], s => [s.M, s.temp, s.lnminp, 0, s.pos0, 0, 0, 0]);
    return ops;
  }

  // One decode step, all positions read from the GPU-side state: 63 dispatches.
  buildDecode() {
    const ops = [], w = this.w, a = this.a, ceil = (x, y) => Math.ceil(x / y);
    const op = (...args) => this.op(ops, ...args);
    const gemv = (xb, name, N, K, yb, flags, ln, layer = 0) => op('gemv',
      [a.st, xb, w[name + '.q'], w[name + '.s'], (flags & 1) ? w[name.replace('weight', 'bias')] : a.dummy, ln || a.dummy, a.kv, yb],
      () => [ceil(N / 4, 8)], () => [1, N, K, flags, 0, layer, 0, 1]);
    op('embed', [a.st, a.gen, w['wte.q'], w['wte.s'], w['wpe'], a.x], () => [ceil(D, 256)], () => [1, 0, 0, 0, 0, 0, 0, 1]);
    for (let i = 0; i < L; i++) {
      const pfx = `h.${i}.`;
      gemv(a.x, pfx + 'attn.c_attn.weight', 3 * D, D, a.qkv, 1 | 8 | 16, w[pfx + 'ln_1'], i);
      op('attn', [a.st, a.qkv, a.kv, a.att], () => [H, 1], () => [1, 0, 0, 0, 0, i, 0, 1]);
      gemv(a.att, pfx + 'attn.c_proj.weight', D, D, a.x, 1 | 4);
      gemv(a.x, pfx + 'mlp.c_fc.weight', F, D, a.fc, 1 | 2 | 8, w[pfx + 'ln_2']);
      gemv(a.fc, pfx + 'mlp.c_proj.weight', D, F, a.x, 1 | 4);
    }
    op('gemv8', [a.st, a.x, w['wte.q'], w['wte.s'], a.dummy, w['ln_f'], a.kv, a.logits], () => [ceil(VP / 4, 8)], () => [1, VP, D, 8, 0, 0, 0, 1]);
    op('sample', [a.st, a.gen, a.logits], () => [1], s => [1, s.temp, s.lnminp, 0, 0, 0, 0, 1]);
    return ops;
  }

  encode(pass, ops, s) {
    for (const o of ops) { pass.setPipeline(o.pipe); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid(s)); }
  }

  stop() { this.stopRequested = true; }

  // Generate after a prompt. Yields arrays of new token ids as they arrive.
  // opts: temp (0 = greedy), minp, seed, maxNew, batch (decode steps per submission), onPrefill(ms)
  async *generate(prompt, opts = {}) {
    const dev = this.device, a = this.a;
    this.stopRequested = false;
    const temp = opts.temp ?? 0.8, minp = opts.minp ?? 0.05, B = opts.batch ?? 16;
    const ids = prompt.slice(-MAXM), M = ids.length;
    const maxNew = Math.min(opts.maxNew ?? 200, CTX - M);
    const f = new Float32Array([temp, Math.log(minp)]), fb = new Uint32Array(f.buffer);
    const s = { M, pos0: 0, temp: fb[0], lnminp: fb[1] };
    for (const o of this.prefill) this.pdata.set(o.set(s), o.slot * SLOT / 4);
    for (const o of this.decode) this.pdata.set(o.set(s), o.slot * SLOT / 4);
    dev.queue.writeBuffer(this.params, 0, this.pdata, 0, this.slot * SLOT / 4);
    dev.queue.writeBuffer(a.gen, 0, new Uint32Array(ids));
    dev.queue.writeBuffer(a.st, 0, new Uint32Array([0, opts.seed ?? (Math.random() * 2 ** 32) >>> 0, 0, 0]));

    // Prefill and the first token, timed on their own.
    const t0 = performance.now();
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    this.encode(pass, this.prefill, s); pass.end();
    enc.copyBufferToBuffer(a.gen, M * 4, this.reads[0], 0, 4);
    dev.queue.submit([enc.finish()]);
    await this.reads[0].mapAsync(GPUMapMode.READ);
    const first = new Uint32Array(this.reads[0].getMappedRange().slice(0))[0];
    this.reads[0].unmap();
    opts.onPrefill?.(performance.now() - t0);
    yield [first];

    // Decode in batches of B steps with two submissions in flight.
    let next = M + 1, ri = 1, queued = 1;
    const inflight = [];
    const submit = n => {
      const e = dev.createCommandEncoder(), p = e.beginComputePass();
      for (let k = 0; k < n; k++) this.encode(p, this.decode, s);
      p.end();
      const rb = this.reads[ri++ % 3];
      e.copyBufferToBuffer(a.gen, next * 4, rb, 0, n * 4);
      dev.queue.submit([e.finish()]);
      inflight.push({ rb, n, map: rb.mapAsync(GPUMapMode.READ) });
      next += n;
    };
    for (;;) {
      while (inflight.length < 2 && queued < maxNew && !this.stopRequested) {
        const n = Math.min(B, maxNew - queued); submit(n); queued += n;
      }
      if (!inflight.length) break;
      const f0 = inflight.shift();
      await f0.map;
      const toks = Array.from(new Uint32Array(f0.rb.getMappedRange().slice(0, f0.n * 4)));
      f0.rb.unmap();
      yield toks;
    }
  }
}

export const LIMITS = { CTX, MAXM, V, EOT: 50256 };
