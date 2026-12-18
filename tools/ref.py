"""NumPy GPT-2 reference. usage: ref.py model.safetensors fp32|int8 tok,tok,... ngen"""
import json, struct, sys
import numpy as np

def load(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]
    h = json.loads(f.read(n)); base = 8 + n
    data = np.memmap(path, dtype=np.uint8, mode='r'); t = {}
    for k, v in h.items():
        if k == '__metadata__': continue
        a, b = v['data_offsets']
        t[k.removeprefix('transformer.')] = np.frombuffer(data[base+a:base+b], dtype=np.float32).reshape(v['shape'])
    return t

def q(W):
    s = np.abs(W).max(axis=0) / 127.0; s[s == 0] = 1
    return np.clip(np.rint(W / s), -127, 127) * s

def q4(W, g=32):
    K, N = W.shape; Wg = W.reshape(K // g, g, N)
    s = (np.abs(Wg).max(1) / 7.0).astype(np.float16); s[s == 0] = 1; s = s.astype(np.float32)[:, None, :]
    return (np.clip(np.rint(Wg / s), -7, 7) * s).reshape(K, N)

def ln(x, g, b):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * g + b

def gelu(x): return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))

def forward(T, toks, mode):
    Q = {'int8': q, 'int4': q4}.get(mode, lambda w: w)
    wte = (q if mode != 'fp32' else (lambda w: w))(T['wte.weight'].T).T  # quantized per token row, same as the shards
    x = wte[toks] + T['wpe.weight'][:len(toks)]
    n = len(toks); mask = np.triu(np.full((n, n), -1e30), 1)
    for i in range(12):
        p = f'h.{i}.'
        h = ln(x, T[p+'ln_1.weight'], T[p+'ln_1.bias'])
        qkv = h @ Q(T[p+'attn.c_attn.weight']) + T[p+'attn.c_attn.bias']
        qq, kk, vv = np.split(qkv, 3, -1)
        heads = []
        for hd in range(12):
            s = slice(hd*64, hd*64+64)
            a = qq[:, s] @ kk[:, s].T / 8.0 + mask
            a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            heads.append(a @ vv[:, s])
        x = x + np.concatenate(heads, -1) @ Q(T[p+'attn.c_proj.weight']) + T[p+'attn.c_proj.bias']
        h = ln(x, T[p+'ln_2.weight'], T[p+'ln_2.bias'])
        x = x + gelu(h @ Q(T[p+'mlp.c_fc.weight']) + T[p+'mlp.c_fc.bias']) @ Q(T[p+'mlp.c_proj.weight']) + T[p+'mlp.c_proj.bias']
    x = ln(x, T['ln_f.weight'], T['ln_f.bias'])
    return x @ wte.T

if __name__ == '__main__':
    T = load(sys.argv[1]); mode = sys.argv[2]
    toks = [int(t) for t in sys.argv[3].split(',')]; ngen = int(sys.argv[4])
    out = []
    for _ in range(ngen):
        lg = forward(T, toks + out, mode)[-1]
        out.append(int(lg.argmax()))
    print(json.dumps({'gen': out, 'first_logits_head': forward(T, toks, mode)[-1][:5].tolist()}))
