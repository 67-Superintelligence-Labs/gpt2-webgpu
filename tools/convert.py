"""Convert the Hugging Face GPT-2 checkpoint to packed shards for the WebGPU engine.

usage: python3 tools/convert.py model.safetensors weights

Transformer matrices are int4 (see quant4); the tied embedding is int8, laid out as follows.
int8 layout per matrix W[K,N] (y = x @ W):
  q[k,n] = round(W[k,n] / s[n]),  s[n] = max_k |W[k,n]| / 127
  packed u32 at index kb*N + n holds q[4kb..4kb+3, n] as int8 bytes (little endian)
  so threads handling neighbouring n read neighbouring words.
"""
import json, struct, sys, os
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

def load(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]
    h = json.loads(f.read(n)); base = 8 + n
    data = np.memmap(path, dtype=np.uint8, mode='r')
    t = {}
    for k, v in h.items():
        if k == '__metadata__': continue
        a, b = v['data_offsets']
        assert v['dtype'] == 'F32'
        t[k.removeprefix('transformer.')] = np.frombuffer(data[base+a:base+b], dtype=np.float32).reshape(v['shape'])
    return t

T = load(src)

def quant(W):  # W [K,N] float32
    K, N = W.shape
    s = np.abs(W).max(axis=0) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.rint(W / s), -127, 127).astype(np.int8)
    packed = q.reshape(K // 4, 4, N).transpose(0, 2, 1).copy()  # [K/4, N, 4]
    return packed.view(np.uint32).reshape(K // 4, N), s.astype(np.float32), q

blob = bytearray(); manifest = {'tensors': {}}
def add(name, arr):
    arr = np.ascontiguousarray(arr)
    while len(blob) % 256: blob.append(0)
    manifest['tensors'][name] = {'offset': len(blob), 'bytes': arr.nbytes, 'shape': list(arr.shape)}
    blob.extend(arr.tobytes())

def quant4(W, g=32):  # int4, one fp16 scale per (group of 32 along K, column)
    K, N = W.shape
    Wg = W.reshape(K // g, g, N)
    s = (np.abs(Wg).max(1) / 7.0).astype(np.float16); s[s == 0] = 1
    q = np.clip(np.rint(Wg / s.astype(np.float32)[:, None, :]), -7, 7).astype(np.int32).reshape(K, N)
    nib = (q & 0xF).astype(np.uint32).reshape(K // 8, 8, N)
    packed = np.zeros((K // 8, N), np.uint32)
    for j in range(8): packed |= nib[:, j, :] << np.uint32(4 * j)
    return packed, s  # s [K/32, N] fp16, read two per u32 along N

def addq(name, W):
    p, s, q = quant(W)
    add(name + '.q', p); add(name + '.s', s)

W = T['wte.weight'].T                    # [768, 50257]: lm_head and embedding lookup
W = np.concatenate([W, np.zeros((768, 3), np.float32)], 1)  # pad N to 50260 (multiple of 4)
addq('wte', W)
add('wpe', T['wpe.weight'])
for i in range(12):
    p = f'h.{i}.'
    for n in ['ln_1', 'ln_2']:  # gain then bias, one buffer
        add(p + n, np.concatenate([T[p + n + '.weight'], T[p + n + '.bias']]))
    for n in ['attn.c_attn.bias', 'attn.c_proj.bias', 'mlp.c_fc.bias', 'mlp.c_proj.bias']:
        add(p + n, T[p + n])
    for n in ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']:
        q4, s4 = quant4(T[p + n])
        add(p + n + '.q', q4); add(p + n + '.s', s4)
add('ln_f', np.concatenate([T['ln_f.weight'], T['ln_f.bias']]))

SHARD = 24 * 1024 * 1024
manifest['total'] = len(blob)
manifest['shards'] = []
for i in range(0, len(blob), SHARD):
    fn = f'w{len(manifest["shards"]):02d}.bin'
    open(os.path.join(out, fn), 'wb').write(blob[i:i + SHARD])
    manifest['shards'].append(fn)
json.dump(manifest, open(os.path.join(out, 'manifest.json'), 'w'))
print('total MB', len(blob) / 2**20, 'shards', len(manifest['shards']))
