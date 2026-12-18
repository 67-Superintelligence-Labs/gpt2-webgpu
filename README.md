# GPT-2 in your browser

GPT-2 small (124M) running on your own GPU, in a browser tab, with WebGPU. No server and no framework: plain JavaScript and WGSL.

Live: https://67-superintelligence-labs.github.io/work/gpt2-browser.html

## Run it locally

```
pip install numpy
curl -L -o model.safetensors https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
python3 tools/convert.py model.safetensors weights
python3 -m http.server 8000
```

Then open http://localhost:8000 in a browser with WebGPU (recent Chrome, Edge or Safari).

## How it's fast

- **4-bit weights.** Transformer layers are int4 with an fp16 scale per 32 weights; the embedding is int8. 86 MB in all.
- **Decode stays on the GPU.** Each step samples its token on the GPU (min-p and the Gumbel-max trick) and the next step reads it from GPU memory, so 16 steps go out in one submission with no round trip to JavaScript. Two submissions are in flight at once.
- **Fused decode kernels.** LayerNorm runs inside the following matrix-vector kernel, and K/V are written by the QKV kernel's epilogue: 63 dispatches per token.
- **Matrix-vector kernel for decode.** Each thread loads four columns' weights in one 16-byte read; 32 threads split K.
- **Tiled matmuls for the prompt**, a KV cache, bias/GELU/residual fused into epilogues, and logits only for the last row.
- **Warm-up at load**, so the first real token doesn't pay for shader compilation, and the weights are cached by the browser after the first visit.

## Correctness

`tools/ref.py` is a NumPy implementation of GPT-2 using the same quantized weights. With greedy decoding the WebGPU engine produces the same tokens:

```
python3 tools/ref.py model.safetensors int4 <comma-separated token ids> <n>
```

## Files

| File | What |
|---|---|
| `engine.js` | The WebGPU engine: WGSL kernels, buffers, prefill and the decode loop |
| `tokenizer.js` | GPT-2 byte-level BPE |
| `demo.js`, `index.html` | The page |
| `tools/convert.py` | Converts the Hugging Face checkpoint to packed int4/int8 shards |
| `tools/ref.py` | NumPy reference model |
| `vocab.json`, `merges.txt` | GPT-2's tokenizer files, from OpenAI's GPT-2 release (MIT) |

## License

MIT, see `LICENSE`. GPT-2 and its tokenizer files are from OpenAI's GPT-2 release, also MIT.
