# jbang-catalog

My [JBang](https://www.jbang.dev/) scripts, published as a [catalog](https://www.jbang.dev/documentation/jbang/latest/alias_catalogs.html): each alias runs with `jbang <alias>@philippart-s`, nothing to install but JBang.

## llm-size — how much memory does it take to serve an LLM?

```
Memory   ≈ Weights + KV cache + Margin
Weights  = parameters × bytes per parameter
KV cache = 2 × layers × KV heads × head dim × 2 bytes × context × requests
Margin   = 10 %
```

```bash
jbang llm-size@philippart-s <HF model> [context=16k] [requests=1] [bf16|fp32|q8|q4] [--offline]
jbang llm-size@philippart-s meta-llama/Llama-3.1-70B-Instruct 16k 20
```

```
🤖 meta-llama/Llama-3.1-70B-Instruct  (huggingface.co)
   70,6 milliards paramètres · 80 couches · 8 têtes KV × 128
   BF16 · 2 octets/paramètre · contexte 16k tokens · 20 requêtes

  📦 Poids         141,1 Go   70,6 milliards × 2
  🧠 Cache KV      104,9 Go   320 Ko/token × 16k × 20
  🧰 Marge          24,6 Go   10 %
     ────────────────────
  💾 Total         270,6 Go

  🎮 12× RTX 4090 24 Go  ·  4× H100 80 Go  ·  2× H200 141 Go  ·  1× B300 288 Go
```

- The model card is read from huggingface.co (`config.json` + exact parameter count through the safetensors API). Gated models (Meta, Mistral…): put a token in the `HF_TOKEN` environment variable.
- `--offline`, or a gated model without a token: values come from `models.json` (the one in the current directory, else the copy bundled with the script: Llama 3.1 8B/70B, Mistral Small 3.2, Qwen3-4B/32B/30B-A3B, DeepSeek-V3.1, Kimi K2, Olala). `--save` appends a card read online to the `models.json` of the current directory.
- Precisions: BF16 (2 bytes/param), FP32 (4), Q8_0 (1), Q4_K_M (0.6). Compressed attention (MLA: DeepSeek, Kimi) and MoE models (the "read per token" line) are handled.
- Java 25, no dependency. Source: [`llm-size/llm-size.java`](llm-size/llm-size.java). Output is in French: the script was written for the talk “Un LLM, ça pèse combien ?” (Devoxx France 2027).
