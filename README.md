# jbang-catalog

Mes scripts [JBang](https://www.jbang.dev/), publiés en [catalogue](https://www.jbang.dev/documentation/jbang/latest/alias_catalogs.html) : chaque alias se lance par `jbang <alias>@philippart-s`, sans rien installer d'autre que JBang.

## llm-size — combien de mémoire pour servir un LLM ?

```
Mémoire ≈ Poids + Cache KV + Marge
Poids    = paramètres × octets/paramètre
Cache KV = 2 × couches × têtes KV × dim tête × 2 octets × contexte × requêtes
Marge    = 10 %
```

```bash
jbang llm-size@philippart-s <modèle HF> [contexte=16k] [requêtes=1] [bf16|fp32|q8|q4] [--offline]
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

- La fiche du modèle est lue sur huggingface.co (`config.json` + nombre exact de paramètres via l'API safetensors). Modèle *gated* (Meta, Mistral…) : jeton dans la variable d'environnement `HF_TOKEN`.
- `--offline`, ou modèle gated sans jeton : valeurs prises dans `models.json` (celui du répertoire courant, sinon la copie embarquée avec le script : Llama 3.1 8B/70B, Mistral Small 3.2, Qwen3-4B/32B/30B-A3B, DeepSeek-V3.1, Kimi K2, Olala). `--save` ajoute au `models.json` du répertoire courant une fiche lue en ligne.
- Précisions : BF16 (2 o/param), FP32 (4), Q8_0 (1), Q4_K_M (0,6). Attention compressée MLA (DeepSeek, Kimi) et MoE (ligne « lus par token ») pris en compte.
- Java 25, aucune dépendance. Source : [`llm-size/llm-size.java`](llm-size/llm-size.java).

Écrit pour le talk « Un LLM, ça pèse combien ? » (Devoxx France 2027).
