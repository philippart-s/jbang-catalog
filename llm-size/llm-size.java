///usr/bin/env jbang "$0" "$@" ; exit $?
//JAVA 25
//FILES models.json

/// llm-size: how much memory does it take to serve an LLM?
///
///     Memory   ≈ Weights + KV cache + Margin
///     Weights  = parameters × bytes per parameter
///     KV cache = 2 × layers × KV heads × head dim × 2 bytes × context × requests
///     Margin   = 10 %
///
/// Usage: jbang llm-size@philippart-s <HF model> [context=16k] [requests=1] [precision=bf16|fp32|q8|q4] [--offline]
///   e.g. jbang llm-size@philippart-s meta-llama/Llama-3.1-70B-Instruct 16k 20
///   (local clone: jbang llm-size/llm-size.java …)
///
/// The model config comes from huggingface.co (config.json + exact parameter count), otherwise from models.json
/// (offline, or gated model without HF_TOKEN in the environment): the one in the current directory, else the bundled copy.
/// With --save, a config read online is appended to the models.json of the current directory.
/// Output is in French (written for a French-speaking talk).

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.regex.Pattern;

// the file name (llm-size) is not a Java identifier: no compact source file, a non-public class is enough
class LlmSize {

    // kvLayers: layers that keep a KV cache (all of them, except Mamba/attention hybrids); mla: size of the compressed
    // latent per layer (DeepSeek, 0 for classic attention); active: parameters read per token (MoE, 0 otherwise)
    static record Model(String id, long params, int layers, int kvLayers, int kvHeads, int headDim, int mla, long active) {
        long kvBytesPerToken() { return (long) kvLayers * (mla > 0 ? mla : 2 * kvHeads * headDim) * 2; }
        String attention() { return (kvLayers == layers ? "%d couches".formatted(layers) : "%d couches, %d avec cache KV".formatted(layers, kvLayers))
            + (mla > 0 ? " · MLA %d".formatted(mla) : " · %d têtes KV × %d".formatted(kvHeads, headDim)); }
    }

    static record Precision(String name, double bytes) {
        static Precision of(String s) {
            return switch (s.toLowerCase()) {
                case "fp32" -> new Precision("FP32", 4);
                case "q8", "q8_0", "int8" -> new Precision("Q8_0", 1);
                case "q4", "q4_k_m", "int4" -> new Precision("Q4_K_M", 0.6);
                default -> new Precision("BF16", 2);
            };
        }
    }

    static final Path DB = Path.of("models.json");
    static final int[] GPUS = {24, 80, 141, 288};
    static final String[] GPU_NAMES = {"RTX 4090", "H100", "H200", "B300"};
    // ANSI bold in a terminal, or when FORCE_COLOR is set (the slide turns the codes into <b>)
    static final boolean BOLD = System.console() != null || System.getenv("FORCE_COLOR") != null;
    static String bold(String s) { return BOLD ? "\u001b[1m" + s + "\u001b[0m" : s; }

    static void main(String... args) throws Exception {
        if (args.length == 0) { IO.println("usage : jbang llm-size@philippart-s <modèle HF> [contexte=16k] [requêtes=1] [bf16|fp32|q8|q4] [--offline] [--save]"); return; }
        var id = args[0];
        var offline = false; var save = false;
        long context = 16_000; int users = 1; var precision = Precision.of("bf16");
        var numbers = new java.util.ArrayList<String>();   // positional: context, then requests
        for (int i = 1; i < args.length; i++) {
            var a = args[i];
            if (a.equals("--offline")) offline = true;
            else if (a.equals("--save")) save = true;
            else if (a.matches("\\d+[kK]?")) numbers.add(a);
            else precision = Precision.of(a);
        }
        if (numbers.size() >= 1) context = parseK(numbers.get(0));
        if (numbers.size() >= 2) users = Integer.parseInt(numbers.get(1));

        Model m = null; String source;
        if (!offline) { m = fromHub(id); }
        if (m != null) { source = "huggingface.co"; if (save) saveToDb(m); }
        else { m = fromDb(id); source = "models.json"; }
        if (m == null) { IO.println("modèle inconnu : " + id + " (ni sur huggingface.co, ni dans models.json)"); return; }

        double weights = m.params() * precision.bytes() / 1e9;
        double kv = (double) m.kvBytesPerToken() * context * users / 1e9;
        double margin = (weights + kv) * 0.10;
        double total = weights + kv + margin;

        IO.println();
        IO.println("🤖 %s  (%s)".formatted(bold(m.id()), source));
        IO.println("   %s paramètres · %s%s".formatted(fmtB(m.params()), m.attention(),
            m.active() > 0 ? " · MoE : %s actifs par token".formatted(fmtB(m.active())) : ""));
        IO.println("   %s · %s octets/paramètre · contexte %s tokens · %d requête%s".formatted(precision.name(), fmt(precision.bytes()), fmtK(context), users, users > 1 ? "s" : ""));
        IO.println();
        IO.println("  📦 Poids      %8s Go   %s × %s".formatted(fmt(weights), fmtB(m.params()), fmt(precision.bytes())));
        IO.println("  🧠 Cache KV   %8s Go   %s Ko/token × %s × %d".formatted(fmt(kv), fmt(m.kvBytesPerToken() / 1024.0), fmtK(context), users));
        IO.println("  🧰 Marge      %8s Go   10 %%".formatted(fmt(margin)));
        IO.println("     ────────────────────");
        IO.println("  💾 " + bold("Total      %8s Go".formatted(fmt(total))));
        if (m.active() > 0) IO.println("  ⚡ lus par token : %s Go, la vitesse d'un %s".formatted(fmt(m.active() * precision.bytes() / 1e9), fmtB(m.active())));
        IO.println();
        var gpus = new java.util.ArrayList<String>();
        for (int i = 0; i < GPUS.length; i++) gpus.add("%d× %s %d Go".formatted((int) Math.ceil(total / GPUS[i]), GPU_NAMES[i], GPUS[i]));
        IO.println("  🎮 " + String.join("  ·  ", gpus));
        IO.println();
    }

    // ---- Hugging Face: config.json (architecture) + API (exact parameter count) ----
    static Model fromHub(String id) {
        try {
            var http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(3)).followRedirects(HttpClient.Redirect.NORMAL).build();
            var cfg = get(http, "https://huggingface.co/" + id + "/resolve/main/config.json");
            var api = get(http, "https://huggingface.co/api/models/" + id + "?expand[]=safetensors");
            if (cfg == null || api == null) return null;
            var text = cfg.contains("\"text_config\"") ? section(cfg, "text_config") : cfg;   // multimodal models
            int layers = num(text, "num_hidden_layers"), heads = num(text, "num_attention_heads");
            int kv = text.contains("\"num_key_value_heads\"") ? num(text, "num_key_value_heads") : heads;
            if (kv <= 0) return null;   // hybrid (Mamba…): the formula does not apply, fall back to models.json
            int dim = num(text, "head_dim"); if (dim <= 0) dim = num(text, "hidden_size") / heads;
            int mla = num(text, "kv_lora_rank") + num(text, "qk_rope_head_dim");   // DeepSeek V3, Kimi K2
            long params = lnum(api, "total");
            long active = 0;
            int experts = Math.max(num(text, "num_experts"), Math.max(num(text, "n_routed_experts"), num(text, "num_local_experts")));
            int perTok = num(text, "num_experts_per_tok");
            if (experts > 0 && perTok > 0) {
                // active parameters ≈ everything but the experts not routed to: total − (experts − perTok) × size of one expert
                long hidden = num(text, "hidden_size"), moeInter = num(text, "moe_intermediate_size");
                if (moeInter == 0) moeInter = num(text, "intermediate_size");   // Mixtral
                int moeLayers = layers - num(text, "first_k_dense_replace");
                active = params - (experts - perTok) * 3L * hidden * moeInter * moeLayers;
            }
            return new Model(id, params, layers, layers, kv, dim, mla, active);
        } catch (Exception e) { IO.println("(huggingface.co : " + e.getMessage() + ")"); return null; }
    }

    static String get(HttpClient http, String url) throws Exception {
        var req = HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofSeconds(5));
        if (System.getenv("HF_TOKEN") != null) req.header("Authorization", "Bearer " + System.getenv("HF_TOKEN"));   // gated models
        var r = http.send(req.build(), HttpResponse.BodyHandlers.ofString());
        return r.statusCode() == 200 ? r.body() : null;
    }

    // ---- models.json: offline fallback, one object per model ----
    static Model fromDb(String id) throws Exception {
        // models.json of the current directory, else the copy bundled by JBang (//FILES)
        var json = Files.exists(DB) ? Files.readString(DB) : new String(LlmSize.class.getResourceAsStream("/models.json").readAllBytes());
        var m = Pattern.compile("\"" + Pattern.quote(id) + "\"\\s*:\\s*\\{([^}]*)\\}").matcher(json);
        if (!m.find()) return null;
        var o = m.group(1);
        int layers = num(o, "layers");
        return new Model(id, lnum(o, "params"), layers, o.contains("\"kv_layers\"") ? num(o, "kv_layers") : layers,
            num(o, "kv_heads"), num(o, "head_dim"), num(o, "mla"), lnum(o, "active"));
    }

    static void saveToDb(Model m) throws Exception {
        var entry = "  \"%s\": {\"params\": %d, \"layers\": %d, \"kv_layers\": %d, \"kv_heads\": %d, \"head_dim\": %d, \"mla\": %d, \"active\": %d}".formatted(
            m.id(), m.params(), m.layers(), m.kvLayers(), m.kvHeads(), m.headDim(), m.mla(), m.active());
        var json = Files.exists(DB) ? Files.readString(DB).strip() : "{\n}";
        if (json.contains("\"" + m.id() + "\"")) return;
        json = json.substring(0, json.lastIndexOf('}')).stripTrailing();
        json = (json.endsWith("{") ? json + "\n" : json + ",\n") + entry + "\n}\n";
        Files.writeString(DB, json);
        IO.println("(ajouté à models.json)");
    }

    // ---- minimal JSON: only flat numbers are read ----
    static int num(String json, String key) { return (int) lnum(json, key); }
    static long lnum(String json, String key) {
        var m = Pattern.compile("\"" + key + "\"\\s*:\\s*(-?\\d+)").matcher(json);
        return m.find() ? Long.parseLong(m.group(1)) : 0;
    }
    static String section(String json, String key) {
        int i = json.indexOf("\"" + key + "\""); if (i < 0) return json;
        int start = json.indexOf('{', i), depth = 0;
        for (int j = start; j < json.length(); j++) {
            if (json.charAt(j) == '{') depth++;
            else if (json.charAt(j) == '}' && --depth == 0) return json.substring(start, j + 1);
        }
        return json;
    }

    static long parseK(String s) { return s.toLowerCase().endsWith("k") ? Long.parseLong(s.substring(0, s.length() - 1)) * 1000 : Long.parseLong(s); }
    static String fmt(double v) { return (v == Math.rint(v) ? "%.0f" : "%.1f").formatted(v).replace('.', ','); }
    static String fmtK(long n) { return n % 1000 == 0 ? (n / 1000) + "k" : String.valueOf(n); }
    static String fmtB(long n) { return n >= 1_000_000_000L ? fmt(n / 1e9) + (n < 2_000_000_000L ? " milliard" : " milliards") : fmt(n / 1e6) + " millions"; }
}
