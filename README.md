# Qwen3.8-27B EXL3 4bpw (`mul1`) + DFlash2 + Vision on Apple Silicon (Metal)

Native Apple Silicon Metal serving recipe for official **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** quantized to **EXL3 4.00 bpw (`mul1` codebook)** on Apple Silicon using TensorFold's native Metal EXL3 quantizer ([BobClawblaw/Qwen3.8-27B-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen3.8-27B-EXL3-4bpw) @ `98154c12d306`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `751e3f2f70b0`) on macOS arm64 (32 GB+ unified memory recommended).

- **6 / 6 `recipe-harness` gate PASS on Apple M5 Ultra:** **10/10** logic (thinking off, **15.1 tok/s**, peak **23.5**), **10/10** logic (thinking on, **10.3 tok/s**, peak **18.3**, 0 leaks), **6/6** vision (**5.8 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, and **4/4 exact** speculative parity (**11.4** vs **5.6 tok/s**, **2.04x**, peak **18.1 tok/s / 3.23x** structured, `5.25 tok/rnd`).
- **Matches CUDA ExLlamaV3 quantization quality 1-to-1:** Exact `2,426`-tensor layout parity with `turboderp/Qwen3.8-27B-exl3` (`4.00 bpw`, `15.72 GiB` on disk), scoring **`6.9770`** WikiText-2 PPL (`0.01363` KLD, `95.24%` top-1) vs **`6.9745`** (`0.01320` KLD, `95.31%` top-1) for CUDA ExLlamaV3 and **`6.9380`** BF16, quantized in `44.8 minutes` on Apple Silicon.
- **Cross-platform verified on Metal and NVIDIA GB10 CUDA:** The exact same Metal-quantized checkpoint passes 29/29 torture checks on NVIDIA GB10 (`sm_121`) at **`77.9 tok/s`** DFlash2 decode (**`4.96x`**, `6.24 tok/rnd`, 29/29 exact Plain == DFlash2 parity) and matches Apple Silicon Metal character-for-character on **27/29** prompts.
- **Built-in Vision + DFlash2 + `--instruct-sampling card`:** Defaults to `65,536` BF16 KV context (`--vision`, `z-lab/Qwen3.8-27B-DFlash2`, up to `262,144` context on 64 GB+ Macs) with automatic build of `libtfgrammar.dylib` (`xgrammar v0.2.8`), `libturbojpeg.0.dylib` (`3.1.4.1`), and `libwebpdecoder.3.dylib` (`1.6.0`).

**Live `recipe-harness` dashboard:** [Run `20261207-112052-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen38-27b-exl3-4bpw-m5/20261207-112052-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen38-27b-exl3-4bpw-m5.md) | [Ledger JSON](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen38-27b-exl3-4bpw-m5.json)

---

## Quality: 3-Way WikiText-2 A/B vs BF16 and CUDA ExLlamaV3

Evaluated on identical WikiText-2 test slices (`32 x 2048 = 65,504` scored tokens) against both upstream BF16 (`Qwen/Qwen3.8-27B@37561816e66b`) and the reference CUDA ExLlamaV3 4.00 bpw checkpoint (`turboderp/Qwen3.8-27B-exl3`, rev `113cf7ab`):

| Checkpoint | Quantizer | Size | WikiText-2 PPL | vs BF16 | KLD vs BF16 (nats/tok) | Top-1 Agreement vs BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` | BF16 reference | `52 GiB` | **6.9380** | baseline | `0.00000` | `100.00%` |
| `turboderp/Qwen3.8-27B-exl3` | ExLlamaV3 CUDA | `15.70 GiB` | **6.9745** | `+0.526%` | `0.01320` | `95.31%` |
| **`BobClawblaw/Qwen3.8-27B-EXL3-4bpw`** | **TensorFold Metal** | `15.70 GiB` | **6.9770** | `+0.562%` | `0.01363` | `95.24%` |

---

## Verified `recipe-harness` Gate (`20261207-112052-logic`, `65,536` Context + `--vision` + z-lab DFlash2)

Served on 1x Apple M5 Ultra (256 GB unified, macOS arm64), `engine_commit = 751e3f2f70`, `drafter = z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde`, `--parallel 1`, `--vision`, `--instruct-sampling card`:

### 10-Question Logic Gate (`10/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **10/10 (100.0%) - PASS** | **15.1 tok/s** (peak **23.5**) | 10,250 tokens | 678.3 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) - PASS** | **10.3 tok/s** (peak **18.3**) | 6,396 tokens | 18,063 reasoning chars | 621.1 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **PASS** (`3`, 11.9 tok/s, 169.25s) | **PASS** (`3`, 8.1 tok/s, 228.65s, 7,135c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 14.0 tok/s, 51.82s) | **PASS** (`C`, 9.8 tok/s, 26.86s, 865c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 15.8 tok/s, 70.74s) | **PASS** (`Bob`, 10.7 tok/s, 49.55s, 1,405c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 15.2 tok/s, 75.12s) | **PASS** (`Delta`, 11.4 tok/s, 35.69s, 1,336c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 20.3 tok/s, 24.61s) | **PASS** (`25`, 10.9 tok/s, 11.80s, 250c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 19.7 tok/s, 37.93s) | **PASS** (`23`, 14.7 tok/s, 36.27s, 964c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 23.5 tok/s, 48.98s) | **PASS** (`68`, 18.3 tok/s, 32.35s, 884c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **PASS** (`21`, 11.7 tok/s, 111.80s) | **PASS** (`21`, 8.7 tok/s, 117.26s, 3,204c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 20.0 tok/s, 53.68s) | **PASS** (`58`, 14.1 tok/s, 50.37s, 1,031c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 13.9 tok/s, 34.39s) | **PASS** (`100`, 10.9 tok/s, 32.34s, 989c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/dedup-invariant/) |

### Speculative Decoding (`z-lab DFlash2` vs Undrafted)

**11.4 tok/s** drafted vs **5.6 tok/s** undrafted (**2.04x** speedup) | **4/4 EXACT** greedy parity | **5.25 tok/round**, 28% accepted (`460.6 ms/round`):

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 6.9 | 5.6 | **1.23x** | 0.87 s | **EXACT** (`10f6f758d9a8`) |
| `code` | 12.2 | 5.6 | **2.18x** | 0.81 s | **EXACT** (`f8d5d9a42c1c`) |
| `structured` | 18.1 | 5.6 | **3.23x** | 0.92 s | **EXACT** (`212ef6ef0af2`) |
| `list` | 8.6 | 5.6 | **1.54x** | 1.02 s | **EXACT** (`2ed74a418747`) |

*Note: Dense `qwen27` EXL3 currently runs through TensorFold's generic `core/exl3_projection` Metal kernel (not yet Metal 4 NAX specialized), so plain decode is `5.6 tok/s` with large future speedup headroom on M5.*

### Built-in Vision (`6/6`, `5.8 tok/s`, `35.8 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)**: `color-shape` (`red circle`, 4.4 tok/s), `ocr-code` (`CODE-4829`, 3.3 tok/s), `object-count` (`5`, 5.6 tok/s), `spatial-layout` (`triangle`, 3.2 tok/s), `multi-image-compare` (`164`, 6.8 tok/s), `chart-bar-max` (`B`, 7.5 tok/s).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.

---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64) with 32 GB+ unified memory recommended (64 GB+ for 131K-262K context + prompt cache)
- Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`)

### Run
```bash
git clone https://github.com/BobClawblaw/qwen38-27b-exl3-4bpw-metal.git
cd qwen38-27b-exl3-4bpw-metal

# Validate resolved settings and serve command (no downloads or GPU access)
python3 -m mac validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold Metal + xgrammar + vision codecs, and start
python3 -m mac up

# Check health and host memory
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Write a clean Python implementation of Dijkstra's algorithm."

# Tail server logs or stop
python3 -m mac logs -n 50
python3 -m mac down
```

### Common Overrides (via `local.toml` or env vars)
```bash
# Undrafted plain target reference (no DFlash2 download)
DRAFTER=none python3 -m mac up

# Larger context window on 64 GB+ Macs
CONTEXT=131072 python3 -m mac up

# Text-only mode with smaller prompt cache for 32 GB Macs
VISION=false PROMPT_CACHE_GIB=2 python3 -m mac up

# Generate a macOS launchd LaunchAgent plist under tf_cache
python3 -m mac launchd --host 127.0.0.1 --port 30000
```

## License

Recipe scripts, tests, and documentation are licensed under the MIT License (`LICENSE`). TensorFold is licensed under Apache License 2.0 (`LICENSES/Apache-2.0.txt`). See `NOTICE` for full upstream model and drafter attributions.
