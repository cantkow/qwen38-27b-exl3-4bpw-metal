# Qwen3.8-27B EXL3 4bpw (`mul1`) + DFlash2 + Vision on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for official **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** quantized to **EXL3 4.00 bpw (`mul1` codebook)** on Apple Silicon using TensorFold's native Metal EXL3 quantizer ([BobClawblaw/Qwen3.8-27B-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen3.8-27B-EXL3-4bpw) @ `98154c12d306`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `cc4271a6e53b`) on macOS arm64 (32 GB+ unified memory recommended; automatic Metal 3 fallback on M1-M4 Macs without NAX).

- **6 / 6 `recipe-harness` gate PASS on Apple M5 Ultra (Metal 4 NAX):** **10/10** logic (thinking off, **237.2 tok/s**, peak **384.2**), **10/10** logic (thinking on, **169.8 tok/s**, peak **297.7**, 0 leaks), **6/6** vision (**94.7 tok/s**, `2.2s` total), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, and **4/4 exact** speculative parity (**184.5** vs **36.1 tok/s**, **5.11x**, peak **280.5 tok/s / 7.77x** structured, `5.33 tok/rnd`, `28.9 ms/rnd`, `0.04-0.06s` TTFT).
- **16x faster than non-NAX Metal 3 on M5 Ultra:** One-shot GPU K-contiguous repacking (`401` EXL3 matrices into `13` Metal 4 NAX slabs at load time) jumped dense 27B plain decode from `5.6` to **`36.1-37.5 tok/s`** (**6.7x**), DFlash2 decode from `11.4` to **`184.5 tok/s`** (**16.2x**), and logic-off throughput from `15.1` to **`237.2 tok/s`** (**15.7x**).
- **Matches CUDA ExLlamaV3 quantization quality 1-to-1:** Exact `2,426`-tensor layout parity with `turboderp/Qwen3.8-27B-exl3` (`4.00 bpw`, `15.72 GiB` on disk), scoring **`6.9770`** WikiText-2 PPL (`0.01363` KLD, `95.24%` top-1) vs **`6.9745`** (`0.01320` KLD, `95.31%` top-1) for CUDA ExLlamaV3 and **`6.9380`** BF16, quantized in `44.8 minutes` on Apple Silicon.
- **Cross-platform verified on Metal and NVIDIA GB10 CUDA:** The exact same Metal-quantized checkpoint passes 29/29 torture checks on NVIDIA GB10 (`sm_121`) at **`77.9 tok/s`** DFlash2 decode (**`4.96x`**, `6.24 tok/rnd`, 29/29 exact Plain == DFlash2 parity) and matches Apple Silicon Metal character-for-character on **27/29** prompts.
- **Built-in Vision + DFlash2 + `--instruct-sampling card`:** Defaults to `65,536` BF16 KV context (`--vision`, `z-lab/Qwen3.8-27B-DFlash2`, up to `262,144` context on 64 GB+ Macs) with automatic build of `libtfgrammar.dylib` (`xgrammar v0.2.8`), `libturbojpeg.0.dylib` (`3.1.4.1`), and `libwebpdecoder.3.dylib` (`1.6.0`).

**Live `recipe-harness` dashboard:** [Run `20261207-142258-logic` (Metal 4 NAX)](https://bobclawblaw.github.io/recipe-harness/target/qwen38-27b-exl3-4bpw-m5/20261207-142258-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen38-27b-exl3-4bpw-m5.md) | [Ledger JSON](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen38-27b-exl3-4bpw-m5.json)

---

## Quality: 3-Way WikiText-2 A/B vs BF16 and CUDA ExLlamaV3

Evaluated on identical WikiText-2 test slices (`32 x 2048 = 65,504` scored tokens) against both upstream BF16 (`Qwen/Qwen3.8-27B@37561816e66b`) and the reference CUDA ExLlamaV3 4.00 bpw checkpoint (`turboderp/Qwen3.8-27B-exl3`, rev `113cf7ab`):

| Checkpoint | Quantizer | Size | WikiText-2 PPL | vs BF16 | KLD vs BF16 (nats/tok) | Top-1 Agreement vs BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` | BF16 reference | `52 GiB` | **6.9380** | baseline | `0.00000` | `100.00%` |
| `turboderp/Qwen3.8-27B-exl3` | ExLlamaV3 CUDA | `15.70 GiB` | **6.9745** | `+0.526%` | `0.01320` | `95.31%` |
| **`BobClawblaw/Qwen3.8-27B-EXL3-4bpw`** | **TensorFold Metal** | `15.70 GiB` | **6.9770** | `+0.562%` | `0.01363` | `95.24%` |

---

## Verified `recipe-harness` Gate (`20261207-142258-logic`, Metal 4 NAX + `65,536` Context + `--vision` + z-lab DFlash2)

Served on 1x Apple M5 Ultra (256 GB unified, macOS arm64), `engine_commit = cc4271a6e5`, `drafter = z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde`, `--parallel 1`, `--vision`, `--instruct-sampling card`:

### 10-Question Logic Gate (`10/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **10/10 (100.0%) - PASS** | **237.2 tok/s** (peak **384.2**) | 10,355 tokens | 43.7 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) - PASS** | **169.8 tok/s** (peak **297.7**) | 5,896 tokens | 16,072 reasoning chars | 34.7 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **PASS** (`3`, 175.8 tok/s, 9.27s) | **PASS** (`3`, 130.5 tok/s, 6.66s, 3,191c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 218.5 tok/s, 3.85s) | **PASS** (`C`, 157.6 tok/s, 1.71s, 865c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 241.9 tok/s, 4.00s) | **PASS** (`Bob`, 178.2 tok/s, 3.12s, 1,405c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 255.8 tok/s, 3.66s) | **PASS** (`Delta`, 185.1 tok/s, 2.20s, 1,336c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 329.8 tok/s, 1.51s) | **PASS** (`25`, 173.5 tok/s, 1.28s, 555c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 322.4 tok/s, 2.31s) | **PASS** (`23`, 232.9 tok/s, 2.29s, 964c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 384.2 tok/s, 3.00s) | **PASS** (`68`, 297.7 tok/s, 1.99s, 884c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **PASS** (`21`, 187.4 tok/s, 10.82s) | **PASS** (`21`, 140.1 tok/s, 11.07s, 4,996c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 320.1 tok/s, 3.35s) | **PASS** (`58`, 216.0 tok/s, 3.05s, 1,031c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 257.4 tok/s, 1.87s) | **PASS** (`100`, 176.7 tok/s, 1.35s, 845c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen38-27b-exl3-4bpw-m5/dedup-invariant/) |

### Speculative Decoding (`z-lab DFlash2` vs Undrafted, Metal 4 NAX)

**184.5 tok/s** drafted vs **36.1 tok/s** undrafted (**5.11x** speedup) | **4/4 EXACT** greedy parity | **5.33 tok/round**, 29% accepted (`28.9 ms/round`):

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 116.8 | 36.4 | **3.21x** | 0.04 s | **EXACT** (`6991085d7111`) |
| `code` | 202.5 | 35.9 | **5.64x** | 0.06 s | **EXACT** (`22c7192d191f`) |
| `structured` | 280.5 | 36.1 | **7.77x** | 0.06 s | **EXACT** (`212ef6ef0af2`) |
| `list` | 138.1 | 36.1 | **3.83x** | 0.06 s | **EXACT** (`2ed74a418747`) |

### Built-in Vision (`6/6`, `94.7 tok/s`, `2.2 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)**: `color-shape` (`red circle`, 70.6 tok/s), `ocr-code` (`CODE-4829`, 54.5 tok/s), `object-count` (`5`, 92.5 tok/s), `spatial-layout` (`triangle`, 53.3 tok/s), `multi-image-compare` (`164`, 111.5 tok/s), `chart-bar-max` (`B`, 121.8 tok/s).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.

### Metal 4 NAX vs Non-NAX Metal 3 on Apple M5 Ultra

| Metric (`qwen38-27b-exl3-4bpw-m5`) | Metal 3 (`751e3f2f70`) | Metal 4 NAX (`cc4271a6e5`) | Speedup |
| --- | ---: | ---: | ---: |
| **Plain Decode (undrafted)** | `5.6 tok/s` | **`36.1 tok/s`** | **6.4x** |
| **Speculative Decode (DFlash2 avg)** | `11.4 tok/s` | **`184.5 tok/s`** | **16.2x** |
| **Structured Speculative Peak** | `18.1 tok/s` | **`280.5 tok/s`** | **15.5x** |
| **Logic Gate (Thinking Off, 10/10)** | `15.1 tok/s` (peak `23.5`) | **`237.2 tok/s`** (peak **`384.2`**) | **15.7x** |
| **Logic Gate (Thinking On, 10/10)** | `10.3 tok/s` (peak `18.3`) | **`169.8 tok/s`** (peak **`297.7`**) | **16.5x** |
| **Built-in Vision (6/6)** | `5.8 tok/s` (`35.8s`) | **`94.7 tok/s`** (`2.2s`) | **16.3x** |
| **TTFT (speculative suite)** | `0.81-1.02 s` | **`0.04-0.06 s`** | **~17x** |

---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64) with 32 GB+ unified memory recommended (64 GB+ for 131K-262K context + prompt cache; M5 / M5 Ultra enables Metal 4 NAX automatically, M1-M4 falls back cleanly to Metal 3)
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
