# `loraspec` Application, Telemetry Studio & Brand Walkthrough

This document explains how the `loraspec` stack operates end-to-end, what happens inside every screen and API call of the **React 19 Telemetry Studio**, and how the hand-authored geometric `<svg>` brand system is structured.

---

## 1. End-to-End Application Flow (What Has Happened Across `v0.1` -> `v1.0.0`)

`loraspec` solves two concrete multi-LoRA failure modes between `huggingface/peft` and `vLLM V1`:

1. **Blind Static Merging (`peft` `add_weighted_adapter`)**: Averaging or TIES-merging unaligned LoRA adapters (`sql-lora`, `rust-lora`, `json-lora`, `python-lora`, `math-lora`) causes destructive parameter-space sign cancellation (`5.6%` compositional `pass@1` with unaligned `peft_ties` on `Qwen2.5-3B-Instruct`).
2. **Unbatched Dynamic Routing (`peft` eager `Arrow` vs `vLLM` static `LoRARequest`)**: `vLLM` Punica SGMV binds one static LoRA per sequence, while `peft`'s Python $K$-expert loop materializes `[K, B*S, d_out]` intermediates (`674.7 MB` scratchpad VRAM at `64x64`).

### The 5-Plane Execution Pipeline

```text
PEFT Checkpoints (.safetensors + adapter_config.json)
   │
   ▼  [Plane 1: Bounds-Safe Inspector — src/loraspec/inspect/safetensors_reader.py]
   │  Zero-pickle 8-byte header validation + single-FD IEEE-754 F32/F16/BF16 slice reader
   │
   ├──► [Plane 2: Spectral & Grassmann Auditor — src/loraspec/auditor/ + core/spectral_math.py]
   │    Thin QR (B_s = Q_B R_B, A^T = Q_A R_A) + r x r SVD -> stable rank, principal angles,
   │    chordal similarity, gauge-invariant sign conflict -> JSON + SARIF 2.1.0 + Offline HTML
   │
   ├──► [Plane 3: Factorized KnOTS Aligner — src/loraspec/knots/]
   │    Gram-QR + compressed R_sum x R_sum joint SVD -> shared U*Sigma basis -> aligned V^T
   │    TIES / DARE-TIES / Linear + optional GenKnowSub -> drop-in PEFT .safetensors
   │
   └──► [Plane 4 & 5: Per-Token Top-k Arrow-SGMV + Studio — kernels/, serving/, ui/]
        Unit top-1 right-singular prototypes -> cosine Top-k router -> 2-stage @triton.jit
        shrink/expand CUDA kernels -> vLLM V1 plugin + FastAPI SSE/WS -> React 19 Studio
```

---

## 2. Complete Walkthrough of the React 19 Telemetry Studio (`ui/`)

Launch locally in zero-GPU replay mode (`₹0` CPU) or live GPU mode:

```bash
# Zero-GPU replay mode with public filesystem lock (safe for public cloud hosting)
DEMO_REPLAY=true LORASPEC_PUBLIC_DEMO_LOCK=true uv run loraspec serve --port 8000

# Live GPU mode over real local PEFT adapters
DEMO_REPLAY=false LORASPEC_ALLOWED_ADAPTER_ROOT=/abs/path/to/adapters \
  uv run loraspec serve --no-demo-replay \
  --model Qwen/Qwen2.5-3B-Instruct \
  --adapters /abs/path/to/adapters/sql-lora \
  --adapters /abs/path/to/adapters/rust-lora \
  --port 8000
```

### 2.1 Global Header & Runtime Health Strip (`ui/src/App.tsx`)

- **Brand Mark & Title**: Renders the inline geometric Grassmann Orthogonal Basis `<svg>` (`data-testid="studio-brand-mark"`) paired with `/favicon.svg` served directly by FastAPI.
- **Health Pill (`GET /health`)**: Displays runtime mode (`DEMO_REPLAY` vs `LIVE_GPU`), active compute backend (`replay`, `triton_cuda`, `torch_mps`, `torch_cpu`), and package version (`v1.0.0`).
- **Fault Isolation (`StudioErrorBoundary`)**: Wraps the active view so malformed custom JSON payloads surface a clean recovery banner rather than unmounting navigation.
- **Gateway Protections (`src/loraspec/serving/gateway.py`)**: Every HTTP response carries `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cross-Origin-Opener-Policy: same-origin`. Heavy SVD/KnOTS requests run off the event loop via `asyncio.to_thread(...)`, and WebSocket clients are bounded by `LORASPEC_MAX_WS_CLIENTS` (default `128`).

---

### 2.2 Tab 1: `1. Subspace Observatory` (`ui/src/views/SubspaceObservatory.tsx`)

**What it shows**: Pre-flight spectral health and pairwise Grassmann subspace geometry across an entire adapter fleet before you spend GPU time merging or serving.

- **Top KPI Strip (`GET /api/v1/audit` / `POST /api/v1/audit`)**:
  1. **Fleet Grade (`A`–`F`) & Policy Recommendation**: Color-coded certification badge (`C` on the default L4 demo bundle; `D` on the live 5-expert `NVIDIA A30` `Qwen2.5-3B` study bundle) alongside synthesized deployment policies (`use_knots_alignment`, `use_top_k_molora`, `retrain_collapsed_lora`).
  2. **`MergeRiskScore` (`0.0`–`100.0`)**: Bounded composite risk bar combining rule severities, rank collapse, Grassmann chordal overlap, and directional sign conflicts.
  3. **Loaded LoRA Fleet**: Adapter count, heterogeneous rank distribution (`r=8, 16, 32`), base model identifier, and probed layer count (up to `252` linear layers on `Qwen2.5-3B`).
  4. **Custom Audit Bar + 1-Click Replay Presets**: Submit comma-separated local paths (blocked with HTTP `403` when `LORASPEC_PUBLIC_DEMO_LOCK=true`) or switch instantly between **`L4 Demo (@replay)`** and **`Live A30 Study (Grade D)`** (`replay:a30_m4`, backed by `assets/demo_replays/a30_m4_audit_bundle.json`).
- **Grassmann Chordal Similarity Matrix (`sim_chord` in `[0, 1]`)**:
  - Symmetrical $M \times M$ heatmap aggregating the **maximum** chordal similarity across all layers (`pickHigherCollision`) so early-layer collisions are never masked by low-overlap final layers.
  - Use the **Layer Filter dropdown** to isolate any individual projection (e.g., `base_model.model.model.layers.0.self_attn.q_proj`).
- **Pairwise Subspace Drilldown**:
  - Clicking any matrix cell inspects `adapter_a vs adapter_b` on its highest-collision layer: **Chordal Similarity**, **Geodesic Distance**, **Row Similarity**, **Sign Conflict Rate (%)**, and per-mode **Principal Angles ($\theta_1, \theta_2, \dots$ in degrees)** where $0^\circ$ means co-planar collision and $90^\circ$ means orthogonal subspaces.
- **Effective Rank Utilization (`r_eff / r`) & Singular Value Scree Curves**:
  - Displays mean stable rank utilization per adapter plus a `worst X%` pill across multi-layer fleets (`sql-lora` `15.9%`, `rust-lora` `9.2%` in the A30 study) alongside multi-adapter $\sigma_i$ decay polylines.
- **SARIF & Spectral Rule Findings Drawer**:
  - Filterable by `all | critical | high | medium | low`, showing exact `RULE-CONF-*` / `RULE-SPEC-*` IDs, evidence metrics, and concrete remediation steps.

---

### 2.3 Tab 2: `2. KnOTS Alignment Lab` (`ui/src/views/KnOTSAlignmentLab.tsx`)

**What it shows**: Interactive sensitivity analysis for factorized `KnOTS` joint-SVD merging (`POST /api/v1/knots/preview`).

- **Left Control Panel**:
  - **Target Output Rank (`r = 4..64`)**: Dragging the slider recomputes retained singular energy $\eta(r) = \sum_{i \le r}\sigma_i^2 / \sum_j \sigma_j^2$ and factorized Frobenius RMSE in real time. Dropping below `90%` energy retention triggers inline warning **`RULE-KNOTS-001`**.
  - **Merge Operator**: Switch between `knots_ties` (joint-SVD basis + TIES trim & majority sign election), `knots_dare_ties` (Bernoulli drop + `1/(1-p)` rescale + TIES), and `knots_linear`.
  - **TIES Trim Density (`10%–100%`) & DARE Drop Rate (`0%–60%`)**: Live hyperparameter sliders.
  - **`GenKnowSub` Subtraction Toggle**: Subtracts a shared general-domain adapter prior in factorized form before joint-SVD alignment.
- **Right Diagnostics Panel**:
  - **Energy Retention ($\eta$)**, **Sign Conflict Drop (`-78.3%` on A30)**, and **Factorized RMSE** cards.
  - **Naive vs. KnOTS Sign-Conflict Bars**: Direct visual comparison between unaligned parameter-space TIES/Linear conflict rate (rose bar) and post-`KnOTS` aligned conflict rate (emerald bar).
  - **PEFT Merge CLI Recipe (`Copy CLI`)**: Auto-generates the exact reproducible `loraspec merge ...` command matching your current slider state.

---

### 2.4 Tab 3: `3. Live MoLoRA Arena` (`ui/src/views/LiveMoLoRAArena.tsx`)

**What it shows**: Token-by-token Top-$k$ `Arrow-SGMV` expert activation telemetry over WebSocket and OpenAI-compatible Server-Sent Events (SSE).

- **Top Hardware Gauges**: Real-time **TTFT (ms)**, **Mean ITL (ms/tok)**, **Peak VRAM (GB)**, and **Streamed Token Count**.
- **Two Streaming Paths**:
  1. **Recorded GPU Trace Replay (`WS /ws/telemetry?replay_id=...&speed=...`)**: Select a recorded compositional session (e.g., Rust + SQL + JSON ETL, Python + Math Kalman SVD, or the adversarial `<script>` XSS probe) and stream at `1.0x`, `2.0x`, or `instant`.
  2. **Interactive Prompt SSE (`POST /v1/chat/completions`)**: Type any multi-domain prompt, tune active expert count `k` (`1..4`) and router softmax temperature $\tau$ (`0.3..2.0`), and stream OpenAI SSE chunks carrying `loraspec_routing` metadata (while simultaneously broadcasting frames to connected WebSocket observers).
- **XSS-Safe Colorized Token Stream**:
  - Every generated token renders as an escaped React `<button>` text node (`dangerouslySetInnerHTML` is banned and enforced by `test_spa_static_serving_and_zero_xss_sinks` + Playwright `test_arena_xss_script_token_escaped`).
  - Background tint hue encodes the Top-1 routed expert (`rust-lora` orange, `sql-lora` cyan, `json-lora` amber, `python-lora` violet, `math-lora` emerald) and opacity scales with its Top-1 gating weight $g_1$.
- **Token Span Inspector (`ui/src/components/TokenSpanInspector.tsx`)**:
  - Hovering or clicking any token reveals its exact token index, raw string representation, Top-$k$ expert gating bars, Shannon router entropy $H(p) = -\sum g_m \log g_m$, and step ITL latency.

---

### 2.5 Tab 4: `4. Roofline & Ablation` (`ui/src/views/RooflineAblationView.tsx`)

**What it shows**: Hardware kernel scaling (`L4` / `A30` / `A100`) and 4-arm benchmark accuracy (`GET /api/v1/benchmarks?hardware=all|l4|a30|a100`).

- **GPU Profile Selector & Summary Strip**: Filter curves by accelerator (`L4 300 GB/s`, `A30 Gate 933 GB/s`, `A100 2039 GB/s`) while inspecting suite-wide mean speedup (`2.00x`), scratchpad VRAM savings (`76.8%`), and cumulative `GpuBudgetGuard` INR spend against the `₹3,000` ceiling.
- **Multi-GPU Latency vs. Batch Size Chart**: Plots `peft_eager_arrow` (rose), `vllm_static` (slate), `knots_ties` (violet), and `triton_arrow_sgmv` (emerald) across `B = 1..64` (`seq_len = 64`), distinguishing `A30` (solid), `L4` (dashed), `A100-40G` (short-dash), and `A100-80G` (dotted) series without overwriting points.
- **4-Arm Study Overall Quality (`pass@1`)**: Horizontal accuracy bars comparing `base`, `peft_linear`, `peft_ties`, `knots_ties`, and `triton_arrow_sgmv`.
- **Hardware Roofline Telemetry Table**: Full point-by-point ledger of batch size, dtype (`fp16` / `bf16`), latency (`ms`), achieved `TFLOP/s`, `HBM GB/s`, scratchpad `VRAM (MB)`, and max absolute numerical error vs. FP32 reference (`<= 1e-3` FP16, `<= 5e-3` BF16).

---

## 3. Non-AI Geometric Brand & Logo System (`assets/brand/`)

Modern open-source infrastructure projects (`Astral uv/Ruff`, `Linear`, `Vercel`, `Tailscale`, `ClickHouse`) avoid AI-generated raster logos (neon gradients, glowing brains/shields, noisy bezier webs that blur at `16x16`px). Instead, `loraspec` ships **four 100% hand-authored integer-grid `<svg>` marks** grounded directly in its linear algebra and kernel architecture:

| Option | SVG File | Mathematical Motif | Aesthetic Peers |
|---|---|---|---|
| **Option A (Flagship)** | [`assets/brand/option-a-grassmann-prism.svg`](../assets/brand/option-a-grassmann-prism.svg) | Two low-rank subspace planes ($U_1$, $U_2$) intersecting along a shared `KnOTS` principal-angle spine (`3` flat primitives on a `4px` grid) | `Astral (uv/Ruff)`, `Linear`, `Supabase` |
| **Option B** | [`assets/brand/option-b-spectral-gate.svg`](../assets/brand/option-b-spectral-gate.svg) | Singular value scree decay ($\sigma_1 > \sigma_2 > \dots$) inside an `L`-caliper with an amber `r_eff` rank-collapse gate | `ClickHouse`, `Prometheus`, `Grafana` |
| **Option C** | [`assets/brand/option-c-arrow-sgmv.svg`](../assets/brand/option-c-arrow-sgmv.svg) | Single token node splitting into $k=2$ active `Arrow-SGMV` expert rails out of 4 adapter pads | `Tailscale`, `Ray`, `Envoy` |
| **Option D** | [`assets/brand/option-d-factorized-monogram.svg`](../assets/brand/option-d-factorized-monogram.svg) | Tall $B$ ($d_{\text{out}} \times r$) and wide $A$ ($r \times d_{\text{in}}$) outer-product `L`-caliper framing the $r \times r$ core SVD block | `Vercel`, `Modal` |

- **Side-by-Side 2x-DPI Comparison Sheet (`2400x1350`)**: [`assets/brand/logo_options_sheet.png`](../assets/brand/logo_options_sheet.png) (rendered from [`assets/brand/logo_options_sheet.svg`](../assets/brand/logo_options_sheet.svg), testing Dark `#0A0D12`, Light `#F8FAFC`, `32px`, `16px` favicon, and 1-color monochrome).
- **Wired Surfaces**:
  - Standalone mark & wordmarks: `assets/brand/loraspec-mark.svg`, `assets/brand/lockup-dark.svg`, `assets/brand/lockup-light.svg`
  - Studio favicon & navbar: `ui/public/favicon.svg`, `ui/index.html`, `ui/src/App.tsx`
  - Offline HTML Certification Card: `src/loraspec/reporting/templates/certification_card.html.j2`
  - Adaptive GitHub `README.md` `<picture>` hero: `docs/assets/loraspec-hero-dark.svg` & `docs/assets/loraspec-hero-light.svg`
  - GitHub OpenGraph Social Card (`1280x640`): `assets/social/github-social-preview.png` (upload under GitHub Repo -> `Settings` -> `General` -> `Social preview`).

