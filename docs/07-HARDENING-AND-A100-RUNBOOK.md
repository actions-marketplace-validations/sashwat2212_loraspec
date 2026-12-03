# Production Hardening Matrix & Optional `NVIDIA A100` Runbook

This runbook documents (1) every production hardening control verified in `loraspec`, (2) what remains optional post-`v1.0`, and (3) the exact step-by-step execution plan and INR budget math for running the optional **`NVIDIA A100` (`40 GB` / `80 GB` HBM2e)** empirical pass.

---

## 1. Production Hardening Audit & Status Matrix

| Subsystem | Threat / Bottleneck | Production Control Implemented | Verification Test |
|---|---|---|---|
| **`.safetensors` I/O (`inspect/safetensors_reader.py`)** | `pickle` RCE; `504` repeated `open()` syscalls on 252-layer adapters; slow pure-Python `BF16`/`F32` export | Zero-`pickle` header/offset bounds check (`<= 100 MB`); single-FD `file_obj` reuse across all layers; C-array (`array('f')` / `array('H')`) `F32`/`BF16` writer preserving bit-exact SHA-256 parity with `pure_python` | `test_safetensors_and_math.py`, `test_knots_aligner.py` |
| **Spectral & `KnOTS` Math (`core/`, `knots/`)** | $O(d_{\text{out}} d_{\text{in}})$ dense OOM; DoRA silent corruption; heterogeneous ranks | Factorized thin-QR + small SVD (`tracemalloc`-verified); explicit `AdapterParseError` on `use_dora=True`; `harmonize_heterogeneous_ranks` (`union` / `intersection`) | `test_m1_solidification.py`, `test_knots_merge_e2e.py` |
| **Triton `Arrow-SGMV` (`kernels/arrow_sgmv.py`)** | Single `BLOCK_M` autotune cache thrashing between `B=1` decode and `B=64` prefill on Ampere (`108` SMs) | Added `compute_segment_bucket` (`seg_bucket` `0..4`) to `@triton.autotune` keys + `BLOCK_M=128, num_stages=3, num_warps=8` Ampere tile configs | `test_budget.py`, `test_triton_parity.py` |
| **`GpuBudgetGuard` (`core/budget.py`, `config.py`)** | Cloud runaway spend; `A100-40GB` over-billed at `80GB` rate; `--smoke` false-trip on `A100-80GB` | Separate `e2e_a100_40gb` (`₹177.00/hr`) & `e2e_a100_80gb` (`₹223.02/hr`) GST-inclusive rates; VRAM-based auto-detection (`< 60 GiB`); accurate `0.8s/prompt` smoke reservation (`~₹3.22 < ₹10.00` on `A100-80GB`) | `test_budget.py`, `test_recipe_smoke.py` |
| **`vLLM V1` Plugin (`serving/vllm_plugin.py`)** | `vLLM` `LinearBase` layers (`RowParallelLinear`, `ColumnParallelLinear`) return `(output, bias)` tuples; fused `QKVParallelLinear` width mismatch; unvalidated env vars | Tuple `(output, bias)` unpack/repack in `MoLoRALinearAdapter.forward`; fused width guard; `__getattr__` proxy to `base_layer`; `LORASPEC_ALLOWED_ADAPTER_ROOT` & strict numeric env validation | `test_vllm_plugin.py` |
| **FastAPI Studio Gateway (`serving/gateway.py`)** | Event-loop stalls during 252-layer SVD/KnOTS requests; path traversal; unbounded payloads / WS floods; missing security headers | `asyncio.to_thread(...)` CPU offload; `LORASPEC_PUBLIC_DEMO_LOCK=true` + `LORASPEC_ALLOWED_ADAPTER_ROOT`; `max_length` schema bounds; `LORASPEC_MAX_WS_CLIENTS` (`128`); `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `COOP`; `/favicon.svg` + `replay:a30_m4` | `test_gateway_replay.py` |
| **Containers & CI (`Dockerfile*`, `.github/`)** | Root container user; bloated build context; unpinned Action/lockfile drift | Non-root `USER loraspec` (`UID 10001`); `read_only: true` + `no-new-privileges:true` in `docker-compose.yml`; slim `.dockerignore`; `dependabot.yml` (`github-actions`, `uv`, `npm`) + Issue/PR templates | `ci.yml`, `release.yml`, `test_gateway_replay.py` |

### What Remains Optional Post-`v1.0` (Honest Engineering Boundaries)

1. **Optional Live `NVIDIA A100` Empirical Sweep (`§2` below)**: `GATE-6` and `GATE-7` are already verified on live **`NVIDIA A30` (`24 GB HBM2`, `SM 8.0` Ampere)** at **`~₹263.67 INR`** total spend (`₹2,736.33` remaining under the `₹3,000` cap). Running on an `A100` is optional but high-leverage for publishing live `2,039 GB/s` HBM2e roofline curves and re-running the post-audit `config.yaml` defaults.
2. **Native `vLLM V1` C++/CUDA-Graph `PunicaWrapper` Integration (`v1.1` Roadmap)**: Today, `loraspec_molora` attaches via `vllm.general_plugins` post-model-load hooks (`MoLoRALinearAdapter`) in eager mode (`--enforce-eager`). Full piecewise `torch.compile` / CUDA-Graph capture inside `vLLM V1` `GPUModelRunner` requires registering a custom `torch.library.custom_op` around `triton_arrow_sgmv_forward` with pre-allocated `max_segment_len_upper_bound=num_tokens` (already supported by `build_segment_metadata(..., max_segment_len_upper_bound=...)`).
3. **Zero-Cost Public Cloud Demo Deployment (`₹0/month`)**: Pushing `Dockerfile` (`DEMO_REPLAY=true`, `LORASPEC_PUBLIC_DEMO_LOCK=true`, `USER loraspec`) to a free **Hugging Face Docker Space** (`port: 8000`) gives readers a 1-click live interactive Studio URL in `README.md` without exposing any GPU or server filesystem.

---

## 2. Optional `NVIDIA A100` Run: Decision Rationale & Budget Math

### Why Run `A100` When `A30` Already Passed?

1. **Live `2,039 GB/s` HBM2e Roofline vs. `933 GB/s` `A30`**: `Arrow-SGMV` is HBM-bandwidth-bound at small/medium decode batch sizes (`B = 1..16`) and compute-tiled at `B = 32..64`. Measuring `e2e_a100_80gb` (or `e2e_a100_40gb`) replaces projected `A100` points in `assets/demo_replays/a100_roofline_bundle.json` with live CUDA Event receipts alongside `A30`.
2. **Validating the Post-Audit `v1.0.0` Recipe Hyperparameters**:
   - On the first `A30` run, `loraspec audit` caught `rust-lora` rank collapse (`0.092` utilization, `0.0000` training loss) and `GenKnowSub` sign dominance (`use_gks=true` at `r_out=32`), which explained why `knots_ties` scored `60.0%` single-domain (while beating `peft_ties` `3.5x` on compositional tasks: `19.4%` vs `5.6%`) and why `molora_temperature=1.0` yielded diffuse `0.6931` 2-expert entropy on `2048`-dim normalized hidden states.
   - `recipes/molora_knots_benchmark/config.yaml` now encodes the exact spectral-audit fixes:
     - `rust-lora`: `learning_rate: 1.0e-4`, `train_steps: 160` (prevents rank collapse)
     - `knots_target_rank: 48` (`>= 90%` singular energy retention) & `use_gks: false`
     - `molora_temperature: 0.05` (sharpens cosine Top-2 routing purity on `d_in=2048`)
     - `max_new_tokens: 384` + ChatML `tokenizer.apply_chat_template(...)` + balanced-brace JSON scorer
   - Running this updated config on `A100` turns the diagnostic story into a closed-loop **"Audit -> Fix -> Verify"** causal improvement table.

### Projected `A100` Wall-Clock & GST-Inclusive INR Cost

| Phase | Command | Est. Time (`A100`) | `A100-40GB` (`₹177.00/hr`) | `A100-80GB` (`₹223.02/hr`) |
|---|---|---|---|---|
| **Step 1: Gate Suite + Smoke (`< ₹10` cap)** | `pytest -v` + `prepare_adapters.py --smoke` + `eval_4arm.py --smoke` | `~2.5 min` | `~₹7.38` | `~₹9.29` |
| **Step 2: M2 Synthetic Roofline (`B=1..64`, FP16/BF16)** | `loraspec bench --synthetic --no-smoke` | `~1.5 min` | `~₹4.43` | `~₹5.58` |
| **Step 3: M4 Train 6 Experts (`Qwen2.5-3B`, BF16 + TF32)** | `prepare_adapters.py --no-smoke` (`1,260` total steps) | `~10–14 min` | `~₹29.50–₹41.30` | `~₹37.17–₹52.04` |
| **Step 4: M4 4-Arm Eval (`76` prompts × `5` arms + Real Roofline)** | `eval_4arm.py --no-smoke` | `~18–24 min` | `~₹53.10–₹70.80` | `~₹66.91–₹89.21` |
| **Total Optional `A100` Pass** | End-to-end including setup & teardown | **`~35–42 min`** | **`~₹95–₹125 INR`** | **`~₹120–₹156 INR`** |

- **Cumulative Project Spend After `A100` Pass**: `₹263.67 + ~₹156 = ~₹420 INR` (**`14.0%` of the `₹3,000` ceiling**, leaving `> ₹2,580 INR` unspent).

---

## 3. Step-by-Step E2E Cloud `NVIDIA A100` Execution Runbook

### Step 0: Provision & Bootstrap (`CUDA 12.4+` / `12.8`, Ubuntu 22.04/24.04)

```bash
ssh root@<E2E_A100_IP>
nvidia-smi  # Confirm NVIDIA A100-SXM4-40GB or 80GB + Driver >= 550

curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

git clone https://github.com/sashwat2212/loraspec.git
cd loraspec
git checkout feat/v1-hardening-brand-a100  # or main once merged

uv venv --python 3.12
uv sync --extra spectral --extra studio --extra study --dev
uv pip install --index-url https://download.pytorch.org/whl/cu128 "torch>=2.6,<2.11" triton

uv run --no-sync loraspec doctor
```

### Step 1: Mandatory Full Test Suite & `< ₹10` Smoke Circuit-Breaker Gate

Never launch `--no-smoke` before all 3 commands below exit `0`:

```bash
# 1. Verify all CPU + CUDA Triton parity tests pass on A100 SM 8.0
uv run --no-sync pytest -v

# 2. Smoke-train all 6 heterogeneous adapters (10 steps each, < ₹10 cap)
uv run --no-sync python recipes/molora_knots_benchmark/prepare_adapters.py \
  --backend hf_cuda \
  --hardware auto \
  --smoke \
  --out-dir /tmp/a100_smoke_adapters

# 3. Smoke-run all 4 arms + kernel parity sweep (< ₹10 cap)
uv run --no-sync python recipes/molora_knots_benchmark/eval_4arm.py \
  --backend hf_cuda \
  --hardware auto \
  --smoke \
  --adapters-dir /tmp/a100_smoke_adapters \
  --out-dir /tmp/a100_smoke_eval

rm -rf /tmp/a100_smoke_adapters /tmp/a100_smoke_eval
```

### Step 2: Run Isolated Synthetic Roofline (`M2` `A100` Gate)

```bash
mkdir -p benchmarks/cuda_a100_m2_gate
uv run --no-sync loraspec bench \
  --synthetic \
  --no-smoke \
  --hardware auto \
  --batch-sizes 1,4,16,32,64 \
  --seq-len 64 \
  --dtypes fp16,bf16 \
  --max-cost-inr 250 \
  --out-dir benchmarks/cuda_a100_m2_gate
```

### Step 3: Train the 6 Regularized `v1.0.0` Experts (`--no-smoke`, Checkpoint-Resumable)

```bash
mkdir -p benchmarks/cuda_a100_m4_study
uv run --no-sync python recipes/molora_knots_benchmark/prepare_adapters.py \
  --config recipes/molora_knots_benchmark/config.yaml \
  --backend hf_cuda \
  --hardware auto \
  --no-smoke \
  --resume \
  --max-cost-inr 600 \
  --out-dir artifacts/a100_m4_adapters

cp artifacts/a100_m4_adapters/prepare_manifest.json benchmarks/cuda_a100_m4_study/
```

### Step 4: Run Full 4-Arm Evaluation & Real-Adapter `A100` Roofline (`--no-smoke`)

```bash
uv run --no-sync python recipes/molora_knots_benchmark/eval_4arm.py \
  --config recipes/molora_knots_benchmark/config.yaml \
  --adapters-dir artifacts/a100_m4_adapters \
  --out-dir artifacts/a100_m4_eval \
  --backend hf_cuda \
  --hardware auto \
  --no-smoke \
  --resume \
  --max-cost-inr 800

cp artifacts/a100_m4_eval/ablation_summary.json benchmarks/cuda_a100_m4_study/
cp artifacts/a100_m4_eval/benchmark_suite.json benchmarks/cuda_a100_m4_study/
cp artifacts/a100_m4_eval/audit/report.json benchmarks/cuda_a100_m4_study/audit_report.json
cp artifacts/a100_m4_eval/recorded_sessions.jsonl benchmarks/cuda_a100_m4_study/
```

### Step 5: Pull Receipts Locally, Terminate GPU Node Immediately & Re-Export Figures

```bash
# On your MacBook BEFORE doing any local plotting — pull JSON receipts, then DESTROY the E2E A100 node!
scp -r root@<E2E_A100_IP>:/root/loraspec/benchmarks/cuda_a100_* ./benchmarks/

# Confirm node is terminated in the E2E MyAccount console so billing stops immediately!

# Regenerate 2400x1350 2x-DPI social figures & TECHNICAL-REPORT tables locally at ₹0:
uv run python scripts/export_social_assets.py \
  --eval-dir benchmarks/cuda_a100_m4_study \
  --bench-json benchmarks/cuda_a100_m4_study/benchmark_suite.json \
  --audit-json benchmarks/cuda_a100_m4_study/audit_report.json \
  --out-dir assets/social \
  --no-dry-run \
  --update-report
```

