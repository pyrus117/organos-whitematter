# Pre-Registered Experiment Plan (`GAP-11`): 50M WhiteMatter `ff_wm` vs Control & Clean Linear Limbic Ablation (Colab TPU `v6e-1`)

**Date registered:** 2026-12-20  
**Target hardware:** Single-chip Google Colab TPU `v6e-1` (Pure-JAX + SplashAttention, `src/organos_wm/staged_train_tpu.py`)  
**Launcher script:** `scripts/run_gap11_ablation_colab.py`  
**Base seed (user-chosen fresh random integer):** **`1836311903`** (`F(46)`)  
**Paired multi-seed set:** **`[1836311903, 1836311904, 1836311905]`** (run Seed 0 first for a ~3.5h read, then Seeds 1–2 in the same or next session for a full ~10.5h 3-seed closure!)

---

## 1. Scientific Questions

Following `GAP-09` (measured `−56.25%` GPU KV / `2×–3×` 16K serving concurrency) and `GAP-10` (50M × 20B 16K passkey `100%/99.2%/94.2%`, `33/33` doc gain, LIF gate bypassed at `95%` fire rate, scalar Limbic recovering only `2.3%–2.6%` of hard KV-wipe damage), two high-leverage questions remain before locking the 1B architecture:

1. **WhiteMatter Parity (`ff_wm` vs Full-KV Control):** At equal tokens (`500M` = `10` tok/param) and matched parameter count (`~49.0M`), does feedforward WhiteMatter (`k = 7/16` KV channels, `−56.25%` KV) match a standard `16/16` full-KV Transformer control across all 5 domains?
2. **Does Clean Linear Limbic Earn Its Keep?** With the bypassed LIF spiking gate removed (`limbic_mode="linear"`), does adding the tiny continuous multi-timescale Limbic path (`+164k` params, `+0.33%` of model) + MoE router priming beat pure `ff_wm` with `use_limbic=False`, or is Limbic-free WhiteMatter just as good and faster?

---

## 2. Exact 3-Arm Design (Matched within `±0.28%` Parameters)

All three arms share identical `D=256`, `4q/2kv` (`head_dim=64`), `2` Local Prelude (`W=256`) + `4` Global Mid + `2×4` Looped Core + `2` Wide MoE (`24×640` top-2 + `512` shared), bigram hash (`16,384 × 64`), `rope_base=50,000`, `moe_bias_lr=0.005` (frozen at 80% of Stage 1), and **`kv_evict_train_frac=0.0`** (clean unconfounded LM objective).

| Arm Label | Base Preset | `cfg_overrides` | Total Params | Non-Embed Params | KV Bytes/tok (BF16) |
|---|---|---|---:|---:|---:|
| **`ctrl_std_50m`** | `control_wm_50m` | `{}` | `49,051,181` | `32,273,965` | `8,192 B` (`16/16`) |
| **`wm_linear_limbic_50m`** | `organos_wm_50m` | `{"limbic_mode": "linear", "kv_evict_train_frac": 0.0}` | `49,151,924` (`+0.21%`) | `32,374,708` | `3,584 B` (`7/16`, **−56.25%**) |
| **`wm_no_limbic_50m`** | `organos_wm_50m` | `{"use_limbic": False, "kv_evict_train_frac": 0.0}` | `48,916,145` (`−0.28%`) | `32,138,929` | `3,584 B` (`7/16`, **−56.25%**) |

---

## 3. Training Schedule & Compute Budget

* **Sequence length:** `2,048` (`batch_size = 64`, `micro_batch_size = 32`, `tokens_per_step = 131,072`).
* **2-stage WSD schedule (80% stable + 20% linear cooldown, zero `src/` edits):**
  * `stage1_2k_stable`: `400,000,000` tokens (`3,052` steps) — `150`-step linear warmup to `peak_lr = 0.004`, constant plateau, MoE biases freeze at 80% (`step 2,442`).
  * `stage2_2k_decay`: `100,000,000` tokens (`763` steps) — linear LR decay `0.004 → 0.0`.
  * **Total per run:** `500,000,000` tokens (`3,815` steps = `10.2` tok/param).
* **Validation (mandatory):** Ensure `val_{fineweb,philosophy,code,math,books}.bin` are staged inside `/content/data_32k_20b/` so `run_staged_pretrain_tpu` evaluates all 5 domains (`eval_batches_per_domain = 16`, i.e., `16 × 32 = 512` windows / `1.05M` tokens per domain) automatically at the end of every run.
* **Estimated wall time on Colab TPU `v6e-1` (`~115k–130k tok/s`):**
  * **1 seed (`1836311903`, 3 runs):** `~3.2–3.8 hours` total.
  * **3 paired seeds (`1836311903..1836311905`, 9 runs):** `~10–11.5 hours` total (fits cleanly in one 24h Colab session, with automatic Drive checkpointing & resume).

---

## 4. Pre-Registered Decision Rules (Locked Before Running)

Primary metric: **5-domain mean 2K validation loss** (`mean_5dom`, lower is better).  
Secondary metrics: per-domain losses, training `tok/s` overhead vs `ctrl_std_50m`, skipped steps, and `moe_min` health.

### Decision 1 — WhiteMatter `ff_wm` vs Full-KV Control (`best_wm - ctrl_std_50m`)
* **PASS (Parity Confirmed at `−56.25%` KV):** Paired 3-seed mean `Δ ≤ +0.010` nats (or 1-seed `Δ ≤ +0.010` pending Seeds 1–2) with `0` skipped steps and healthy MoE balance.
* **WARN / REGRESS:** Paired 3-seed mean `Δ > +0.020` nats with all 3 seeds positive (`wm` worse than `ctrl` on 3/3 seeds) → investigate KV router width/channels before 1B.

### Decision 2 — Keep Clean Linear Limbic vs Drop Limbic (`wm_linear_limbic_50m - wm_no_limbic_50m`)
* **KEEP CLEAN LINEAR LIMBIC:** Paired 3-seed mean `Δ ≤ −0.010` nats **AND** same sign on ≥2/3 (ideally 3/3) seeds → clean linear Limbic earns its keep; ship it in Organos-WM v1.5 / 1B (without the bypassed LIF gate).
* **DROP LIMBIC FROM V1 (Simplify to Pure WhiteMatter):** Paired 3-seed mean `Δ > −0.010` nats (tie or worse) → drop Limbic from Organos-WM v1 to eliminate both training slowdown and eager `B=1` decode overhead, and reserve episodic/cross-wipe memory for matrix-valued V2 (Active Hippocampus / fast-weight state).

---

## 5. Exact Colab TPU `v6e-1` Launch Commands

### Step 0 — Smoke check (~2 minutes, local `/content` disk)
```bash
python3 /content/run_gap11_ablation_colab.py \
  --code-tar /content/organos_wm.tar.gz \
  --data-dir /content/data_32k_20b \
  --smoke
```

### Step 1 — Run Seed 0 (`1836311903`, all 3 arms, ~3.5 hrs, saved to Drive)
```bash
python3 /content/run_gap11_ablation_colab.py \
  --code-tar /content/organos_wm.tar.gz \
  --data-dir /content/data_32k_20b \
  --out-dir /content/drive/MyDrive/organos/wm_runs/gap11_50m_ablation \
  --seeds 1836311903
```

### Step 2 — Full 3-Seed Paired Closure (`1836311903,1836311904,1836311905`, ~10.5 hrs total; auto-skips completed Seed 0!)
```bash
python3 /content/run_gap11_ablation_colab.py \
  --code-tar /content/organos_wm.tar.gz \
  --data-dir /content/data_32k_20b \
  --out-dir /content/drive/MyDrive/organos/wm_runs/gap11_50m_ablation \
  --seeds 1836311903,1836311904,1836311905
```

When finished, copy `gap11_summary.json` (plus each arm's `summary.json`) into `paper/evidence/sources/gap11_50m_ablation/` to close `GAP-11` cleanly.
