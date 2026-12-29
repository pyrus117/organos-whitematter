# Step 7-Diag Result — 50M Decay-to-Zero Isolation Branch from 450M `ckpt_pre_decay.pt` — 2026-11-26

**Headline Verdict (`PREREG_step7_diag.md` §2, commit `a9a8e7b`, RX 9060 XT, exact same final 50M windows as Step 7, single variable `min_lr_ratio: 0.1 → 0.0`):**
- **Formal Verdict: `PLATEAU_COOKED` (`final_val_loss = 3.31886` nats > `3.305` threshold).**
- **Exact Outcome:** Decaying linearly from `0.008 → 0.0` over the final 50M tokens (`3,052` steps, `25.0m` wall, `38,284 tok/s`, `8,054 MiB` VRAM, `0` skips) recovered **`−0.02351` nats** over Step 7 (`3.34237 → 3.31886`, **`1.2387` exact BPB**) and nudged `−0.01318` nats below 200M Cosine Arm B (`3.33204` nats / `1.2436` exact BPB).
- **Decisive Root-Cause Proof:** Even decaying all the way to `lr = 0.0` recovered only `−0.0235` nats (still ~`0.14` nats short of healthy 500M scaling `~3.18`), and the inflated trunk norms barely budged (`||embed||_2 = 2,198.4`, `||head||_2 = 868.5`, `||b2.qkv||_2 = 101.42`, `loop_gate_bias = −0.201`, **`share > |15| = 4.53%`**).
- **Root Cause Identified:** In `src/organos/optim.py`, `adam_mult = 1.0` ran **AdamW at full Muon LR (`0.008`, 4–8× standard AdamW LR) with `weight_decay = 0.0`** on `embed.weight`, `head.weight`, and `loop_gate_bias`. In 200M Cosine (`12k` steps, decaying from step 200), this barely stayed below boiling (`||head|| = 489`, `||embed|| = 929`, `2.12%` softcap saturation). Held flat for `27,465` steps under WSD, AdamW `8e-3` + `wd = 0` permanently cooked the trunk norms (`embed` 2.4×, `head` 1.8×, `4.53%` logit saturation, `loop_gate_bias` inverted `+0.76 → −0.20`).

---

## 1. Cooldown Curve (5M-Token Cadence, Full 2.1M Val, `lr: 0.008 → 0.0`)

| Branch Step | Total Tokens | Approx LR | Val Nats | Exact BPB | `Δno_theme` | `\|\|head\|\|₂` |
|---:|---:|---:|---:|---:|---:|---:|
| *Pre-Decay* | *449.99M* | *`0.0080`* | *`3.71377`* | *`1.3861`* | *`+1.1196`* | *`900.4`* |
| 305 | 454.99M | `0.0072` | `3.69112` | `1.3776` | `+1.1218` | `900.1` |
| 610 | 459.98M | `0.0064` | `3.63840` | `1.3580` | `+0.9803` | `897.9` |
| 915 | 464.98M | `0.0056` | `3.60504` | `1.3455` | `+1.0041` | `894.5` |
| 1,220 | 469.98M | `0.0048` | `3.56043` | `1.3289` | `+0.9883` | `890.4` |
| 1,525 | 474.98M | `0.0040` | `3.52074` | `1.3141` | `+1.0064` | `885.7` |
| 1,830 | 479.97M | `0.0032` | `3.47980` | `1.2988` | `+1.0151` | `880.8` |
| 2,135 | 484.97M | `0.0024` | `3.43893` | `1.2835` | `+1.0007` | `876.2` |
| 2,440 | 489.97M | `0.0016` | `3.39178` | `1.2659` | `+0.9583` | `872.4` |
| 2,745 | 494.96M | `0.0008` | `3.34849` | `1.2498` | `+1.0087` | `869.6` |
| **3,052** | **499.99M** | **`0.0000`** | **`3.31886`** | **`1.2387`** | **`+0.9778`** | **`868.6`** |

- **Final diagnostics:** `live = 100%`, `fire_rate = 8.05%`, `lateral_share = 6.20%`, `qk_gain_max = 2.794`, `||embed||_2 = 2,198.4`, `||b2.qkv||_2 = 101.42`, `gate_bias = −0.201`, raw logits `std = 5.78`, `max = 52.75`, **`share > |15| = 4.5330%`**.

---

## 2. Prescriptive Fix for Step 7B (Clean 500M–4B Scaling Recipe)
1. **Decouple AdamW LR from Muon LR (`adam_mult = 0.25–0.30`):** Drops AdamW on `embed`, `head`, `loop_gain`, `loop_gate_bias`, and `qk_gain` from `8e-3` down to a sane `~1.5e-3 – 2e-3`.
2. **Add weight decay to `head.weight` (and optionally `embed.weight`, e.g. `0.05–0.1`):** Directly enforces Opus Audit #7, keeping `||head||_2` bounded and preventing pre-softcap logit saturation (`|raw| > 15`).
3. **Cooler WSD plateau OR Cosine + Decay to `0.0`:** For WSD at ≥500M–4B scale, use gentler plateau Muon LR (`lr = 0.005–0.006`), `decay_ratio = 0.15–0.20`, and **`min_lr_ratio = 0.0`** (or 500M Cosine with `min_lr_ratio = 0.0` as an A/B sanity anchor).
