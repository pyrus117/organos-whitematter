---
type: experiment
project: "hyper-router llm"
id: "Organos-350M T1"
status: failed
registered: 2026-11-28
finished: 2026-12-14
source: "/home/nate/Projects/hyper-router llm/PREREG_organos_350m.md:97"
---

# hyper-router llm - Organos-350M 2B tranche

Project note: [[hyper-router llm]]. Findings from this run: [[hyper-router llm - Organos-350M misses the 2B kill check]] and [[hyper-router llm - Organos-350M leads the 110M proxy before the proxy decays]]. Pre-registration: `/home/nate/Projects/hyper-router llm/PREREG_organos_350m.md`. That file exists on the git branch `scale-350m`, not in the main working tree. Run folder on Drive: `personal:organos/scale_350m/runs/organos_350m_hybrid_20b/`, mounted locally at `/home/nate/gdrive/personal/organos/scale_350m/runs/organos_350m_hybrid_20b/`. Gate decisions: `/home/nate/gdrive/personal/organos/scale_350m/decisions.json`.

Terms used below. A nat is the unit the loss is measured in; lower is better. `val_fineweb` is the loss on held-out FineWeb-Edu text. A tranche is one slice of a longer planned training run. A kill check is a registered test that ends the plan if it fails. The learning rate (LR) is the step size of training. A decay is the planned fall of the LR to near zero at the end of a run. The proxy is the smaller 110M-parameter model that stands in for the flagship. CU is a Colab compute unit, the currency Colab bills in.

## Question

Does the 350M-parameter hybrid model, trained on a TPU, keep a clear lead over the 110M proxy at 2.0B tokens, the first tranche of a planned 20B-token run? The registered bar is 0.05 nats better.

## Pre-registered test

Registered 2026-11-28. The check is Gate 3 in section 5 of the pre-registration (line 97): "`val_fineweb` at `2.0B` must be `>= 0.05` nats below the `110M` proxy at `2.0B`." Fail means the 350M plan stops. Source for all setup facts below: `PREREG_organos_350m.md` section 1 and section 4, and the Colab notebook cell 4 (`notebooks/organos_350m_tpu_colab.ipynb`), both on branch `scale-350m`.

- **Model:** Organos-350M, hybrid architecture (Limbic memory plus Mode B). 342.5M total and 275.4M non-embedding parameters. Width 1024, 8 heads of 128, 18 layers (30 effective layers), untied 32,768-token vocabulary, context 2048, 262,144 tokens per step.
- **Hardware and code:** Google Colab TPU v6e-1 (32 GiB of HBM, the chip's memory). JAX, `organos_jax.train_tpu`. Muon optimizer, selective remat, splash attention.
- **Learning rate:** peak 0.00277, which is the winning 110M proxy LR of 0.0032 times 0.866 (the pre-registration's width transfer rule). Warmup 500 steps, then constant to the end of the tranche. No decay. Source: `decisions.json` (`flagship_lr`, `winning_110m_lr`) and the `lr` column of `metrics.jsonl`.
- **Data:** a 20B-token multi-domain pack: FineWeb-Edu 46%, Stack-Edu 15%, FineMath 12%, books 10%, science and medicine 8%, philosophy 5%, legal 4%. Seed 0.
- **This tranche:** `--max-steps 7630`, which is 2.0B tokens of the planned 20B (76,294 steps).

## Result

**Nate closed the research here on 2026-12-14. No cooldown test was run and no further compute is planned.** He was shown the kill-check result and three options: a fair cooldown test from the 2B anchor, continuing to 5B regardless, or stopping. He chose to stop.

### Kill check: failed as written

Source: `runs/organos_350m_hybrid_20b/metrics.jsonl`, eval event at step 7630, and `decisions.json` (`hybrid_2p0b`). Both files agree.

| | `val_fineweb` at 2.0B | 
|---|---|
| 350M hybrid (step 7630) | 2.9983 (2.998304; val_bpb 0.980597) |
| 110M hybrid proxy, seed 0 (step 7629) | 2.9723 (2.972314) |
| 350M minus 110M | +0.0260 nats (350M worse) |
| Required | -0.05 or lower |

The 350M missed the bar by 0.076 nats. Only one 110M seed ran to 2.0B (seed 0).

### Full eval tables

Validation loss in nats by domain, every 0.25B tokens, from the eval events in `metrics.jsonl` of each run (`runs/organos_350m_hybrid_20b/` and `runs/gate2_110m_hybrid_s0/`).

350M hybrid, LR 0.00277, no decay:

| step | tokens | fineweb | philosophy | code | math | books |
|---|---|---|---|---|---|---|
| 954 | 0.250B | 3.5278 | 3.8916 | 2.7496 | 2.5366 | 2.9269 |
| 1908 | 0.500B | 3.2609 | 3.4542 | 2.4917 | 2.3082 | 2.7101 |
| 2862 | 0.750B | 3.1530 | 3.3712 | 2.4075 | 2.2272 | 2.7403 |
| 3816 | 1.000B | 3.0983 | 3.3073 | 2.3425 | 2.1816 | 2.7030 |
| 4770 | 1.250B | 3.0597 | 3.2766 | 2.3130 | 2.1389 | 2.5699 |
| 5724 | 1.501B | 3.0352 | 3.2288 | 2.2895 | 2.1215 | 2.5416 |
| 6678 | 1.751B | 3.0129 | 3.2034 | 2.2692 | 2.0976 | 2.5173 |
| 7630 | 2.000B | 2.9983 | 3.1454 | 2.2605 | 2.0841 | 2.4998 |

110M hybrid proxy, seed 0, LR 0.0032 with a decay late in the run:

| step | tokens | fineweb | philosophy | code | math | books |
|---|---|---|---|---|---|---|
| 954 | 0.250B | 3.5850 | 3.9352 | 2.8059 | 2.5879 | 2.9712 |
| 1908 | 0.500B | 3.3656 | 3.5777 | 2.5944 | 2.3983 | 2.7932 |
| 2862 | 0.750B | 3.2707 | 3.5022 | 2.4811 | 2.3289 | 2.8357 |
| 3816 | 1.000B | 3.2220 | 3.4275 | 2.4300 | 2.2871 | 2.8019 |
| 4770 | 1.250B | 3.1881 | 3.4307 | 2.3977 | 2.2480 | 2.6656 |
| 5724 | 1.501B | 3.1662 | 3.3823 | 2.3773 | 2.2334 | 2.6403 |
| 6678 | 1.751B | 3.0618 | 3.2332 | 2.2829 | 2.1419 | 2.5507 |
| 7629 | 2.000B | 2.9723 | 3.1052 | 2.2026 | 2.0639 | 2.4738 |

Seed 1 of the 110M hybrid has only two evals (`runs/gate2_110m_hybrid_s1/metrics.jsonl`): fineweb 3.5907 at 0.25B and 3.3704 at 0.50B, against seed 0's 3.5850 and 3.3656. The seeds agree within 0.006 at those points.

### Equal-token difference

350M minus 110M seed 0 on `val_fineweb`, same token count. Negative means the 350M is better. Computed from the two tables above, as listed in the facts file.

| tokens | 0.250B | 0.500B | 0.750B | 1.000B | 1.250B | 1.501B | 1.751B | 2.000B |
|---|---|---|---|---|---|---|---|---|
| difference | -0.0573 | -0.1047 | -0.1177 | -0.1237 | -0.1283 | -0.1309 | -0.0489 | +0.0260 |

Other domains, 350M minus 110M. At 1.5B: philosophy -0.1535, code -0.0878, math -0.1119, books -0.0987. At 2.0B: philosophy +0.0402, code +0.0579, math +0.0202, books +0.0260.

### The two models were at different points in the LR schedule

The `lr` column of `metrics.jsonl` shows this.

- 110M proxy (`runs/gate2_110m_hybrid_s0/metrics.jsonl`): 0.0032 until about step 5,500, then 0.00265 at step 6050, 0.00173 at step 6600, 0.00081 at step 7150 and 1.68e-06 at the last step, 7629. The decay covers roughly the last 25% of its run, about the last 0.5B tokens.
- 350M (`runs/organos_350m_hybrid_20b/metrics.jsonl`): 0.00277 at every sampled step from 550 to 7630. No decay.

At 2.0B the proxy had finished its decay and the 350M had not. The registered check compares a decayed small model with an undecayed large one. How much the decay is worth was not measured. For scale, the 110M's own loss fell from 3.0618 at 1.751B to 2.9723 at 2.000B, 0.0895 nats, during that decay. A cooldown of the 350M from the 2B anchor would have measured the 350M's own gain from a decay. It was not run.

### Health fields at 2.0B

Source: the eval event at step 7630 in `metrics.jsonl`.

| domain | fire_rate_mean | live_in_band_frac | softcap_sat_frac |
|---|---|---|---|
| fineweb | 0.0698 | 0.7812 | 0.860 |
| philosophy | 0.1518 | 0.3594 | 0.829 |
| code | 0.09744 | 0.4219 | 0.890 |
| math | 0.08867 | 0.6328 | 0.922 |
| books | 0.07766 | 0.6172 | 0.894 |

- `qk_gain_cap_frac` was 0.0 (bar: at most 25% of heads at the cap). Met.
- `fire_rate_mean` is inside the registered band of 0.04 to 0.16 in every domain. Met.
- `limbic_health`: theta_mean 2.9771, theta_max 8.4838, beta_median 0.9347.
- Across all eight evals `softcap_sat_frac` ranged from 0.212 to 0.922 and rose steadily: 0.212 to 0.437 at 0.25B, 0.829 to 0.922 at 2.0B. The 110M proxy shows the same pattern, 0.834 to 0.953 at 2.0B.
- **Unresolved:** the pre-registration's monitor says "pre-softcap logit saturation <= 5%". If `softcap_sat_frac` is that quantity, the bar was exceeded at every eval of both models. The pre-registration does not name the field, so the match was not confirmed. The same caution applies to `live_in_band_frac` against Gate 2's ">= 95% nodes live with firing rate in [0.04, 0.16]". The 350M's values at 2.0B are 0.36 to 0.78 and the 110M's are 0.39 to 0.77. Neither field-name match was resolved.

### Gate history before the run

Gate 1 (TPU bring-up). Sources: `runs/gate1_bench_350m/gate1_summary.json` and `runs/gate1_v2_350m/gate1_summary.json`.

| | first bench (300 steps) | v2 (15 steps, after a speed-up commit) | pre-registered bar |
|---|---|---|---|
| tokens per second | 39,229.8 | 55,030.6 | >= 85,000 (v6e-1) |
| cold compile | 35.49 s | 33.73 s | <= 10 min |
| recompiles after step 0 | 0 | 0 | 0 |
| peak HBM | 15.983 GiB (51.16%) | 16.983 GiB (54.36%) | <= 85% |
| scan share of step | 0.86% | 1.2% | <= 8% |
| bank share of step | 1.65% | 2.24% | <= 10% |
| NaN steps | 0 | 0 | 0 |
| step-0 loss gap, TPU vs CPU | 2e-06 | 1e-06 | <= 2e-3 |
| resume batch hash match | true | true | true |

Gate 1 met every bar the pre-registration text lists except throughput. 55,030.6 tokens per second is below the bar of 85,000. The run went ahead at about 55k.

Unresolved: the comment at the top of the notebook's Gate 1 cell (cell 2 of `notebooks/organos_350m_tpu_colab.ipynb` on branch `scale-350m`) also lists "splash_tpu_check fwd/bwd <= 1e-4". The summaries record `local_fwd_max_diff` 0.0115895 and `local_bwd_max_rel` 0.0047552 (first bench) and 0.0047535 (v2). If those are the quantities that bar means, it was exceeded. The bar is not in the pre-registration text, and no note or file in this session says whether it was reviewed before launch.

Gate 2 (the 110M proxy). Source: `decisions.json`.

- **LR sweep, 1.0B tokens each:** 0.0016 gave 3.111312, 0.0023 gave 3.093005, 0.0032 gave 3.089851. The winner, 0.0032, is the top value in the sweep. The pre-registration says to extend the sweep by one step if the winner is at an edge, and the notebook's own message says "Check NOT at sweep edge before Cell 3B". No extension was run.
- **Hybrid against flat at equal wall-clock, seed 0 only:** hybrid at 2.0B tokens 2.972314, flat (`loop_flat`) at 2.42B tokens 2.949412. Flat minus hybrid is -0.022902, so flat was ahead. The rule needed the hybrid to win by at least 0.015 nats on a 2-seed mean with the same sign on both seeds. `gate2_pass` is false. Hybrid seed 1 only reached 0.5B tokens, so the 2-seed test was never completed.
- **Hybrid against flat at equal tokens, seed 0, 1.5B tokens:** hybrid was ahead in all five domains: fineweb 0.0073, philosophy 0.0247, code 0.0132, math 0.0091, books 0.0075 (`gate2_seed0_equal_tok_1p5b_delta`).
- **110M throughput probe:** hybrid 97,812.5 tokens per second, flat 118,443.1.
- **Override:** `decisions.json` `gate2_override` reads "User selected Organos-350M hybrid (Limbic+Mode B won all 5 domains at equal tokens, +0.0247 nats on philosophy, and drops from 21% to 3.4% overhead at 350M)." So the flagship was the hybrid (`flagship_arch: hybrid`) although the registered Gate 2 had failed. The flagship went ahead on Nate's override.

### Training behaviour

Source: `train_tranche_7630.log` and `metrics.jsonl`.

- Throughput held at 55.4k tokens per second (log lines range from 54.1k to 55.5k; 43.6k at step 1000 during an eval and checkpoint pause).
- Step 1 loss 10.3972, which is ln 32768, the loss of a uniform guess over the vocabulary. Train loss at step 7630: 2.689433. Zero skipped steps (`skipped: 0` in the last train row). No NaNs.
- Two separate launches with seed 0 gave the same loss at step 50 (8.9195), so the run is deterministic.
- Wall time: launched 2026-12-14 06:59 NZDT. The log was last written at about 17:13 NZDT, which includes the final eval and the 2B anchor write. 7630 steps at about 55.4k tokens per second is about 10 hours.

### Where the artifacts are

All under `/home/nate/gdrive/personal/organos/scale_350m/runs/organos_350m_hybrid_20b/` (Drive `personal:organos/scale_350m/runs/organos_350m_hybrid_20b/`):

- `anchors/anchor_2B/`: full state at step 7630. `weights.safetensors` 1,370,062,924 B, `opt_state.safetensors` 1,638,511,248 B, `meta.json` 243 B. This is the branch point for the cooldown test that was not run, and the only way to resume from here.
- `final.safetensors`: 1,370,062,924 B, the same size as the anchor weights. Not compared by hash.
- `milestones/milestone_step003815_1.00B.safetensors` and `milestones/milestone_step007630_2.00B.safetensors`: 685,042,448 B each (bf16 weights).
- `ckpt_latest/` and `ckpt_prev/` (rolling, written every 30 minutes), `metrics.jsonl`, `train_tranche_7630.log`.
- Elsewhere under `/home/nate/gdrive/personal/organos/scale_350m/`: `decisions.json` and the 110M and Gate 1 run folders (`gate2_110m_*`, `gate1_*`).

### Not done

- No cooldown test from `anchor_2B`, so the decay mismatch is unresolved by measurement.
- No 5B, 7.5B or 10B tranches. The notebook's later cells (Gate 3 tranches 2 to 6, PyTorch export) were not run.

## Lessons

**Research.** A registered kill check should compare models at the same phase of the learning-rate schedule. Both models should be undecayed, or both decayed after the same share of their run. Here the proxy's decay fell inside the 2.0B window and the 350M's did not, so the check measured the decay as much as it measured size. The 350M led by 0.057 to 0.131 nats at every equal-token point from 0.25B to 1.5B, before the proxy's decay began (see [[hyper-router llm - Organos-350M leads the 110M proxy before the proxy decays]]). That lead is a post hoc reading, not a result.

**Gates.** Three bars were missed or bent before the run began: Gate 1's throughput bar, a sweep winner at the sweep edge, and Gate 2 itself. The flagship went ahead on Nate's override. The override is recorded in `decisions.json`, so the overridden gates are on the record.

**Operations.** Source for this block: the session record of 2026-12-13 and 2026-12-14.

- **Lost first launch.** On the evening of 2026-12-13 the run reached about step 350 (train loss 4.2499) and the Colab VM was reclaimed about 25 minutes in, before the first 30-minute checkpoint. Nothing was saved and the run restarted from step 0. The cause was not established. Idle-VM billing around the failed attempts was about 12 CU in total.
- **Orphan session.** A Colab TPU request returned HTTP 503 or 502 (no capacity) many times. A request that timed out on the client side still allocated a VM. That left an orphan session that billed 7.10 CU per hour and could not be attached. The Colab CLI's `COLAB_CLI_REQUEST_TIMEOUT` environment variable lengthens the request timeout.
- **Drive auth.** Mounting Drive from a headless CLI session needs a person to click Allow in a browser (the Google account must match the Colab account) and press Enter. One mount attempt failed with HTTP 400 and the next worked.
- **Dropped connection.** The CLI's attached connection dropped at 13:46 NZDT ("Connection was lost") after 6 h 47 min. The VM and the run were unaffected and carried on to the end of the tranche.
- **Kernel queueing.** Any `colab exec` sent while the kernel is running a long cell (the notebook's `!tail -f --pid`) queues behind it and hangs.
- **Cost.** The v6e-1 billed 7.10 CU per hour. The pre-registration header says about 4.08 CU per hour. `colab usage` showed 336.54 CU at the start of the session and 251.36 CU after the VM was stopped, so **85.18 CU** were used. The 2B tranche itself was roughly 72 CU (10.2 h x 7.10). The rest was the lost first launch, idle waits and failed attempts.
- **Shutdown.** The VM was stopped on 2026-12-14 after the Drive copies were confirmed to match the VM copies byte for byte.

## Papers

None. No paper notes were written for this run.

## Concepts

[[Pre-registration]], [[Experimental gates]].

**TL:DR:** The 350M hybrid scored 2.9983 on `val_fineweb` at 2.0B tokens against the 110M proxy's 2.9723, which is 0.0260 nats worse when the registered kill check needed 0.05 better, so the check failed as written. The proxy had finished a learning-rate decay and the 350M had not, so the comparison was not like for like. From 0.25B to 1.5B tokens the 350M led by 0.057 to 0.131 nats. The run cost 85.18 CU, went ahead after Gate 1 missed its speed bar and Gate 2 failed, and was closed by Nate on 2026-12-14 with no cooldown test. The 2B anchor is saved on Drive.
