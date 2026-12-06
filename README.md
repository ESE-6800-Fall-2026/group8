# Energy-Aware Adaptive Speculative Decoding for Transformer Inference

**ESE 6800 Final Project, Fall 2026** · Ivy Jiang and Evelyn Li · University of Pennsylvania

This repository contains everything needed to reproduce the results in our report. We reimplement speculative decoding (Leviathan et al., ICML 2023) from scratch, measure GPU energy with NVML's cumulative energy counter, fit an energy model, and evaluate an energy-aware adaptive policy that chooses the draft length during generation under a latency budget.

All experiments run in **Kaggle notebooks** on an **NVIDIA Tesla T4 GPU**. The work is split into two notebooks that run in order:

| Notebook | What it does | Runtime (full) |
|---|---|---|
| **Part A** (`6800project_part_a.ipynb`) | Correctness checks, per-step profiling, and the 252-run tuning sweep | ~45 min |
| **Part B** (`6800project_part_b.ipynb`) | Reads Part A's results, runs all analysis, builds and evaluates the adaptive policy on held-out prompts, runs the optional experiments, and generates every figure | ~45 min (defaults), ~75 min (all optional parts on) |

**Part B depends on Part A's output.** Run Part A first, save its results, and attach them to Part B as a Kaggle dataset (step-by-step instructions below).

---

## Contents

1. [Repository layout](#1-repository-layout)
2. [Requirements](#2-requirements)
3. [Kaggle environment setup](#3-kaggle-environment-setup-both-notebooks)
4. [Step 1: Run Part A](#4-step-1-run-part-a)
5. [Step 2: Save Part A's results as a dataset](#5-step-2-save-part-as-results-as-a-kaggle-dataset)
6. [Step 3: Run Part B](#6-step-3-run-part-b)
7. [Where each report figure and table comes from](#7-where-each-report-figure-and-table-comes-from)
8. [Expected results](#8-expected-results)
9. [Troubleshooting](#9-troubleshooting)
10. [Notes on the setup](#10-notes-on-the-setup)

---

## 1. Repository layout

```
.
├── README.md                       # this file
├── 6800project_part_a.ipynb        # Part A: data collection
├── 6800project_part_b.ipynb        # Part B: analysis, policy, evaluation, figures
├── part_a_results/                 # (optional) our Part A outputs, for reference
└── part_b_results/                 # (optional) our Part B outputs and figures, for reference
```

If you only want to regenerate our analysis and figures without rerunning Part A, you can upload our included `part_a_results/` folder as a Kaggle dataset and skip straight to [Step 3](#6-step-3-run-part-b).

---

## 2. Requirements

- **A Kaggle account with phone verification.** Kaggle requires a verified phone number to use GPUs and internet access in notebooks. Verify under your profile → **Settings** → **Phone verification**.
- **About 2 hours of weekly Kaggle GPU quota** for full runs of both notebooks with all optional parts. Check your remaining quota in your Kaggle account settings or the notebook sidebar.
- **Nothing to install locally.** Everything runs in the browser. The notebooks install the one extra package they need (`nvidia-ml-py`) automatically.

Software versions from our runs (recorded automatically in `run_info.json` and `run_info_b.json`):

| Component | Version |
|---|---|
| Python | 3.13 (Kaggle image) |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| GPU | NVIDIA Tesla T4 (16 GB), one of two in Kaggle's "GPU T4 x2" |
| Models | `Qwen/Qwen2.5-0.5B-Instruct` (draft), `Qwen/Qwen2.5-3B-Instruct` (target); optional `EleutherAI/pythia-70m-deduped` and `EleutherAI/pythia-2.8b-deduped` |

---

## 3. Kaggle environment setup (both notebooks)

Do this for **each** notebook before running it.

1. Go to [kaggle.com](https://www.kaggle.com) → **Code** → **New Notebook**.
2. **File → Import Notebook**, and upload the notebook file from this repository.
3. In the notebook editor, open the **Settings** menu:
   - **Accelerator → GPU T4 x2**
   - **Internet → On** (needed to download models from Hugging Face)
4. If you changed the accelerator while a session was running, **stop the session** (power icon in the toolbar) and start it again. Kaggle only applies accelerator and internet changes to a new session.
5. Run the first cell, **"check the session has a GPU and internet."** You should see NVIDIA device files listed and `Internet (Hugging Face) status: 200`. If not, see [Troubleshooting](#9-troubleshooting).

> **Run cells top to bottom, in order.** The GPU-selection cell sets `CUDA_VISIBLE_DEVICES` and must run **before** PyTorch is imported. If you rerun cells out of order, restart the session and use **Run All**.

---

## 4. Step 1: Run Part A

Part A collects all raw measurements: correctness checks, per-step profiling of the draft and target models, and the tuning sweep (12 prompts × 7 draft lengths × 3 repeats = 252 runs, 128 tokens each).

### 4.1 Optional: quick test first (~10 min)

The **"settings for the experiments"** cell has a `QUICK_MODE` switch, which is `True` by default. Quick mode runs a tiny version of every experiment (4 prompts, 3 draft lengths, 1 repeat, 32 tokens) to confirm everything works before spending GPU time. Click **Run All** and check that every cell finishes without errors. Quick-mode results go to a separate `results/quick/` folder and are **not** used in the report.

### 4.2 Full run (~45 min)

1. In the settings cell, set:
   ```python
   QUICK_MODE = False
   ```
2. Click **Save Version** (top right) → choose **Save & Run All (Commit)** → **Save**.
   - This runs the whole notebook in the background on Kaggle's servers, so you can close the browser.
   - **Use Save & Run All, not Quick Save.** Only Save & Run All keeps the output files with the saved version. A Quick Save stores the code but not the results.
3. Track progress in the notebook's **version history** (it shows "Running") or the **Logs** tab. The sweep prints one line per run, for example `[ 12/252] code_tuning0 γ=2 ...`.
4. Before starting, **stop any interactive session** you have open in the editor. An open session holds a GPU and can leave your committed run stuck as "Queued."

### 4.3 What Part A produces

When the run finishes, the version's **Output** tab contains a `results/` folder and `part_a_results.zip` with:

| File | Contents |
|---|---|
| `sweep.csv` | One row per sweep run (252 rows): latency, total and above-idle energy, power, accepted/proposed/rollback counts, acceptance estimate, temperatures, generated token IDs |
| `profile.csv`, `profile_summary.csv`, `profile.json` | Per-step time, energy, and power for one draft step and for target passes over 1–9 tokens; the cost coefficient `c` |
| `idle.json` | Idle GPU power and performance state, plus the energy counter's update interval |
| `prompts.json` | All 24 prompts (12 tuning, 12 held-out) used by both parts |
| `correctness.csv` | Every sweep run compared token by token with target-only decoding, with FP16 near-tie diagnostics |
| `sweep_summary.csv` | Per-task averages by draft length |
| `run_info.json` | Settings, software versions, GPU, energy measurement mode |

**Check that it was a full run:** `sweep.csv` should have **252 rows**, and `run_info.json` should contain `"quick_mode": false`.

---

## 5. Step 2: Save Part A's results as a Kaggle dataset

Part B reads Part A's results from a Kaggle dataset. This is the method we used, and it pins the exact files regardless of later notebook versions.

1. Open your Part A notebook's **viewer page** (kaggle.com → **Code** → **Your Work** → your Part A notebook, not the editor).
2. Make sure you're looking at the version from your full run (use the **Version** selector at the top if you've saved more than one).
3. Open the **Output** tab and **download `part_a_results.zip`**.
4. Go to kaggle.com → **Datasets** → **New Dataset**.
5. Upload `part_a_results.zip`, give the dataset a name such as `part-a-results`, keep it **Private**, and click **Create**.
   - Kaggle may unzip the archive automatically. Either way works; Part B handles both.

> **Why not attach the Part A notebook directly?** Adding a notebook as an input attaches its **latest** version. If anyone saves a newer version without running it (for example, a Quick Save), that version has no output files and Part B will fail with "Could not find the Part A results." A dataset avoids this.

---

## 6. Step 3: Run Part B

### 6.1 Attach the Part A dataset

1. Open the Part B notebook in the editor and complete the [environment setup](#3-kaggle-environment-setup-both-notebooks) (GPU T4 x2, Internet on).
2. In the right sidebar, click **Add Input** → **Your Work** (or **Datasets**) → search for `part-a-results` → click **+**.
3. Part B searches `/kaggle/input` for `sweep.csv` automatically (skipping any `quick` folder) and unzips `part_a_results.zip` if needed. No paths need to be set.

### 6.2 Settings

In the **"settings for part b"** cell, use these values to reproduce everything in the report:

```python
QUICK_MODE = False

RUN_HF_BASELINE = True        # Hugging Face assisted generation baseline
RUN_B8_ALPHA_TEMP1 = True     # acceptance at temperature 1 (~4 min)
RUN_B8_FULL_SAMPLING = True   # full speculative sampling + distribution check (~10 min)
RUN_B9_SMALL_DRAFT = True     # Pythia-70M -> Pythia-2.8B experiment (~15 min, ~6 GB download)
```

The optional parts are wrapped so that if one fails, it prints a message and is skipped instead of stopping the run. The main results and all figures are still produced.

The Pythia experiment (`RUN_B9_SMALL_DRAFT`) unloads the Qwen models to free GPU memory, so it runs after everything else that needs them. If you rerun earlier GPU cells afterward, restart the session first.

### 6.3 Run it

1. **Optional quick test:** run with `QUICK_MODE = True` first (~15–20 min with all optional parts on, mostly the Pythia download). Results go to `results_b/quick/`.
2. **Full run:** set `QUICK_MODE = False`, then **Save Version → Save & Run All (Commit)**.
3. When it starts, confirm in the **Logs** tab that the **"load the part a results"** cell prints:
   ```
   252 sweep runs | 12 tuning prompts | 12 test prompts for evaluation
   ```
   with no quick-mode warning.

### 6.4 What Part B produces

Everything is saved to `/kaggle/working/results_b/` and zipped as `part_b_results.zip`, available in the version's **Output** tab.

| File | Contents |
|---|---|
| `consistency.csv` | Same-prompt reruns compared with Part A (token match, latency and energy differences) |
| `output_check_tuning.csv`, `output_check_test.csv` | Where the target would have stopped naturally (forced-continuation audit) |
| `b1_per_prompt.csv`, `b1_per_task.csv` | Summary statistics with 95% bootstrap intervals |
| `measurement_quality.json` | Energy counter interval, noise floor, idle power, temperature and run-order checks |
| `b2_theory.csv` | Measured speedup vs. the paper's formula and our extended model |
| `b3_energy_model.csv`, `b3_fit.json`, `b3_pass_counts.csv` | Bottom-up and fitted energy models, fitted per-step costs, break-even acceptance rates, passes per token |
| `b4_optima.csv`, `b4_per_prompt_optima.csv` | Energy-optimal vs. latency-optimal draft length, with bootstrap |
| `b5_policy_tables.json`, `b5_fixed_choices.json` | The policy's lookup tables and the fixed baselines chosen on tuning data |
| `policy_eval.csv`, `policy_traces.json` | Every held-out run, and the policy's per-round decisions |
| `eval_correctness.csv` | Held-out correctness for every method |
| `policy_summary.csv`, `policy_per_prompt.csv` | Policy results by budget and prompt, with the success criteria |
| `b8_alpha.csv`, `b8_distribution_check.csv`, `b8_sampling_runs.csv` | Temperature-1 acceptance, sampling distribution check, sampling speed and energy |
| `b9_profile.csv`, `b9_sweep.csv`, `b9_summary.csv` | Pythia per-step costs, runs, and summary |
| `figures/*.png` | All report figures (see below) |
| `run_info_b.json` | Settings, versions, GPU, and optional-part switches |

---

## 7. Where each report figure and table comes from

### Figures (all in `results_b/figures/`)

| Report figure | File |
|---|---|
| Fig. 1: Per-step costs on the T4 | `fig1_verification_cost.png` |
| Fig. 2: Theory vs. measured speedup | `fig2_speedup_theory.png` |
| Fig. 3: Power vs. draft length | `fig5_power_vs_gamma.png` |
| Fig. 4: Energy vs. latency per fixed draft length | `fig6_energy_vs_latency.png` |
| Fig. 5: Held-out policy evaluation | `fig7_policy_evaluation.png` |
| Fig. 6: Qwen vs. Pythia | `fig10b_small_draft_pair.png` |
| Appendix: Energy model | `fig3_energy_model.png` |
| Appendix: Latency and energy vs. draft length | `fig4_latency_energy_vs_gamma.png` |
| Appendix: Policy trace | `fig8_policy_trace.png` |
| Appendix: Acceptance by prompt | `fig9_alpha_by_prompt.png` |
| Appendix: Sampling distribution check | `fig10a_sampling_distribution.png` |

### Tables

| Report table | Source |
|---|---|
| Tokens per round, measured vs. predicted | Computed from Part A's `sweep.csv` (snippet below) |
| Adaptive policy on held-out prompts | `policy_summary.csv` and `policy_per_prompt.csv` (strict compliance = latency ratio ≤ budget) |
| Pythia results | `b9_summary.csv` |
| Appendix: per-prompt optima | `b4_per_prompt_optima.csv` |
| Appendix: greedy vs. temperature-1 acceptance | `b8_alpha.csv` |
| Appendix: measurement quality | `measurement_quality.json`, `idle_b.json` |

**Recomputing the tokens-per-round table.** Add this cell to Part B (after the Part A results load), or run it anywhere with `sweep.csv`:

```python
import pandas as pd

s = pd.read_csv(A_DIR / "sweep.csv")          # or the path to sweep.csv
s = s[s.gamma > 0].copy()
s["rounds"] = s.generated_tokens - s.accepted   # each round emits accepted tokens + 1
s["tokens_per_round"] = s.generated_tokens / s.rounds

alpha = s.groupby("task").alpha_hat.mean()
measured = s.groupby(["task", "gamma"]).tokens_per_round.mean().unstack()
predicted = pd.DataFrame({
    t: {g: (1 - alpha[t] ** (g + 1)) / (1 - alpha[t]) for g in measured.columns}
    for t in alpha.index
}).T

print("alpha by task:\n", alpha.round(3))
print("\nmeasured:\n", measured.round(2))
print("\npredicted:\n", predicted.round(2))
```

---

## 8. Expected results

Our reference values are below. Because Kaggle assigns a different physical T4 to each session, **absolute latency and energy can differ by up to ~10% between sessions** (we observed up to 7.7% in latency and 9.6% in energy). Within a session, repeated runs agreed within about 1–2%. The qualitative findings and ratios should reproduce closely.

| Result | Our value |
|---|---|
| Correctness (tuning sweep) | 237 / 252 runs exact; all mismatches are FP16 near-ties (top-two logit gap 1/64) |
| Correctness (held-out) | 248 / 264 runs exact; all mismatches are FP16 near-ties |
| Draft step / target pass time (`c`) | 0.64 (27.9 ms vs. 43.5 ms) |
| Target pass over 2–9 tokens | 40.1–41.6 ms (verification is nearly free) |
| Acceptance rate by task | code 0.87, chat 0.77, summarization 0.75, translation 0.73 |
| Speedup prediction error | paper's formula 0.102, extended model 0.020 |
| Fitted energy model | R² = 0.985; draft step 1.53 J, target pass 2.88 J |
| Break-even acceptance rates | energy 0.78, latency 0.90 |
| Code at γ = 4 | 8.1% less energy per token, 3.5% higher latency |
| Adaptive policy at 1.05× budget | 4.2% more energy than target-only; per-prompt oracle saves 0.6% |
| Hugging Face assisted generation | +22.8% energy, 1.36× latency |
| Pythia pair (γ = 6) | `c` = 0.115, 3.11× speedup, 68.6% less energy |
| Noise floor | 1.7% latency, 1.2% energy |
| Idle power | ~31 W in performance state P0 (models loaded) |

The fixed seed (`SEED = 0`) controls prompt order shuffling and sampling, so run order and token outputs are deterministic. Timing and energy still vary with the hardware assigned to the session.

---

## 9. Troubleshooting

**The Accelerator menu is greyed out.**
- Verify your phone number (profile → **Settings**). Both GPU and internet access require it.
- Check your weekly GPU quota.
- If it works in a brand-new notebook but not an imported one, make your own copy with **File → Import Notebook** into a new notebook.

**`FileNotFoundError: 'nvidia-smi'`, or `torch sees CUDA: False`.**
The session has no GPU attached. Set **Accelerator → GPU T4 x2**, then **stop the session completely** (power icon) and start it again. Restarting the kernel is not enough.

**`Internet (Hugging Face) status: 000`.**
Internet is off. Turn it on in **Settings** (requires phone verification) and restart the session.

**Part B: "Could not find the Part A results."**
Run `!find /kaggle/input -name sweep.csv` in a new cell.
- **No result:** the input you attached has no output files (often a notebook version saved without running). Attach the `part-a-results` dataset instead (Step 2).
- **A path is printed but Part B still fails:** set `PART_A_DIR` in Part B's settings cell to that folder, for example `PART_A_DIR = "/kaggle/input/part-a-results"`.

**Part B warns that Part A came from quick mode.**
Rerun Part A with `QUICK_MODE = False` and re-upload its results.

**The committed run stays "Queued."**
Stop any open interactive editor session, which holds a GPU. If nothing else is running, it's waiting for a free GPU on Kaggle and will start on its own.

**Rerunning a cell skips work or shows old numbers.**
Both notebooks save rows as they finish and skip completed work when rerun in the same session. For a completely fresh run, start a new session or delete `/kaggle/working/results` (Part A) or `/kaggle/working/results_b` (Part B).

**A warning about unauthenticated Hugging Face requests.**
Harmless. To avoid rate limits, add a Hugging Face token as a Kaggle secret (**Add-ons → Secrets**, name `HF_TOKEN`).

**A pandas `FutureWarning` about concatenating empty entries.**
Harmless; it doesn't affect results.

---

## 10. Notes on the setup

- **One GPU is used.** Kaggle's "GPU T4 x2" provides two T4s; the notebooks select one by UUID (via `CUDA_VISIBLE_DEVICES`) and match the same physical GPU in NVML, so the second GPU stays idle and doesn't affect measurements.
- **Energy is GPU-only.** NVML measures GPU energy, not host CPU energy. Every run reads the cumulative energy counter before and after the request, with CUDA synchronization, and divides by output tokens. The counter updates about every 100 ms; each run lasts about 7 seconds.
- **Fixed-length outputs.** Generation suppresses the end-of-sequence token and produces exactly 128 tokens per run, so every method does the same work. The forced-continuation audit shows this affected 2 of 1,536 tuning tokens and none of the held-out tokens.
- **Greedy decoding** is used for the main experiments so outputs can be verified token for token. Speculative sampling at temperature 1 is an optional Part B experiment.
- **Held-out evaluation.** The adaptive policy's lookup table is built only from the 12 tuning prompts (Part A). It is evaluated on 12 separate held-out prompts in Part B.
- **Session-to-session variation.** Part B reruns a few Part A configurations at the start ("check this session matches part a") and reports any difference. All policy comparisons use baselines measured in the same Part B session.

---

## Reference

Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In *Proceedings of the 40th International Conference on Machine Learning (ICML)*.
