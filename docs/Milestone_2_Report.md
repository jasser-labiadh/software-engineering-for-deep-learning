# Fine-Tuning a Container-Syscall Autoencoder with Design of Experiments

Deep Learning and Software Engineering — Milestone 2

Group 1 — **Jasser Labiadh** (sole member) — Master in Software Engineering (EMSE), Universidad Politécnica de Madrid — jasser.labiadh@alumnos.upm.es — December 2026

*Project:* eBPF-Based Runtime Security Anomaly Detector for Linux Containers. *Base model (Milestone 1):* Container Syscall Autoencoder v1.0 — a PyTorch MLP autoencoder (32→32→16→8→16→32→32, ReLU hidden / Sigmoid output, ≈3,500 parameters) trained on normal syscall-count windows only, with the per-window reconstruction MSE as the anomaly score. *Tuning dataset:* LID-DS 2021, scenario PHP_CWE-434 (unrestricted file upload leading to a webshell inside a containerized PHP web server).

**Abstract.** The Milestone 1 syscall autoencoder is fine-tuned with a 2³ full-factorial Design of Experiments on the primary dataset: three factors — learning rate (1e-4 vs 1e-3), bottleneck size (8 vs 16) and batch size (64 vs 256) — with five seeds per combination, giving 40 randomized training runs on 47,300 real one-second syscall-count windows. The ANOVA assumptions are validated (Levene F(7, 32) = 0.755, p = 0.628; residual normality W = 0.978, p = 0.607). Type-II ANOVA identifies **two large effects of comparable magnitude**: the learning rate (F = 29.7, p ≈ 1e-5, partial η² ≈ 0.48) and the learning-rate × batch interaction (F = 31.3, p < 0.0001, partial η² ≈ 0.49) — the learning rate helps only in combination with the small batch (+0.074 pooled AUC at batch 64; at batch 256 the two learning rates are indistinguishable), a subtlety one-factor-at-a-time tuning would not detect. The bottleneck is statistically irrelevant in the tested range (p = 0.816). The recommended configuration — lr = 1e-3, bottleneck = 8, batch = 64 — reaches a mean test AUC-ROC of 0.5946 (std 0.0198, 95% CI [0.575, 0.614]) and is adopted as the fine-tuned model (final test AUC-ROC 0.6027, FPR 1.1% at the designed 99th-percentile threshold).

---

## 1. Experiment Planning and Definition

### 1.1 What "fine-tuning with DoE" means here

In Milestone 1 the hyperparameters (learning rate, batch size, bottleneck size, …) were chosen heuristically. Milestone 2 replaces this with a **controlled experiment**: the model is retrained under every combination of a small set of hyperparameter values, several times each, and statistical tests decide which combination is truly best — rather than which single training run happened to succeed by chance.

| DoE term | Meaning in this project |
|---|---|
| Response variable | Model detection quality measured per run (AUC-ROC) |
| Factor | A hyperparameter we deliberately vary (learning rate, bottleneck size, batch size) |
| Level | A concrete value of a factor (e.g. learning rate = 1e-4 or 1e-3) |
| Treatment | One combination of levels of all factors (e.g. lr=1e-3 + bn=8 + batch=64) |
| Repetition | The same treatment retrained with a different random seed |
| Block | A nuisance condition we could not fully remove (not needed here — justified below) |

### 1.2 Response variables

**Primary response (used for all statistics):**

- **AUC-ROC** of the per-window reconstruction MSE on the test split (36,051 windows: 34,760 normal + 1,291 attack). AUC is chosen because it is threshold-free, insensitive to the normal/attack imbalance (3.6% attacks), and summarizes ranking quality in one number.
- **Why not FPR as the response?** Milestone 1 named FPR the headline metric, but here the alert threshold is re-derived for *every* run as the 99th percentile of that run's validation errors — which pins FPR near 1% **by construction** (observed 0.7–1.1% across all eight treatments). A measure that is nearly constant across treatments cannot rank them; AUC, being threshold-free, can.

**Secondary responses (reported per treatment, not part of the ANOVA):**

- **FPR** — fraction of *normal* test windows whose reconstruction error exceeds the alert threshold. The threshold is the **99th percentile of validation errors** (Milestone 1 rule), so an FPR near 1% confirms the threshold calibration works.
- **FNR** — fraction of *attack* windows not exceeding that threshold.

### 1.3 Factors and levels (treatments)

Three factors, two levels each. Milestone 1, Section 2 (*Why this model*), named three tunable aspects of the model: **layer sizes, learning rate and activations**. The learning rate becomes factor A and the bottleneck size (a layer size) becomes factor B, while the batch size — fixed at 256 in Milestone 1 without testing — completes the trio as the remaining free optimization parameter. The activations, though named tunable in Milestone 1, are **held constant** (ReLU / Sigmoid) so that the experiment stays within the assignment's three-factor limit:

| Factor | Symbol | Level − | Level + | Why these levels |
|---|---|---|---|---|
| Learning rate | A (`lr`) | 1e-4 | 1e-3 | 1e-3 was the Milestone 1 default; 1e-4 tests "10× smaller step" |
| Bottleneck size | B (`bottleneck`) | 8 | 16 | Controls the autoencoder's compression (32→8 vs 32→16): information bottleneck vs reconstruction fidelity |
| Batch size | C (`batch`) | 64 | 256 | 256 was the Milestone 1 default; 64 gives 4× noisier gradient estimates |

Full factorial: **2³ = 8 treatments.**

### 1.4 Blocking variables

**None — by design.** The whole experiment runs on **one dataset (the primary source, LID-DS), one machine (Apple Silicon, CPU only), one software environment, in a single session**, so the classic block-worthy nuisance sources (different datasets, different hardware, different days) do not exist. Every remaining run-to-run variation is pure stochasticity (weight initialization + batch shuffling), and it is handled by **repetitions with 5 different seeds**, not by blocking.

### 1.5 Contextual / held-constant variables (statistical control)

Everything that could influence the response but is *not* a factor is frozen for all 40 runs:

| Held constant | Value |
|---|---|
| Optimizer | Adam |
| Max epochs | 50 (early stopping, patience 5, on validation RMSE) |
| Hidden widths | 32 and 16 (Model Card architecture) |
| Activations | ReLU hidden, Sigmoid output |
| Loss | MSE |
| Threshold rule | 99th percentile of validation reconstruction error |
| Data splits / scaling | Same fixed splits; Min-Max scaling fitted **on training windows only** |
| Hardware / runtime | Same machine, CPU-only, sequential single process, randomized run order |

Random seeds are the repetition mechanism (5 per treatment), *not* a factor: they are not compared against each other, they replicate.

### 1.6 Data actually used (updated from Milestone 1 planned targets)

Milestone 1's Data Card stated: *"Sizes are planned targets in windows, to be updated after preprocessing."* The actual figures for the scenario used:

| Split | Recordings | Windows | Attack windows |
|---|---|---|---|
| Training | 200 | 8,999 | 0 (normal only, by design) |
| Validation | 50 | 2,250 | 0 (used for the threshold) |
| Test | 868 (750 normal + 118 attack) | 36,051 | 1,291 |
| *Skipped* | *29 idle recordings (no usable normal activity)* | — | — |

Each LID-DS recording = one container (Milestone 1 Data Card assumption), recordings are 10–45 s long, and windows are **1-second syscall-count vectors of dimension d = 32** (top-31 most frequent training syscalls + one "other" bucket), exactly as the Model Card requires. Attack labels come from the recording metadata (exploit start time); windows from the exploit start to the end of an attack recording are labeled attack. Splits are per recording, so **no recording appears in two splits**, and attacks exist only in the test split — both Milestone 1 Data Card rules.

Two planned details changed relative to Milestone 1, stated openly. First, the **syscall vocabulary**: the Data Card's rule of using "only those present in all of them" targets multi-source training; since this experiment is confined to the primary source, the vocabulary is derived from that source alone. Second, the **split ratio**: instead of the planned 85/5/10% window split, Milestone 2 keeps the official LID-DS 2021 recording-level split (≈19/5/76%). This preserves the two higher-priority Data Card rules exactly — splits per recording, attacks only in test — and Milestone 1 itself declared window sizes "planned targets, to be updated after preprocessing." The 8,999 normal training windows are ample for a ≈3.5k-parameter model; all but one run trained to the full epoch budget (run 16 stopped at 49 epochs by early stopping, Section 2.3).

---

## 2. Experimental Design

### 2.1 Type of design

**Type of design: full factorial 2³, without blocks.** All eight level combinations are run with five replications each, so **main effects and all interactions (A×B, A×C, B×C, A×B×C) can be estimated** — something a one-factor-at-a-time (OFAT) approach cannot do. Because the 40 runs are fully randomized over a single dataset, machine and session, the randomization scheme has no block structure: the design is *completely randomized* (CRD). This mattered: the most important finding of this experiment *is* an interaction (see Section 3.3).

### 2.2 Number of runs

8 treatments × **5 repetitions** (seeds 1–5) = **40 training runs.**

- A minimum of **5 repetitions per combination of levels** is required; the design uses exactly five (seeds 1–5).
- Randomization: the 40 runs are executed in a **randomly shuffled order** (fixed meta-seed 2026), so any time-varying drift (thermal throttling, background load, memory fragmentation) is spread evenly over treatments instead of confounding one of them.

### 2.3 Experimental operation (what one run consists of)

One run = one full training + evaluation cycle on the preprocessed data:

1. Load the fixed count matrices; apply Min-Max scaling (parameters fitted on training windows only).
2. Build the autoencoder `d→32→16→bottleneck→16→32→d` (ReLU hidden, Sigmoid output; 3,464 parameters at bottleneck 8, 3,728 at bottleneck 16).
3. Train on the 8,999 training windows (normal only), Adam, given (lr, batch), max 50 epochs, early stopping on validation RMSE (patience 5).
4. Compute per-window reconstruction MSE on validation; set the alert threshold at the 99th percentile.
5. Compute the response on the test split: **AUC-ROC** of reconstruction MSE (attack vs normal), plus secondary FPR/FNR against the threshold.
6. Append one row (factors, seed, AUC, FPR, FNR, val RMSE, epochs, time) to `results/raw_runs.csv`.

All 40 runs finished; every run trained the full 50-epoch budget except one (run 16 stopped at 49 by early stopping — validation RMSE had stalled), so the epoch cap was effectively a held-constant variable in practice. One run took 11–37 s on CPU; total training compute ≈ 16 minutes.

### 2.4 Internal validity threats and how the design avoids them

| Threat | Mitigation in this design |
|---|---|
| **Stochasticity** (weight init, batch shuffling) — one lucky/unlucky run misleads | 5 repetitions per treatment with different seeds; decisions use means ± std and ANOVA over all 40 runs, never a single run |
| **Time/session drift** (machine load, thermal state) | Randomized run order — drift becomes noise shared by all treatments, not a confound |
| **Data leakage** (test information reaching the model) | Scaling fitted on training windows only; threshold derived from validation only; attacks only in test; splits per recording so a recording never crosses splits |
| **Selection/history threats** (data differences between runs) | All runs use byte-identical preprocessed matrices (one cached `.npz`) |
| **Instrumentation threats** (different code/hardware between runs) | Single script, single environment, single machine, sequential execution in one session |
| **Experimenter bias** (peeking, stopping when convenient) | Full factorial grid declared upfront; all 40 results reported, including the weakest treatments |
| **Idle/broken recordings** corrupting training data | 29 recordings with no usable normal activity detected and excluded by a pre-declared rule |

Threats *not* fully controllable: absolute AUC level depends on the scenario's attack visibility (external validity — see Section 3.4), and CPU timing noise exists but does not affect the AUC response.

---

## 3. Analysis and Interpretation of Results

All statistics were computed in Python: `statsmodels` (type-II ANOVA via OLS), `scipy.stats` (Levene, Shapiro–Wilk) and `matplotlib` (all figures). The exact analysis options used — the specification of the fitted model, the test variants and their parameters — are the following calls, executed by the analysis script (`src/analyze.py`):

```python
fit = smf.ols("auc ~ C(lr)*C(bottleneck)*C(batch)", data=df).fit()
aov = anova_lm(fit, typ=2)               # type-II ANOVA, all interactions
lev = scipy.stats.levene(*groups, center="median")  # equal variance, F(7,32)
osm, osr = scipy.stats.probplot(fit.resid, dist="norm", fit=False)
sd = numpy.sqrt(residual_sum_sq / residual_df)  # Fig. 3 line: y = mean + sd*q
sw = scipy.stats.shapiro(fit.resid)      # normality check
```

![Analysis options used — capture of src/analyze.py](results/figures/fig6_analysis_options.png)

*Figure 6 — Analysis options used (capture of `src/analyze.py`; folded ranges are figure-construction code): the fitted model (`smf.ols` with the full interaction formula), the type-II ANOVA (`anova_lm`), the median-centered Levene test, the Shapiro–Wilk test, the externally studentized residuals, and the normal-probability-plot construction with its reference line.*

![Analysis console output](results/figures/fig7_console_output.png)

*Figure 7 — Analysis console output (the actual run of `src/analyze.py`): Shapiro–Wilk and Levene results, the type-II ANOVA table with partial η², and the selected best treatment.*

### 3.1 Raw data — response (AUC-ROC) per run

Repetitions (seeds 1–5) per treatment (the full 40-row CSV with FPR/FNR/time is in the Appendix):

| lr | bottleneck | batch | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---|---|---|---|---|---|---|
| 1e-4 | 8 | 64 | 0.5129 | 0.4870 | 0.4748 | 0.5205 | 0.5263 |
| 1e-4 | 8 | 256 | 0.5514 | 0.5598 | 0.5574 | 0.5707 | 0.5627 |
| 1e-4 | 16 | 64 | 0.5599 | 0.5414 | 0.4708 | 0.5375 | 0.5052 |
| 1e-4 | 16 | 256 | 0.5677 | 0.5626 | 0.5737 | 0.5710 | 0.5387 |
| 1e-3 | 8 | 64 | **0.5760** | **0.5878** | **0.5960** | **0.5856** | **0.6276** |
| 1e-3 | 8 | 256 | 0.5445 | 0.5746 | 0.5853 | 0.5450 | 0.5557 |
| 1e-3 | 16 | 64 | 0.5969 | 0.5935 | 0.5567 | 0.5915 | 0.5648 |
| 1e-3 | 16 | 256 | 0.5746 | 0.5536 | 0.5363 | 0.5930 | 0.5435 |

### 3.2 Descriptive statistics

**Per treatment (mean ± std of AUC over 5 seeds):**

| Treatment (lr, bn, batch) | Mean AUC | Std | n |
|---|---|---|---|
| **1e-3, 8, 64** | **0.5946** | 0.0198 | 5 |
| 1e-3, 16, 64 | 0.5807 | 0.0185 | 5 |
| 1e-4, 16, 256 | 0.5628 | 0.0141 | 5 |
| 1e-3, 8, 256 | 0.5610 | 0.0182 | 5 |
| 1e-4, 8, 256 | 0.5604 | 0.0071 | 5 |
| 1e-3, 16, 256 | 0.5602 | 0.0233 | 5 |
| 1e-4, 16, 64 | 0.5230 | 0.0352 | 5 |
| 1e-4, 8, 64 | 0.5043 | 0.0223 | 5 |

Across the eight treatments, standard deviations range from **0.0071** (lr=1e-4, bn=8, bs=256) to **0.0352** (lr=1e-4, bn=16, bs=64) — the seed-to-seed spread stays small relative to the differences the ANOVA later certifies as significant.

**Per factor level (pooled over the other factors):**

| Factor | Level − | Level + | Comment |
|---|---|---|---|
| Learning rate | 1e-4 → 0.5376 | 1e-3 → **0.5741** | clear gap in the direction of the larger rate |
| Bottleneck | 8 → 0.5551 | 16 → 0.5566 | essentially identical |
| Batch size | 64 → 0.5506 | 256 → 0.5611 | small gap that the ANOVA will show is misleading (it hides an interaction) |

**Boxplots** — one per factor, plus one per treatment (Figures 1 and 2). In each box, the line is the median of the five seed results, the box spans the middle 50%, the whiskers extend to the most extreme point within 1.5×IQR of the box, and circles mark points beyond that. The learning-rate plot shows visibly higher boxes at 1e-3; the bottleneck plot shows two boxes at the same height; the batch plot alone would suggest "256 slightly better" — which the ANOVA below shows to be misleading once the interaction is accounted for.

![Boxplot of AUC-ROC by factor level](results/figures/boxplots_per_factor.png)

*Figure 1 — Separate boxplots per factor: AUC-ROC distribution at each level, n = 20 runs per level.*

![Boxplot of AUC-ROC by treatment](results/figures/boxplot_treatments.png)

*Figure 2 — All 8 treatments side by side; the winning combination (lr=1e-3, bn=8, bs=64) shows the highest lower whisker of all eight — every one of its five seed results is at least 0.5760 (minimum seed AUC 0.575998).*

### 3.3 Inferential statistics

#### 3.3.1 Model validation (before trusting any ANOVA)

ANOVA is only meaningful if its two core assumptions hold for this data:

1. **Normality of residuals** — the normal probability plot (Figure 3) plots the 40 **ordered residuals** against the **theoretical normal quantiles**, with the line expected under exact normality as the reference (not a line fitted to the points). The residuals track that line; Shapiro–Wilk gives **W = 0.978, p = 0.607** (nowhere near the 0.05 rejection threshold), and the largest externally studentized residual is **−3.10**, below the Bonferroni outlier limit of **3.55** for n = 40 (t quantile at α/2n = 0.05/80 with df = n − p − 1 = 31) — so there is **no formal outlier**. Per-treatment Shapiro–Wilk: all 8 treatments p ≥ 0.095. → *residuals are compatible with normal.*
2. **Homogeneity of variance (equal spread across treatments)** — Levene test (median-centered, robust for small groups): **F(7, 32) = 0.755, p = 0.628**. → *no evidence that any treatment is more variable than the others; ANOVA may be applied.*

Both checks pass, so the ANOVA results below are trustworthy.

![Normal probability plot of ANOVA residuals](results/figures/qq_plot_residuals.png)

*Figure 3 — Normal probability plot: the 40 ordered residuals against theoretical normal quantiles, with the line expected under exact normality as reference. Shapiro–Wilk W = 0.978, p = 0.607; Levene F(7, 32) = 0.755, p = 0.628; largest studentized residual −3.10, no formal outlier.*

#### 3.3.2 ANOVA table (type-II, full factorial with interactions)

| Effect | Sum sq | df | F | p-value | partial η² |
|---|---|---|---|---|---|
| **C(lr)** | 0.01333 | 1 | **29.656** | **0.00001** | **0.481** |
| C(bottleneck) | 0.00002 | 1 | 0.055 | 0.816 | 0.002 |
| C(batch) | 0.00109 | 1 | 2.432 | 0.129 | 0.071 |
| lr × bottleneck | 0.00080 | 1 | 1.779 | 0.192 | 0.053 |
| **lr × batch** | 0.01406 | 1 | **31.287** | **< 0.0001** | **0.494** |
| bottleneck × batch | 0.00001 | 1 | 0.014 | 0.907 | 0.000 |
| lr × bottleneck × batch | 0.00054 | 1 | 1.209 | 0.280 | 0.036 |
| Residual | 0.01438 | 32 | — | — | — |

**Interpretation (plain language):**

- **Learning rate is a real, large effect** (F = 29.7, p ≈ 1e-5; partial η² = 0.48: the learning rate accounts for ~48% of the variance that remains once the other modeled effects are set aside — the effect's sum of squares relative to effect-plus-residual). 1e-3 reconstructs normal traffic better than 1e-4 in every cell (mean validation RMSE **0.015–0.024** across the lr-1e-3 cells vs **0.035–0.051** across the lr-1e-4 cells) and is better *on average* for detection (pooled 0.5741 vs 0.5376). But its detection benefit is **concentrated entirely at batch 64** (+0.074 pooled: 0.5136 → 0.5876); at batch 256 the two learning rates are practically indistinguishable (0.5616 vs 0.5606) — the average gap is one more face of the interaction below.
- **The lr × batch interaction is just as important** (F = 31.3, p < 0.0001). Batch size has *no trustworthy main effect* (p = 0.129) because its effect flips direction depending on the learning rate:

    - At **lr = 1e-3**: batch **64** wins (0.5946 / 0.5807 vs 0.5610 / 0.5602).
    - At **lr = 1e-4**: batch **256** wins (0.5604 / 0.5628 vs 0.5043 / 0.5230).
    - With 95% confidence intervals on the pooled means (Figure 4; pooled over bottleneck, n = 10 per point, ANOVA residual variance, t₍₃₂₎ = 2.037): at lr 1e-4, batch 256 = **0.5616 [0.5479, 0.5752]** lies clearly above batch 64 = **0.5136 [0.5000, 0.5273]**; at lr 1e-3 the order flips, batch 64 = **0.5876 [0.5740, 0.6013]** vs batch 256 = **0.5606 [0.5469, 0.5742]**. The intervals separate cleanly at 1e-4 and just touch at 1e-3 — the formal confirmation of the crossing is the ANOVA interaction term itself (p < 0.0001).
    - One heuristic explanation: a smaller batch makes noisier gradient estimates, which behaves like an effectively larger step — a combination commonly expected to pair well with a larger learning rate. The data add an honest nuance: at lr 1e-4 the batch-64 runs actually reconstruct normal traffic *better* than batch-256 (validation RMSE 0.035–0.038 vs 0.050–0.051) yet still rank attacks *worse* — lower reconstruction error on normal data does not by itself mean better attack separation. A one-factor-at-a-time tuning that "optimized" batch size alone would have averaged the two cases, concluded "batch = 256 is (slightly) better", and missed the real optimum — precisely the situation factorial designs exist to prevent.
- **Bottleneck size (8 vs 16) is irrelevant in this range** (p = 0.816): with 32 inputs either bottleneck retains enough capacity to reconstruct normal traffic equally well, and neither compresses enough to change attack visibility.
- No other interaction reaches significance (all p > 0.19).

![Interaction lr × batch: means with 95% confidence intervals](results/figures/interaction_lr_batch_ci.png)

*Figure 4 — Interaction lr × batch with 95% CI (pooled over bottleneck, n = 10 per point, t₍₃₂₎ × ANOVA residual variance): the lines cross. At lr 1e-4 the batch-256 interval sits entirely above batch-64's; at lr 1e-3 the order flips and the interaction term (p < 0.0001) confirms the crossing formally.*

![Interaction across all three factors](results/figures/interaction_plot.png)

*Figure 5 — Supporting view: mean AUC by bottleneck for each lr × batch combination. The batch-256 lines are flat across the bottleneck (0.5604 → 0.5628 and 0.5610 → 0.5602) — the clearest visual evidence that the bottleneck factor does not matter; the batch-64 lines are far apart while the batch-256 lines coincide — the lr × batch interaction seen from another angle.*

#### 3.3.3 Recommendation of the best alternative

**Best treatment: lr = 1e-3, bottleneck = 8, batch = 64** — mean AUC **0.5946**, std 0.0198, 95% CI **[0.575, 0.614]** (t₍₃₂₎ × pooled ANOVA residual variance — the same method used for the interaction-plot intervals).

- It has the highest mean AUC of all 8 treatments and the **highest minimum seed result** (its worst seed, 0.5760, is well above the next-best minimum of 0.5567), and that **worst** seed already exceeds the **best** seed of 4 of the 7 other treatments — so the recommendation does not hinge on one lucky run.
- Runner-up (lr=1e-3, bn=16, batch=64, mean 0.5807) is statistically close; choosing bn=8 keeps the model **smaller (3,464 vs 3,728 parameters)**, which also serves the Milestone 1 NFRs (CPU < 1%, memory < 30 MB, latency < 10 ms).
- Consistency check with the pooled factor means: the winner uses the better learning rate and the better *conditional* batch size — the two effects the ANOVA certified.
- Deployment recommendation: keep lr = 1e-3 and batch = 64; if the input dimension ever grows, revisit the bottleneck (its irrelevance here is only established for 8 vs 16 at d = 32).

**Fine-tuned configuration for Milestone 1's model:**

| Hyperparameter | Milestone 1 (heuristic) | Milestone 2 (DoE-validated) |
|---|---|---|
| Learning rate | 1e-3 | **1e-3 — confirmed, statistically** |
| Bottleneck | 8 | **8 — kept (irrelevant between 8/16; smaller wins on size)** |
| Batch size | 256 | **64 — changed, driven by the lr×batch interaction** |

The fine-tuned DNN itself was retrained once with the winning configuration and **seed 42**, and saved as the milestone artifact (`results/final_model.pt`, 3,464 parameters, PyTorch state_dict): validation RMSE 0.0145, alert threshold 0.0018 (99th percentile of validation error), test AUC-ROC **0.6027** — within the winner's five-seed AUC range of 0.576–0.628 — FPR **0.0110**, FNR **0.9024**.

**Final model against the Milestone 1 non-functional requirements — model-level measurements** (PyTorch, CPU, on the authoring machine; the full-agent budgets with ONNX export on the target Linux host are pending):

| Milestone 1 NFR | Requirement | Fine-tuned model (model-level, measured) |
|---|---|---|
| NFR2 inference latency | < 10 ms per window | **25 µs per single window**; 0.25 µs/window amortized in batches of 256 — ~400× margin |
| NFR3 agent memory | < 30 MB (model exported to ONNX) | model weights = **13.5 KB** (3,464 fp32 parameters); ONNX export and full-agent measurement pending |
| NFR1 CPU overhead | < 1% | one forward pass of ≈**25 µs per container per second** ≈ 0.0025% of the window budget — negligible at model level; host-agent measurement pending |

### 3.4 Honest caveats (carried over from Milestone 1's Caveats section)

- The **absolute AUC (~0.59) is modest**: a webshell executed on an already busy PHP/MySQL container changes syscall *frequencies* only subtly, and count vectors deliberately discard syscall order and arguments. Milestone 1 anticipated exactly this: *"Attacks that look like normal syscall counts can be missed."* The goal of Milestone 2 is the **relative comparison of hyperparameter combinations**, which the design delivers cleanly; the absolute detection level is a property of the feature type, not of the tuning.
- FPR ≈ 0.7–1.1% per treatment, matching the 99th-percentile threshold design — false-alarm behavior is as calibrated as intended. FNR is high for *single-window* detection; the Milestone 1 alerting rule (an alert requires **3 consecutive anomalous windows**) is the deployed mitigation and is outside this experiment's response by design.
- Results are established **for this dataset/feature type** (LID-DS 2021 PHP_CWE-434, 1-second count vectors, d = 32). Transferring them to other scenarios or to real eBPF telemetry remains future work, consistent with Milestone 1's external-validity caveat.
- **A Milestone 1 promise is only partly kept.** The Model Card scheduled quantitative results for this milestone "per data source and attack type." This report delivers the primary source with a single attack type (unrestricted upload → webshell). ADFA-LD, the local eBPF captures and multi-scenario attack-type breakdowns remain future work.

---

## 4. Consistency with Milestone 1

| Milestone 1 commitment | Milestone 2 execution | Status |
|---|---|---|
| Architecture: d→32→16→8→16→32→d, ReLU hidden / Sigmoid output, ≈3,500 parameters, MSE loss | Identical (3,464 parameters at bottleneck 8; 3,728 at 16) | Kept |
| Training protocol: Adam, lr 1e-3, batch 256, ≤50 epochs, early stopping | Same protocol; **batch size changed 256 → 64 — the outcome of the DoE, the purpose of this milestone** | Kept (protocol), tuned (batch) |
| Section 2 named layer sizes, learning rate and activations "easy to tune" | Learning rate → factor A; bottleneck (a layer size) → factor B; batch size (fixed at 256 in M1, untested) → factor C; activations held constant to respect the three-factor limit | Partial |
| Alerting: threshold = 99th percentile of validation error; alert after 3 consecutive anomalous windows | Threshold used unchanged for FPR/FNR; the 3-window rule remains the deployment aggregation, outside the DoE response | Kept |
| Metrics: RMSE, FPR, FNR, AUC-ROC; "FPR matters most" | AUC-ROC is the DoE response (FPR is pinned ≈1% by the threshold design, Section 1.2); FPR/FNR reported per treatment | Kept |
| Variability: mean and standard deviation over 5 training runs with different seeds | Exactly 5 seeds per treatment; mean ± std and 95% CI reported | Kept |
| Data: LID-DS primary (2019 and 2021 versions, container-based, real CVE exploits); recording = one container; Min-Max fitted on training split; GPL v3+ license | LID-DS **2021**, PHP_CWE-434; identical representation (d = 32, scaling on training windows only) | Kept |
| Attacks only in the test split; splits per recording | Inherited directly from the official LID-DS recording-level split | Kept |
| Planned window split 85/5/10% | Official LID-DS split kept: ≈19/5/76% (8,999 / 2,250 / 36,051) — per-recording isolation outranks the planned ratio; sizes were declared "planned targets" (Section 1.6) | Changed |
| Syscall list "only those present in all of them" | Single-source experiment → vocabulary = the source's 31 most frequent syscalls + "other" bucket (Section 1.6) | N/A (single source) |
| Model Card: quantitative results due in Milestone 2 "per data source and attack type" | Primary source and one attack type delivered; ADFA-LD and local eBPF captures remain future work (Section 3.4) | Partial |
| NFR1–NFR3: CPU < 1%, latency < 10 ms, memory < 30 MB with ONNX export | Model-level measurements only (25 µs, 13.5 KB); full-agent and ONNX validation pending (Section 3.3.3) | Partial |

Milestone 1 named no specific CVE for LID-DS, so selecting PHP_CWE-434 creates no inconsistency; the scenario is stated here for transparency.

---

## 5. Reproduction appendix

**Environment:** Python 3.14.6, PyTorch 2.15.0 (CPU), NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2; macOS on Apple Silicon. Full pipeline runtime ≈ 20 minutes (preprocessing under 3 min with 8 workers; 40 training runs ≈ 16 min; the final-model retrain and the statistical analysis take seconds).

**Data source:** LID-DS 2021 (GPL v3+), downloaded from the official Proton Drive link in the LID-DS GitHub README; scenario PHP_CWE-434 (4.0 GB zip, 1,147 recordings; 29 idle recordings excluded by pre-declared rule).

**Commands** (from the project root, with the venv active):

```bash
# 1. Preprocess: traces -> 1-second count windows, d=32, cached splits
python src/preprocess.py data/PHP_CWE-434 processed/php_cwe434.npz --name PHP_CWE-434

# 2. Run the 2^3 x 5 factorial experiment (randomized order, seeds 1-5)
python src/run_experiments.py --npz processed/php_cwe434.npz --out results/raw_runs.csv

# 3. Descriptive + inferential statistics and figures
python src/analyze.py --runs results/raw_runs.csv --outdir results
```

**Artifacts referenced by this report:**

| File | Content |
|---|---|
| `results/raw_runs.csv` | Raw data: 40 rows (run order, factors, seed, AUC, FPR, FNR, val RMSE, epochs, time, parameter count) |
| `results/analysis.json` | All descriptive/inferential statistics in machine-readable form |
| `results/final_model.pt` + `results/final_model.json` | The fine-tuned DNN (winning configuration) and its metrics |
| `results/figures/boxplots_per_factor.png` | Three boxplots, one per factor (AUC by level) |
| `results/figures/boxplot_treatments.png` | Boxplot of all 8 treatments |
| `results/figures/interaction_plot.png` | Mean-AUC interaction plot (lr × batch × bottleneck) |
| `results/figures/interaction_lr_batch_ci.png` | lr × batch interaction with 95% confidence intervals |
| `results/figures/qq_plot_residuals.png` | Normal probability plot of ANOVA residuals (ordered residuals vs theoretical quantiles) |
| `results/figures/fig6_analysis_options.png` | Capture of the analysis code (`src/analyze.py`) — the options used |
| `results/figures/fig7_console_output.png` | Capture of the console output of the actual analysis run |
| `src/preprocess.py`, `src/model.py`, `src/run_experiments.py`, `src/analyze.py` | Full implementation of the experimental pipeline |

**Full 40-run raw table** (as executed, in randomized order — this is the literal raw data):

| run | lr | bn | batch | seed | AUC | FPR | FNR | val RMSE | ep | s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.001 | 8 | 256 | 1 | 0.544499 | 0.0091 | 0.9249 | 0.0243 | 50 | 16 |
| 2 | 0.0001 | 8 | 256 | 5 | 0.562684 | 0.0144 | 0.8435 | 0.0537 | 50 | 15 |
| 3 | 0.001 | 8 | 64 | 2 | 0.587809 | 0.0114 | 0.9070 | 0.0164 | 50 | 37 |
| 4 | 0.001 | 16 | 256 | 4 | 0.593012 | 0.0125 | 0.9140 | 0.0198 | 50 | 15 |
| 5 | 0.001 | 16 | 64 | 1 | 0.596861 | 0.0087 | 0.9040 | 0.0138 | 50 | 34 |
| 6 | 0.0001 | 16 | 64 | 2 | 0.541400 | 0.0082 | 0.9380 | 0.0297 | 50 | 36 |
| 7 | 0.0001 | 16 | 64 | 3 | 0.470802 | 0.0079 | 0.9404 | 0.0421 | 50 | 36 |
| 8 | 0.001 | 8 | 64 | 5 | 0.627648 | 0.0098 | 0.9032 | 0.0154 | 50 | 36 |
| 9 | 0.0001 | 8 | 64 | 4 | 0.520466 | 0.0067 | 0.9481 | 0.0340 | 50 | 36 |
| 10 | 0.0001 | 16 | 256 | 5 | 0.538698 | 0.0104 | 0.9930 | 0.0598 | 50 | 15 |
| 11 | 0.0001 | 8 | 256 | 4 | 0.570721 | 0.0100 | 0.9799 | 0.0496 | 50 | 15 |
| 12 | 0.0001 | 8 | 256 | 2 | 0.559823 | 0.0089 | 0.9876 | 0.0493 | 50 | 16 |
| 13 | 0.001 | 8 | 256 | 3 | 0.585252 | 0.0106 | 0.9148 | 0.0207 | 50 | 14 |
| 14 | 0.0001 | 16 | 256 | 2 | 0.562631 | 0.0092 | 0.9799 | 0.0491 | 50 | 14 |
| 15 | 0.0001 | 8 | 256 | 1 | 0.551377 | 0.0099 | 0.9876 | 0.0505 | 50 | 14 |
| 16 | 0.001 | 16 | 256 | 1 | 0.574587 | 0.0101 | 0.9311 | 0.0213 | 49 | 14 |
| 17 | 0.0001 | 16 | 64 | 1 | 0.559924 | 0.0068 | 0.9613 | 0.0310 | 50 | 35 |
| 18 | 0.001 | 16 | 64 | 4 | 0.591485 | 0.0129 | 0.9024 | 0.0114 | 50 | 34 |
| 19 | 0.001 | 8 | 256 | 5 | 0.555662 | 0.0091 | 0.9225 | 0.0258 | 50 | 15 |
| 20 | 0.001 | 16 | 256 | 5 | 0.543521 | 0.0106 | 0.9210 | 0.0268 | 50 | 14 |
| 21 | 0.0001 | 8 | 64 | 2 | 0.486985 | 0.0074 | 0.9450 | 0.0382 | 50 | 35 |
| 22 | 0.0001 | 8 | 64 | 1 | 0.512896 | 0.0075 | 0.9551 | 0.0360 | 50 | 35 |
| 23 | 0.001 | 16 | 64 | 3 | 0.556660 | 0.0108 | 0.9070 | 0.0162 | 50 | 36 |
| 24 | 0.001 | 8 | 64 | 1 | 0.575998 | 0.0119 | 0.9024 | 0.0138 | 50 | 37 |
| 25 | 0.001 | 16 | 256 | 2 | 0.553566 | 0.0119 | 0.9163 | 0.0238 | 50 | 16 |
| 26 | 0.0001 | 16 | 256 | 4 | 0.571007 | 0.0097 | 0.9768 | 0.0491 | 50 | 13 |
| 27 | 0.0001 | 16 | 256 | 3 | 0.573733 | 0.0098 | 0.9597 | 0.0487 | 50 | 14 |
| 28 | 0.001 | 8 | 64 | 3 | 0.595951 | 0.0113 | 0.9009 | 0.0123 | 50 | 35 |
| 29 | 0.0001 | 16 | 64 | 4 | 0.537500 | 0.0107 | 0.9179 | 0.0285 | 50 | 32 |
| 30 | 0.0001 | 8 | 64 | 3 | 0.474839 | 0.0072 | 0.9435 | 0.0388 | 50 | 31 |
| 31 | 0.0001 | 16 | 256 | 1 | 0.567711 | 0.0103 | 0.9783 | 0.0496 | 50 | 11 |
| 32 | 0.0001 | 16 | 64 | 5 | 0.505230 | 0.0076 | 0.9404 | 0.0427 | 50 | 28 |
| 33 | 0.001 | 8 | 64 | 4 | 0.585638 | 0.0121 | 0.9070 | 0.0159 | 50 | 31 |
| 34 | 0.001 | 16 | 64 | 5 | 0.564795 | 0.0112 | 0.9055 | 0.0166 | 50 | 32 |
| 35 | 0.001 | 8 | 256 | 4 | 0.544952 | 0.0087 | 0.9280 | 0.0257 | 50 | 13 |
| 36 | 0.0001 | 8 | 256 | 3 | 0.557441 | 0.0098 | 0.9636 | 0.0491 | 50 | 12 |
| 37 | 0.001 | 8 | 256 | 2 | 0.574575 | 0.0111 | 0.9334 | 0.0228 | 50 | 13 |
| 38 | 0.001 | 16 | 64 | 2 | 0.593499 | 0.0126 | 0.9063 | 0.0173 | 50 | 32 |
| 39 | 0.001 | 16 | 256 | 3 | 0.536294 | 0.0098 | 0.9233 | 0.0267 | 50 | 13 |
| 40 | 0.0001 | 8 | 64 | 5 | 0.526286 | 0.0079 | 0.9411 | 0.0425 | 50 | 31 |

*(FPR/FNR columns above are rounded to 4 decimals; `results/raw_runs.csv` holds full precision. The 3-consecutive-window alert rule from Milestone 1 is a deployment-time aggregation on top of these per-window numbers and is outside the DoE response.)*

---

## 6. Conclusion

The Milestone 1 syscall autoencoder was fine-tuned with a 2³ full-factorial Design of Experiments on the primary dataset (LID-DS 2021, scenario PHP_CWE-434): 47,300 real one-second syscall-count windows, three factors (learning rate 1e-4/1e-3, bottleneck 8/16, batch 64/256), five seeds per combination, 40 randomized training runs. The model-validation checks passed (Levene F(7, 32) = 0.755, p = 0.628; residual normality W = 0.978, p = 0.607), and the type-II ANOVA identified **two large effects of comparable magnitude** — the learning rate (F = 29.7, p ≈ 1e-5, partial η² ≈ 0.48) and the learning-rate × batch interaction (F = 31.3, p < 0.0001, partial η² ≈ 0.49): the learning rate helps only in combination with batch 64 (+0.074 pooled AUC; at batch 256 the two learning rates are indistinguishable) — a subtlety that one-factor-at-a-time tuning would not have detected. The bottleneck width was statistically irrelevant in the tested range. The recommended configuration is **lr = 1e-3, bottleneck = 8, batch = 64** (mean AUC-ROC 0.5946, std 0.0198, 95% CI [0.575, 0.614] — the highest mean of all eight treatments, whose worst seed still exceeds the best of four other treatments). The resulting fine-tuned model (test AUC-ROC 0.6027, FPR 1.1% at the designed 99th-percentile threshold, 25 µs CPU inference, 13.5 KB) is adopted for the next milestone, where richer features and the remaining data sources are the planned path toward stronger absolute detection performance.
