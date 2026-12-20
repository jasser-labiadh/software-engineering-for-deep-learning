"""Statistical analysis of the DoE raw data (Section 3 of the template).

Usage:
    python src/analyze.py --runs results/raw_runs.csv --outdir results
Produces: figures (boxplots per factor, per-treatment boxplot, interaction
plot, Q-Q plot), analysis.json (descriptive stats, Levene, ANOVA with partial
eta squared, recommended treatment) and a console interpretation summary.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats as st  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.stats.anova import anova_lm  # noqa: E402

RESPONSE = "auc"
FACTORS = ["lr", "bottleneck", "batch"]


def treatment_key(r):
    return f"lr={r['lr']:g} bn={r['bottleneck']} bs={r['batch']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.runs)
    df["treatment"] = df.apply(treatment_key, axis=1)
    out = {"n_runs": len(df), "response": RESPONSE}

    groups = [g[RESPONSE].to_numpy() for _, g in df.groupby("treatment")]
    lev = st.levene(*groups, center="median")
    out["levene"] = dict(statistic=float(lev.statistic), p_value=float(lev.pvalue))

    out["normality_per_treatment"] = {}
    for t, g in df.groupby("treatment"):
        if len(g) >= 3:
            out["normality_per_treatment"][t] = dict(
                shapiro_p=float(st.shapiro(g[RESPONSE]).pvalue))

    out["descriptive_by_treatment"] = (
        df.groupby("treatment")[RESPONSE]
        .agg(mean="mean", std="std", n="count").round(6).to_dict("index")
    )
    out["descriptive_by_factor"] = {}
    for f in FACTORS:
        out["descriptive_by_factor"][f] = (
            df.groupby(f)[RESPONSE].agg(mean="mean", std="std", n="count")
            .round(6).to_dict("index")
        )

    formula = f"{RESPONSE} ~ C(lr) * C(bottleneck) * C(batch)"
    fit = smf.ols(formula, data=df).fit()
    aov = anova_lm(fit, typ=2)
    resid_ss = float(aov.loc["Residual", "sum_sq"])
    aov["partial_eta_sq"] = aov["sum_sq"] / (aov["sum_sq"] + resid_ss)
    out["anova"] = {
        str(idx): dict(
            sum_sq=float(row["sum_sq"]), df=float(row["df"]),
            F=float(row["F"]), p_value=float(row["PR(>F)"]),
            partial_eta_sq=float(row["partial_eta_sq"]),
        )
        for idx, row in aov.iterrows()
    }
    out["residuals_shapiro_p"] = float(st.shapiro(fit.resid).pvalue) \
        if len(df) >= 3 else None
    sw = st.shapiro(fit.resid)
    out["residuals_shapiro"] = dict(W=float(sw.statistic),
                                    p_value=float(sw.pvalue))
    infl = fit.get_influence()
    rstud = np.asarray(infl.resid_studentized_external)
    out["studentized_residuals"] = dict(
        min=float(rstud.min()), max=float(rstud.max()),
        beyond_abs3=int((np.abs(rstud) > 3).sum()))

    means = df.groupby(["lr", "bottleneck", "batch"])[RESPONSE].mean()
    best = means.idxmax()
    best_df = df[(df["lr"] == best[0]) & (df["bottleneck"] == best[1])
                 & (df["batch"] == best[2])][RESPONSE]
    ms_res = resid_ss / fit.df_resid
    tcrit = st.t.ppf(0.975, fit.df_resid)
    n_best = len(best_df)
    sd_best = float(best_df.std(ddof=1)) if n_best > 1 else 0.0
    ci95 = float(tcrit * np.sqrt(ms_res / n_best)) if n_best > 1 else 0.0
    out["best_treatment"] = dict(
        lr=float(best[0]), bottleneck=int(best[1]), batch=int(best[2]),
        mean_auc=float(means.max()), std=sd_best, n=int(n_best),
        ci95_halfwidth=ci95,
        ci95_low=float(means.max() - ci95),
        ci95_high=float(means.max() + ci95),
    )
    out["treatment_ranking"] = [
        dict(lr=k[0], bottleneck=k[1], batch=k[2], mean_auc=float(v))
        for k, v in means.sort_values(ascending=False).items()
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, f in zip(axes, FACTORS):
        levels = sorted(df[f].unique())
        data = [df.loc[df[f] == lv, RESPONSE].to_numpy() for lv in levels]
        ax.boxplot(data, tick_labels=[str(lv) for lv in levels])
        ax.set_title(f"Factor: {f}")
        ax.set_ylabel("AUC-ROC")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "boxplots_per_factor.png", dpi=150)
    plt.close(fig)

    order = sorted(df["treatment"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.boxplot([df.loc[df["treatment"] == t, RESPONSE].to_numpy() for t in order],
               tick_labels=order)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_ylabel("AUC-ROC")
    ax.set_title("Response by treatment (all factor combinations)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "boxplot_treatments.png", dpi=150)
    plt.close(fig)

    bns = sorted(df["bottleneck"].unique())
    xpos = np.arange(len(bns))
    fig, ax = plt.subplots(figsize=(6, 5))
    for lr in sorted(df["lr"].unique()):
        for bs in sorted(df["batch"].unique()):
            sub = df[(df["lr"] == lr) & (df["batch"] == bs)] \
                .groupby("bottleneck")[RESPONSE].mean()
            ax.plot(xpos, [sub[b] for b in bns], marker="o",
                    label=f"lr={lr:g}, bs={bs:g}")
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(b) for b in bns])
    ax.set_xlabel("bottleneck")
    ax.set_ylabel("mean AUC-ROC")
    ax.set_title("Interaction plot (mean AUC)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(figdir / "interaction_plot.png", dpi=150)
    plt.close(fig)

    resid = np.asarray(fit.resid)
    osm, osr = st.probplot(resid, dist="norm", fit=False)[:2]
    mu = float(resid.mean())
    sd = float(np.sqrt(resid_ss / fit.df_resid))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(osm, osr, s=26, color="#1f77b4", zorder=3)
    xs = np.linspace(float(osm.min()), float(osm.max()), 2)
    ax.plot(xs, mu + sd * xs, color="crimson", lw=1.5, zorder=2,
            label="line expected under normality")
    ax.set_xlabel("Theoretical quantiles (normal)")
    ax.set_ylabel("Ordered residuals")
    ax.set_title("Normal probability plot of ANOVA residuals (n = 40)")
    note = (f"Shapiro-Wilk: W = {sw.statistic:.3f}, p = {sw.pvalue:.3f}\n"
            f"Levene: F(7, 32) = {lev.statistic:.3f}, p = {lev.pvalue:.3f}\n"
            f"max |studentized residual| = {np.abs(rstud).max():.2f}")
    ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"))
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "qq_plot_residuals.png", dpi=150)
    plt.close(fig)

    ms_res = resid_ss / fit.df_resid
    tcrit = st.t.ppf(0.975, fit.df_resid)
    lrs = sorted(df["lr"].unique())
    batches = sorted(df["batch"].unique())
    xpos = np.arange(len(lrs))
    ci_points = {}
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for bs in batches:
        means_, yerr = [], []
        for lr in lrs:
            g = df[(df["lr"] == lr) & (df["batch"] == bs)][RESPONSE]
            m = float(g.mean())
            se = np.sqrt(ms_res / len(g))
            means_.append(m)
            yerr.append(tcrit * se)
            ci_points[f"lr={lr:g}|bs={bs:g}"] = dict(
                mean=m, n=int(len(g)),
                ci95_low=m - tcrit * se, ci95_high=m + tcrit * se)
        means_ = np.array(means_)
        yerr = np.array(yerr)
        ax.errorbar(xpos, means_, yerr=yerr, marker="o", capsize=5, lw=1.6,
                    label=f"batch = {bs:g}")
        for x, m, e in zip(xpos, means_, yerr):
            ax.annotate(f"{m:.4f}", (x, m), textcoords="offset points",
                        xytext=(8, 5), fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{lr:g}" for lr in lrs])
    ax.set_xlabel("learning rate")
    ax.set_ylabel("mean AUC-ROC")
    ax.set_title("Interaction lr x batch: means with 95% CI\n"
                 "(pooled over bottleneck; ANOVA residual variance)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "interaction_lr_batch_ci.png", dpi=150)
    plt.close(fig)
    out["interaction_lr_batch_ci"] = ci_points

    with open(outdir / "analysis.json", "w") as f:
        json.dump(out, f, indent=1, default=str)

    print(f"runs={out['n_runs']}  Shapiro W={sw.statistic:.3f} "
          f"p={sw.pvalue:.3f}  Levene F(7,32)={lev.statistic:.3f} "
          f"p={lev.pvalue:.3f}")
    print("\nANOVA table (type II):")
    show = aov.round(5).astype(object)
    show.loc["Residual", "partial_eta_sq"] = ""
    print(show)
    bt = out["best_treatment"]
    print(f"\nbest treatment: lr={bt['lr']:g} bottleneck={bt['bottleneck']} "
          f"batch={bt['batch']} (mean AUC={bt['mean_auc']:.4f}, "
          f"std={bt['std']:.4f}, 95% CI [{bt['ci95_low']:.4f}, "
          f"{bt['ci95_high']:.4f}], n={bt['n']})")
    print(f"figures + analysis.json written to {outdir}")


if __name__ == "__main__":
    main()
