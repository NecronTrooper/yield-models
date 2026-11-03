"""
Сводка абляции: RMSE и R² по наборам признаков в сравнении с полным набором A.

  python src/ablation_summary.py --name wheat_ablation --reference wheat_A

Полный набор A берётся из запуска --reference (те же строки, те же фолды, те же модели), поэтому
различие можно проверять парно по фолдам. Файлы: ablation.csv, ablation.md, figures/ablation.png.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402


def load_parts(name):
    rows = []
    for p in glob.glob(os.path.join(C.RESULTS_DIR, name, "parts", "*_folds.csv")):
        d = pd.read_csv(p)
        if "subset" not in d:
            continue
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="wheat_ablation")
    ap.add_argument("--reference", default="wheat_A")
    a = ap.parse_args()
    from scipy.stats import wilcoxon

    abl = load_parts(a.name)
    ref = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(C.RESULTS_DIR, a.reference, "parts", "*_folds.csv"))],
                    ignore_index=True)
    models = sorted(abl.model.unique())
    ref = ref[ref.model.isin(models) | ref.model.str.startswith("Baseline")].assign(subset="A: все блоки", n_features=46)
    base = ref[ref.model.str.startswith("Baseline")]
    full = pd.concat([abl, ref[~ref.model.str.startswith("Baseline")]], ignore_index=True)

    rows = []
    for (subset, scheme, model), d in full.groupby(["subset", "scheme", "model"]):
        r = ref[(ref.scheme == scheme) & (ref.model == model)].sort_values("fold")
        d = d.sort_values("fold")
        diff = d.rmse.values - r.rmse.values
        p = np.nan
        if subset != "A: все блоки" and len(diff) == len(r) and (diff != 0).any():
            p = wilcoxon(diff).pvalue
        rows.append({"subset": subset, "n_features": int(d.n_features.iloc[0]), "scheme": scheme, "model": model,
                     "rmse": d.rmse.mean(), "rmse_std": d.rmse.std(), "r2": d.r2.mean(),
                     "delta_rmse_vs_A": d.rmse.mean() - r.rmse.mean(),
                     "delta_pct_vs_A": 100 * (d.rmse.mean() / r.rmse.mean() - 1),
                     "folds_worse_than_A": int((diff > 0).sum()), "p_wilcoxon_vs_A": p})
    t = pd.DataFrame(rows)
    order = ["A: все блоки"] + [s.replace("-", "+") for s in sorted(set(abl.subset.str.replace("+", "-")), key=lambda x: -x.count("-"))]
    t["_o"] = t.subset.map({s: i for i, s in enumerate(order)})
    t = t.sort_values(["scheme", "model", "_o"]).drop(columns="_o")
    out = os.path.join(C.RESULTS_DIR, a.name)
    t.round(4).to_csv(os.path.join(out, "ablation.csv"), index=False)

    # Markdown: по схемам, модели в столбцах
    md = []
    for scheme in ("by_year", "random"):
        sub = t[t.scheme == scheme]
        piv = sub.pivot(index="subset", columns="model", values="rmse").reindex(order)
        pct = sub.pivot(index="subset", columns="model", values="delta_pct_vs_A").reindex(order)
        nf = sub.drop_duplicates("subset").set_index("subset")["n_features"].reindex(order)
        md.append(f"### Схема: {scheme}\n")
        md.append("| Набор признаков | Признаков | " + " | ".join(f"RMSE {m} (Δ%)" for m in models) + " |")
        md.append("|---|---|" + "|".join("---" for _ in models) + "|")
        for s in order:
            cells = [f"{piv.loc[s, m]:.0f} ({pct.loc[s, m]:+.0f}%)" if s != "A: все блоки" else f"{piv.loc[s, m]:.0f}" for m in models]
            md.append(f"| {s} | {int(nf[s])} | " + " | ".join(cells) + " |")
        b = base[base.scheme == scheme].groupby("model").rmse.mean()
        md.append("\nОриентиры (RMSE): " + "; ".join(f"{k.replace('Baseline: ', '')} {v:.0f}" for k, v in b.items()) + "\n")
    with open(os.path.join(out, "ablation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, scheme in zip(axs, ("random", "by_year")):
        sub = t[(t.scheme == scheme)]
        piv = sub.pivot(index="subset", columns="model", values="rmse").reindex(order)
        piv.plot.barh(ax=ax, width=0.8)
        for _, r in base[base.scheme == scheme].groupby("model").rmse.mean().items() if False else []:
            pass
        bm = base[(base.scheme == scheme) & (base.model == "Baseline: среднее района")].rmse.mean()
        ax.axvline(bm, ls="--", color="gray", lw=0.9); ax.text(bm, -0.45, " среднее района", fontsize=7, color="gray")
        ax.set_title(f"RMSE по наборам признаков ({scheme})"); ax.set_xlabel("RMSE, кг/га"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "ablation.png"), dpi=150)
    print("\n".join(md))


if __name__ == "__main__":
    main()
