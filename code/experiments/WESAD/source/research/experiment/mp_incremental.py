"""Frozen held-out MP increment diagnostic; no model or threshold tuning."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss
from itertools import product

ROOT = Path(__file__).resolve().parents[1]
pred = pd.read_csv(ROOT / "results/test_predictions.csv")
models = ["HRV", "Fixed phase MP + HRV", "Fixed strict MP + HRV", "Fixed beat templates + HRV"]
rows = []
for subject, group in pred[pred.Model.isin(models)].groupby("Subject"):
    ref = group[group.Model == "HRV"].sort_values(["Start", "End"])
    for model in models[1:]:
        alt = group[group.Model == model].sort_values(["Start", "End"])
        assert np.array_equal(ref[["Label", "Start", "End"]].to_numpy(),
                              alt[["Label", "Start", "End"]].to_numpy())
        y = ref.Label.to_numpy()
        p0, p1 = ref.Score.to_numpy(), alt.Score.to_numpy()
        rows.append(dict(Subject=subject, Model=model, N=len(y),
                         delta_log_loss=log_loss(y, p1, labels=[0, 1]) - log_loss(y, p0, labels=[0, 1]),
                         delta_brier=brier_score_loss(y, p1) - brier_score_loss(y, p0),
                         improved_log_loss=int(log_loss(y, p1, labels=[0, 1]) < log_loss(y, p0, labels=[0, 1]))))
detail = pd.DataFrame(rows)
detail.to_csv(ROOT / "results/mp_incremental_by_subject.csv", index=False)
rng = np.random.default_rng(5120)
summaries = []
for model, g in detail.groupby("Model"):
    x = g.delta_log_loss.to_numpy()
    b = g.delta_brier.to_numpy()
    boot = x[rng.integers(0, len(x), (20000, len(x)))].mean(axis=1)
    nonzero = x[np.abs(x) > 1e-12]
    signed = np.array(list(product((-1, 1), repeat=len(nonzero)))) @ nonzero
    p_signflip = np.mean(np.abs(signed) >= abs(nonzero.sum()) - 1e-12)
    summaries.append(dict(Model=model, subjects=len(x), mean_delta_log_loss=x.mean(),
                          CI95_low=np.quantile(boot, .025), CI95_high=np.quantile(boot, .975),
                          mean_delta_brier=b.mean(), subjects_improved=int((x < 0).sum()),
                          p_signflip=p_signflip))
summary = pd.DataFrame(summaries)
order = np.argsort(summary.p_signflip.to_numpy())
adjusted = np.empty(len(order))
adjusted[order] = np.minimum(1, np.maximum.accumulate(summary.p_signflip.to_numpy()[order] *
                                                   np.arange(len(order), 0, -1)))
summary["p_Holm_3"] = adjusted
summary.to_csv(ROOT / "results/mp_incremental_summary.csv", index=False)
print(summary.to_string(index=False))
