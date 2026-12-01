"""Simple masked Multinomial Logit (MNL) benchmark for Swissmetro GA=0 pilot.

Usage:
  python scripts/run_swissmetro_baseline.py \
      --data data/processed/swissmetro_output/swissmetro_pilot_ga0.csv \
      --output data/processed/swissmetro_output

This is a quick reference model, NOT a final paper-grade econometric specification.
All fitting uses only the training split. Test responses are never used for fitting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

C = 3

def matrices(df):
    n = len(df)
    x = np.zeros((n, C, 5))
    # ASC_train fixed to 0 for identification. ASC_SM and ASC_CAR estimated.
    x[:, 1, 0] = 1
    x[:, 2, 1] = 1
    x[:, :, 2] = df[['TRAIN_TT', 'SM_TT', 'CAR_TT']].to_numpy(dtype=float) / 100
    x[:, :, 3] = df[['TRAIN_CO', 'SM_CO', 'CAR_CO']].to_numpy(dtype=float) / 100
    x[:, 0, 4] = df['TRAIN_HE'].to_numpy(dtype=float) / 100
    x[:, 1, 4] = df['SM_HE'].to_numpy(dtype=float) / 100
    availability = df[['TRAIN_AV', 'SM_AV', 'CAR_AV']].to_numpy(dtype=bool)
    y = df['CHOICE'].to_numpy(dtype=int) - 1
    return x, availability, y

def log_prob(x, available, theta):
    utilities = np.einsum('nkp,p->nk', x, theta)
    utilities = np.where(available, utilities, -1e10)
    return utilities - logsumexp(utilities, axis=1, keepdims=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/processed/swissmetro_output/swissmetro_pilot_ga0.csv')
    p.add_argument('--output', default='data/processed/swissmetro_output')
    a = p.parse_args()
    df = pd.read_csv(a.data)
    train = df.query("split == 'train'").copy()
    test = df.query("split == 'test'").copy()
    xtr, avtr, ytr = matrices(train)
    xte, avte, yte = matrices(test)

    def obj(t):
        logp = log_prob(xtr, avtr, t)
        return -logp[np.arange(len(ytr)), ytr].mean()

    # Constrain cost/time/headway negative to preserve expected monotonicity.
    fit = minimize(obj, np.array([0., 0., -0.5, -0.5, -0.3]), method='L-BFGS-B',
                   bounds=[(None, None), (None, None), (None, 0), (None, 0), (None, 0)])
    if not fit.success:
        raise RuntimeError(fit.message)
    lp = log_prob(xte, avte, fit.x)
    probs = np.exp(lp)
    onehot = np.eye(C)[yte]
    metrics = {
        'dataset': 'Swissmetro; GA=0 only; all valid trip purposes',
        'test_rows': int(len(test)),
        'test_respondents': int(test.ID.nunique()),
        'test_nll': float(-lp[np.arange(len(yte)), yte].mean()),
        'test_top1_accuracy': float((probs.argmax(axis=1) == yte).mean()),
        'test_brier_sum': float(np.square(probs - onehot).sum(axis=1).mean()),
        'observed_mode_shares': {k: float(onehot[:, i].mean()) for i, k in enumerate(['TRAIN','SWISSMETRO','CAR'])},
        'predicted_mode_shares': {k: float(probs[:, i].mean()) for i, k in enumerate(['TRAIN','SWISSMETRO','CAR'])},
        'coefficients': {k: float(v) for k, v in zip(['ASC_SM','ASC_CAR','B_TIME_PER_100_MIN','B_COST_PER_100_CHF','B_HEADWAY_PER_100_MIN'], fit.x)},
        'model_note': 'Simple restricted MNL for pipeline validation, not a final competitive baseline',
    }
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'pilot_mnl_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    test[['row_id', 'ID', 'CHOICE']].assign(
        p_train=probs[:,0], p_swissmetro=probs[:,1], p_car=probs[:,2]
    ).to_csv(out / 'pilot_mnl_test_predictions.csv', index=False)
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
