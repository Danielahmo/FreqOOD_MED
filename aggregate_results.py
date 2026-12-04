"""Aggregate per-seed score CSVs into AUROC per OOD category (cs-ID, near, far) and their mean.

For every OOD subset, AUROC is computed against the ID test set; subsets are averaged within each
category, categories are averaged per seed, and mean/std are reported over seeds.

Expected layout: <exp_root>/<config>/seed_*/<postprocessor>_all_scores.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def category_auroc(df):
    """AUROC (%) per category for one seed."""
    is_id = df['split'] == 'id_test'
    category = np.where(df['dataset'] == 'csid', 'csid', df['split'].str.split('/').str[0])
    records = []
    for subset in df.loc[~is_id, 'split'].unique():
        sub = df[is_id | (df['split'] == subset)]
        y = (sub['split'] != 'id_test').astype(int).to_numpy()
        records.append({'category': category[(df['split'] == subset).to_numpy()][0],
                        'AUROC': 100 * roc_auc_score(y, sub['ood_score'].to_numpy())})
    return pd.DataFrame(records).groupby('category')['AUROC'].mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exp_root', required=True)
    p.add_argument('--postprocessor', default='residual')
    args = p.parse_args()

    rows = []
    for config_dir in sorted(glob.glob(os.path.join(args.exp_root, '*'))):
        csvs = sorted(glob.glob(os.path.join(config_dir, 'seed_*', f'{args.postprocessor}_all_scores.csv')))
        if not csvs:
            continue
        per_seed = pd.DataFrame([category_auroc(pd.read_csv(c)) for c in csvs])
        per_seed['mean'] = per_seed[['csid', 'near', 'far']].mean(axis=1)
        for col in ['csid', 'near', 'far', 'mean']:
            rows.append({'config': os.path.basename(config_dir), 'category': col, 'n_seeds': len(csvs),
                         'AUROC_mean': per_seed[col].mean(), 'AUROC_std': per_seed[col].std()})

    out = pd.DataFrame(rows)
    path = os.path.join(args.exp_root, f'{args.postprocessor}_AUROC_summary.csv')
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
