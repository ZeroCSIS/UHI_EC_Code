from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_export_utils import apply_academic_rcparams, save_two_versions

apply_academic_rcparams()

IN_SIGN = Path('Paper/si_landuse_interaction_sign_consistency_vs_main.csv')
OUT_PNG = Path('Paper/si_landuse_interaction_signmatch_overview.png')
OUT_CSV = Path('Paper/si_landuse_interaction_signmatch_overview.csv')

SHARES = ['urban_hard_share', 'green_agri_plus_golf_share']
CHANNELS = ['UHI_to_EC_allused', 'UHI_to_EC_buy', 'EC_selfpvuse_to_UHI']
BINS = ['20-25', '25-30', '30-35', '35-40']

ROW_LABEL = {
    'UHI_to_EC_allused': 'UHI -> EC_allused',
    'UHI_to_EC_buy': 'UHI -> EC_buy',
    'EC_selfpvuse_to_UHI': 'EC_selfpvuse -> UHI',
}
TITLE = {
    'urban_hard_share': 'A. Moderator: urban_share',
    'green_agri_plus_golf_share': 'B. Moderator: green_share',
}


def code_row(r: pd.Series) -> int:
    # 2: same sign, 1: opposite but near-zero / weak, 0: opposite and significant
    if bool(r['sign_match']):
        return 2
    if bool(r['same_direction_or_near_zero']):
        return 1
    return 0


def main():
    df = pd.read_csv(IN_SIGN)
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                'share_var': r['share_var'],
                'channel': r['channel'],
                'temp_bin': r['temp_bin'],
                'status_code': code_row(r),
                'estimate': r['estimate'],
                'main_coef': r['main_coef'],
                'p_value': r['p_value'],
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    cmap = plt.matplotlib.colors.ListedColormap(['#d73027', '#fee08b', '#1a9850'])
    norm = plt.matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for idx, (ax, share) in enumerate(zip(axes, SHARES)):
        sub = out[out['share_var'] == share].copy()
        mat = np.full((len(CHANNELS), len(BINS)), np.nan)
        ann = np.empty((len(CHANNELS), len(BINS)), dtype=object)
        for i, ch in enumerate(CHANNELS):
            for j, tb in enumerate(BINS):
                r = sub[(sub['channel'] == ch) & (sub['temp_bin'] == tb)]
                if r.empty:
                    continue
                rr = r.iloc[0]
                mat[i, j] = rr['status_code']
                ann[i, j] = f"{rr['estimate']:+.3f}\n(main {rr['main_coef']:+.3f})"

        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect='auto')
        for i in range(len(CHANNELS)):
            for j in range(len(BINS)):
                if np.isnan(mat[i, j]):
                    continue
                ax.text(j, i, ann[i, j], ha='center', va='center', fontsize=8)
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels(BINS)
        ax.set_yticks(range(len(CHANNELS)))
        if idx == 0:
            ax.set_yticklabels([ROW_LABEL[c] for c in CHANNELS])
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis='y', left=False)
        ax.set_title(TITLE[share], fontsize=11, weight='bold')

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor='#1a9850', edgecolor='none', label='Same sign as main text'),
        Patch(facecolor='#fee08b', edgecolor='none', label='Opposite sign but weak/near-zero'),
        Patch(facecolor='#d73027', edgecolor='none', label='Opposite sign and significant'),
    ]
    # Reserve dedicated bottom space for legend to avoid overlap with x-axis tick labels.
    fig.subplots_adjust(left=0.14, right=0.99, top=0.86, bottom=0.25, wspace=0.16)
    fig.legend(
        handles=legend_handles,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.05),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        'SI: Sign consistency vs main-text R1/R2 by channel and temperature bin (q50 marginal effects)',
        fontsize=13,
        weight='bold',
        y=0.96,
    )
    labeled_path, notxt_path = save_two_versions(fig, OUT_PNG.stem, OUT_PNG.parent)
    plt.close(fig)
    print(f'saved: {OUT_CSV}')
    print(f"saved pdf: {labeled_path}")
    print(f"saved pdf: {notxt_path}")


if __name__ == '__main__':
    main()
