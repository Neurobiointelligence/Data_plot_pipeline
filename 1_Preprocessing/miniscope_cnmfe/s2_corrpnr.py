"""Step 2 - CNMF-E summary images (correlation Cn and peak-to-noise PNR) + seed-count table to pick
min_corr / min_pnr. Look at qc2_corr_pnr.png before choosing thresholds.

Usage: python s2_corrpnr.py --out <outdir> [--gsig 3]
"""
import argparse, os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mscope_common import load_json, save_json, caiman_bootstrap
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--gsig', type=int, default=3)
    a = ap.parse_args(); t0 = time.time()
    cm = caiman_bootstrap()
    from scipy.ndimage import maximum_filter
    s1 = load_json(os.path.join(a.out, 'step1.json'))
    Yr, dims, T = cm.load_memmap(s1['memmap'])
    images = np.reshape(Yr.T, [T] + list(dims), order='F')
    cn, pnr = cm.summary_images.correlation_pnr(images, gSig=a.gsig, swap_dim=False)
    cn, pnr = np.nan_to_num(cn), np.nan_to_num(pnr)
    np.save(os.path.join(a.out, 'cn.npy'), cn); np.save(os.path.join(a.out, 'pnr.npy'), pnr)
    b = s1['border'] + a.gsig
    inner = np.zeros_like(cn, bool); inner[b:-b, b:-b] = True
    lm = (cn * pnr == maximum_filter(cn * pnr, size=2 * a.gsig + 1)) & inner
    tab = {f'{c}/{p}': int((lm & (cn > c) & (pnr > p)).sum()) for c in (0.7, 0.75, 0.8, 0.85, 0.9) for p in (5, 7, 10, 12)}
    save_json(dict(gsig=a.gsig, cn_pct=np.percentile(cn[inner], [50, 90, 99]).round(3).tolist(),
                   pnr_pct=np.percentile(pnr[inner], [50, 90, 99]).round(1).tolist(), seeds_corr_pnr=tab),
              os.path.join(a.out, 'step2.json'))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(cn, cmap='gray', vmin=0.3, vmax=1); ax[0].set_title(f'Cn (gSig={a.gsig})')
    ax[1].imshow(pnr, cmap='gray', vmax=np.percentile(pnr, 99.8)); ax[1].set_title('PNR')
    ax[2].imshow(cn * pnr, cmap='gray', vmax=np.percentile(cn * pnr, 99.8)); ax[2].set_title('Cn x PNR (cell bodies = bright round blobs)')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'qc2_corr_pnr.png'), dpi=80)
    print(f'corr/pnr {time.time() - t0:.0f} s; local-max seeds by min_corr/min_pnr: {json.dumps(tab)}', flush=True)


if __name__ == '__main__':
    main()
