"""Step 3 - CaImAn CNMF-E fit, CaImAn component evaluation, a second 'review' tier for rejected but
transient-bearing components, per-cell dF/F, QC figures. Writes cnmfe_<tag>.npz/.hdf5 + step3_<tag>.json.

Tiers:  accepted = CaImAn evaluate_components (min_SNR / rval_thr)
        review   = rejected by CaImAn but peak-SNR of (C+YrA) >= --review-psnr, positive skew, normal size,
                   not elongated (axis ratio <= --max-elong), not on the border. On 1-photon data CaImAn's spatial-correlation test is often very low
                   even for real cells, so review-tier cells must be checked visually (qc3_review_<tag>.png).
dF/F:   (C + YrA) / F0, F0 = 30-s running 10th percentile of the footprint-projected raw movie
        (dark offset removed). F0 includes background, so dF/F is conservative (under-estimates).

Usage: python s3_cnmfe.py --out <outdir> [--gsig 3] [--min-corr 0.8] [--min-pnr 10] [--s-min -3] [--tag NAME]
"""
import argparse, os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mscope_common import load_json, save_json, caiman_bootstrap, running_baseline, robust_sd_neg
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--gsig', type=int, default=3)
    ap.add_argument('--min-corr', type=float, default=0.8); ap.add_argument('--min-pnr', type=float, default=10)
    ap.add_argument('--merge-thr', type=float, default=0.7); ap.add_argument('--rf', type=int, default=40)
    ap.add_argument('--stride', type=int, default=20); ap.add_argument('--tsub', type=int, default=2)
    ap.add_argument('--p', type=int, default=1)
    ap.add_argument('--s-min', type=float, default=-3.0, help='OASIS min spike size; negative = multiple of noise; 0 disables')
    ap.add_argument('--min-snr', type=float, default=3.0); ap.add_argument('--rval', type=float, default=0.85)
    ap.add_argument('--review-psnr', type=float, default=6.0); ap.add_argument('--max-elong', type=float, default=2.5); ap.add_argument('--nproc', type=int, default=1)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args(); t0 = time.time()
    tag = a.tag or f'c{a.min_corr}_p{a.min_pnr}'
    cm = caiman_bootstrap()
    from caiman.source_extraction.cnmf import cnmf, params
    from scipy.ndimage import uniform_filter1d, center_of_mass
    from scipy.stats import skew
    S = load_json(os.path.join(a.out, 'session.json')); s1 = load_json(os.path.join(a.out, 'step1.json'))
    fps = S['fps']
    Yr, dims, T = cm.load_memmap(s1['memmap'])
    images = np.reshape(Yr.T, [T] + list(dims), order='F')
    dview = None
    if a.nproc > 1:   # only from a standalone process; inside an interactive kernel the pool can hang on Windows
        _, dview, a.nproc = cm.cluster.setup_cluster(backend='multiprocessing', n_processes=a.nproc, single_thread=False)
    pd_ = dict(dims=dims, fr=fps, decay_time=0.6, method_init='corr_pnr', K=None,
               gSig=(a.gsig, a.gsig), gSiz=(4 * a.gsig + 1, 4 * a.gsig + 1), merge_thr=a.merge_thr, p=a.p,
               tsub=a.tsub, ssub=1, rf=a.rf, stride=a.stride, only_init=True, nb=0, nb_patch=0,
               method_deconvolution='oasis', low_rank_background=None, update_background_components=True,
               min_corr=a.min_corr, min_pnr=a.min_pnr, normalize_init=False, center_psf=True,
               ssub_B=2, ring_size_factor=1.4, del_duplicates=True, border_pix=s1['border'])
    if a.s_min != 0:
        pd_['s_min'] = a.s_min
    opts = params.CNMFParams(params_dict=pd_)
    cnm = cnmf.CNMF(n_processes=max(1, a.nproc), dview=dview, Ain=None, params=opts)
    cnm.fit(images)
    est = cnm.estimates; K = est.A.shape[1]
    print(f'CNMF-E fit {time.time() - t0:.0f} s: {K} components', flush=True)
    cnm.params.set('quality', {'min_SNR': a.min_snr, 'rval_thr': a.rval, 'use_cnn': False})
    est.evaluate_components(images, cnm.params, dview=dview)
    A = est.A.tocsc(); C = np.asarray(est.C, np.float32); YrA = np.asarray(est.YrA, np.float32)
    Sp = np.asarray(est.S, np.float32); raw = C + YrA
    Ad = A.T.toarray().reshape(K, dims[1], dims[0]).transpose(0, 2, 1).astype(np.float32)   # (K, y, x)
    com = np.array([center_of_mass(np.maximum(f, 0)) for f in Ad])                          # (y, x) ds px
    area = np.array([(f > 0.3 * f.max()).sum() for f in Ad])
    def elong(f):   # major/minor axis ratio of the >30%-of-max footprint (vessel edges / dendrites are elongated)
        yy, xx = np.nonzero(f > 0.3 * f.max())
        if len(yy) < 3:
            return np.inf
        ev = np.linalg.eigvalsh(np.cov(np.vstack([yy, xx]), aweights=f[yy, xx]))
        return float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
    ecc = np.array([elong(f) for f in Ad])
    rs = uniform_filter1d(raw, 3, axis=1)
    psnr = np.array([(r.max() - np.median(r)) / max(robust_sd_neg(r), 1e-9) for r in rs])
    sk = np.array([skew(r) for r in rs])
    acc = np.asarray(est.idx_components, int); rej = np.asarray(est.idx_components_bad, int)
    med_area = np.median(area[acc]) if len(acc) else np.median(area)
    b = s1['border'] + a.gsig
    inner = (com[:, 0] >= b) & (com[:, 0] < dims[0] - b) & (com[:, 1] >= b) & (com[:, 1] < dims[1] - b)
    rev = np.array([k for k in rej if psnr[k] >= a.review_psnr and sk[k] > 0.3 and 0.25 * med_area <= area[k] <= 3 * med_area
                    and ecc[k] <= a.max_elong and inner[k]], int)
    tier = np.array(['rejected'] * K, dtype=object); tier[acc] = 'accepted'; tier[rev] = 'review'
    # per-cell dF/F with background-inclusive baseline
    ata = np.asarray(A.multiply(A).sum(0)).ravel(); asum = np.asarray(A.sum(0)).ravel()
    F = np.zeros((K, T), np.float32)
    for s in range(0, T, 2000):
        F[:, s:s + 2000] = (A.T @ np.asarray(Yr[:, s:s + 2000])) / ata[:, None]
    F -= (S['dark'] * asum / ata)[:, None]
    F0 = np.stack([running_baseline(f, fps, 30, 10) for f in F]).astype(np.float32)
    F0 = np.maximum(F0, np.maximum(1.0, 0.05 * np.median(F, 1, keepdims=True)))
    dff = raw / F0
    g = np.array([np.ravel(x)[0] if x is not None and np.size(x) else np.nan for x in est.g]) if est.g is not None else np.full(K, np.nan)
    cnm.save(os.path.join(a.out, f'cnmfe_{tag}.hdf5'))
    np.savez_compressed(os.path.join(a.out, f'cnmfe_{tag}.npz'), A=Ad, C=C, S=Sp, YrA=YrA, dff=dff.astype(np.float32),
                        F0=F0, com_ds=com, area_ds=area, elong=ecc, psnr=psnr, skew=sk, snr=np.asarray(est.SNR_comp),
                        rval=np.asarray(est.r_values), g=g, tier=tier.astype(str), dims=np.array(dims),
                        params=json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in pd_.items()}))
    s_frac = float(np.mean((Sp > 0).mean(1))) if K else 0.0
    info = dict(tag=tag, n_candidates=int(K), n_accepted=int(len(acc)), n_review=int(len(rev)),
                n_rejected=int(K - len(acc) - len(rev)), median_rval_accepted=float(np.median(est.r_values[acc])) if len(acc) else None,
                spike_frame_fraction=s_frac, params=pd_, quality=dict(min_SNR=a.min_snr, rval_thr=a.rval, review_psnr=a.review_psnr, max_elong=a.max_elong),
                seconds=round(time.time() - t0))
    save_json(info, os.path.join(a.out, f'step3_{tag}.json'))
    # QC figures
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    cn = np.load(os.path.join(a.out, 'cn.npy')); pnr = np.load(os.path.join(a.out, 'pnr.npy')); img = cn * pnr
    col = {'accepted': '#1f77b4', 'review': '#d62728', 'rejected': '#ff7f0e'}
    fig, ax = plt.subplots(figsize=(8, 8)); ax.imshow(img, cmap='gray', vmax=np.percentile(img, 99.8))
    for k in range(K):
        ax.contour(Ad[k] > 0.3 * Ad[k].max(), [0.5], colors=col[tier[k]], linewidths=0.9 if tier[k] != 'rejected' else 0.5)
    ax.set_title(f'{tag}: accepted {len(acc)} (blue), review {len(rev)} (red), rejected {K - len(acc) - len(rev)} (orange)', loc='left', fontsize=9)
    ax.axis('off'); fig.tight_layout(); fig.savefig(os.path.join(a.out, f'qc3_contours_{tag}.png'), dpi=90); plt.close(fig)
    show = list(rev[np.argsort(-psnr[rev])]) + list(np.setdiff1d(rej, rev)[np.argsort(-psnr[np.setdiff1d(rej, rev)])])
    show = show[:24]
    if show:
        n = len(show); rows = (n + 1) // 2
        fig = plt.figure(figsize=(16, 1.3 * rows + 0.6)); gs = fig.add_gridspec(rows, 4, width_ratios=[1, 6, 1, 6])
        t = np.arange(T) / fps; w = int(60 * fps)
        for i, k in enumerate(show):
            r_, c_ = divmod(i, 2)
            cy, cx = np.round(com[k]).astype(int); h = 4 * a.gsig
            ys, xs = slice(max(0, cy - h), cy + h + 1), slice(max(0, cx - h), cx + h + 1)
            a1 = fig.add_subplot(gs[r_, 2 * c_]); a1.imshow(img[ys, xs], cmap='gray', vmax=np.percentile(img, 99.8))
            a1.contour(Ad[k][ys, xs] > 0.3 * Ad[k].max(), [0.5], colors=col[tier[k]], linewidths=1); a1.axis('off')
            m = int(np.argmax(rs[k])); s0 = max(0, min(T - w, m - w // 2))
            a2 = fig.add_subplot(gs[r_, 2 * c_ + 1]); z = (raw[k] - np.median(raw[k])) / max(robust_sd_neg(raw[k]), 1e-9)
            a2.plot(t[s0:s0 + w], z[s0:s0 + w], lw=.5, color='0.4'); a2.plot(t[s0:s0 + w], (C[k][s0:s0 + w] - np.median(raw[k])) / max(robust_sd_neg(raw[k]), 1e-9), lw=.8, color=col[tier[k]])
            a2.set_yticks([]); a2.tick_params(labelsize=6)
            a2.set_title(f'#{k} {tier[k]}  SNR {est.SNR_comp[k]:.1f}  r {est.r_values[k]:.2f}  peakSNR {psnr[k]:.1f}', fontsize=7, loc='left')
        fig.suptitle('Non-accepted components (review tier first): footprint on CnxPNR + 60-s trace (grey C+YrA, colour C)', fontsize=9, x=0.01, ha='left')
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f'qc3_review_{tag}.png'), dpi=80); plt.close(fig)
    if dview is not None:
        cm.stop_server(dview=dview)
    print(json.dumps({k: v for k, v in info.items() if k != 'params'}), flush=True)


if __name__ == '__main__':
    main()
