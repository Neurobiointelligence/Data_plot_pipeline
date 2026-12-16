"""Step 4 - deliverables from a CNMF-E run: transient detection, best 10-s window (motion/IMU events
excluded), raw / pixel-dF/F / CNMF-E neural-dF/F videos (same time span), peak-frame image with
active cells circled in yellow, cell map, trace figure, CSV tables, summary.json + README.md.

Usage: python s4_outputs.py --out <outdir> --tag <tag> [--tiers accepted,review] [--win-s 10] [--z 3.5]
"""
import argparse, os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mscope_common import load_json, save_json, caiman_bootstrap, open_session, read_frames, robust_sd_neg
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--tiers', default='accepted,review'); ap.add_argument('--win-s', type=float, default=10.0)
    ap.add_argument('--z', type=float, default=3.5); ap.add_argument('--vmax-dff', type=float, default=0.15)
    ap.add_argument('--window-start-s', type=float, default=None, help='force the video window start (s)')
    a = ap.parse_args(); t0 = time.time()
    cm = caiman_bootstrap()
    import cv2, imageio.v2 as iio, pandas as pd
    from scipy.ndimage import uniform_filter1d, gaussian_filter, binary_dilation
    from scipy.signal import find_peaks
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    O = a.out; S = load_json(os.path.join(O, 'session.json')); s1 = load_json(os.path.join(O, 'step1.json'))
    z_ = np.load(os.path.join(O, f'cnmfe_{a.tag}.npz'), allow_pickle=False)
    fps, T, ds, crop = S['fps'], S['T'], S['ds'], S['crop']; dims = tuple(z_['dims'])
    tiers = [t.strip() for t in a.tiers.split(',')]
    sel = np.nonzero(np.isin(z_['tier'], tiers))[0]; n = len(sel)
    if n == 0:
        sys.exit('no components in the requested tiers')
    C, YrA, Sp, dff = z_['C'][sel], z_['YrA'][sel], z_['S'][sel], z_['dff'][sel]
    raw = C + YrA; med = np.median(raw, 1, keepdims=True)
    sdv = np.array([max(robust_sd_neg(r), 1e-9) for r in raw])[:, None]
    zt = uniform_filter1d((raw - med) / sdv, 3, axis=1)
    events = [find_peaks(zz, height=a.z, prominence=2.5, distance=max(1, int(fps)))[0] for zz in zt]
    active = zt > a.z
    t = np.load(os.path.join(O, 'frame_t.npy'))
    motion = np.load(os.path.join(O, 'motion_events.npy'))
    imu_mask = np.zeros(T, bool)
    if S.get('has_imu'):
        acc = uniform_filter1d(np.load(os.path.join(O, 'imu_acc.npy')), max(1, int(0.5 * fps)))
        imu_mask = binary_dilation(acc > np.percentile(acc, 99.5), iterations=max(1, int(0.5 * fps)))
    bad = motion | imu_mask
    L = int(round(a.win_s * fps)); evm = np.zeros((n, T), bool)
    for i, e in enumerate(events):
        evm[i, e] = True
    rows = []
    for s0 in range(0, T - L + 1, max(1, int(fps / 6))):
        rows.append((s0, int(evm[:, s0:s0 + L].any(1).sum()), int(evm[:, s0:s0 + L].sum()), bool(bad[s0:s0 + L].any())))
    rw = pd.DataFrame(rows, columns=['s0', 'ncells', 'nevents', 'bad'])
    clean = rw[~rw.bad]
    if a.window_start_s is not None:
        W0 = int(round(a.window_start_s * fps)); window_note = 'forced by user'
    elif len(clean):
        W0 = int(clean.sort_values(['ncells', 'nevents'], ascending=False).iloc[0].s0); window_note = 'best window without motion/IMU events'
    else:
        W0 = int(rw.sort_values(['ncells', 'nevents'], ascending=False).iloc[0].s0); window_note = 'no clean window - motion/IMU events inside'
    W1 = W0 + L; fw = W0 + int(np.argmax(active[:, W0:W1].sum(0))); act_ids = np.nonzero(active[:, fw])[0]
    nwin = int(evm[:, W0:W1].any(1).sum())
    tagw = f'{t[W0]:.1f}-{t[min(W1, T - 1)]:.1f}s'
    print(f'window {tagw} ({window_note}); cells with transients {nwin}/{n}; peak frame {fw} ({len(act_ids)} active)', flush=True)
    # ---------- movies for the window (full-res crop) ----------
    src = S['source']; ctx0, ctx1 = max(0, W0 - int(15 * fps)), min(T, W1 + int(15 * fps))
    frames = read_frames(src, ctx0, ctx1, crop)
    sh = np.load(os.path.join(O, 'shifts_rig.npy'))[ctx0:ctx1] * ds
    Yr, _, _ = cm.load_memmap(s1['memmap']); images = np.reshape(Yr.T, [T] + list(dims), order='F')
    def warp(img, dy, dx):
        return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    k = int(np.argmax(np.hypot(*sh.T)))                     # decide the shift sign against CaImAn's own registered frame
    ref = np.asarray(images[ctx0 + k]); best_sign = 1
    if np.hypot(*sh[k]) > 0.5:
        sc_ = []
        for sg in (1, -1):
            w_ = warp(frames[k], sg * sh[k, 0], sg * sh[k, 1]).reshape(dims[0], ds, dims[1], ds).mean((1, 3))
            sc_.append(np.corrcoef(w_[8:-8, 8:-8].ravel(), ref[8:-8, 8:-8].ravel())[0, 1])
        best_sign = 1 if sc_[0] >= sc_[1] else -1
    reg = np.stack([warp(f, best_sign * d[0], best_sign * d[1]) for f, d in zip(frames, sh)]) - S['dark']
    F0p = np.percentile(reg, 10, axis=0)
    lens = F0p > 0.1 * np.percentile(F0p, 99)
    pdff = (reg - F0p) / np.maximum(F0p, 0.05 * np.percentile(F0p, 99)); pdff[:, ~lens] = 0
    w0, w1 = W0 - ctx0, W1 - ctx0
    pdff_w = pdff[w0:w1].astype(np.float32); raw_w = frames[w0:w1]
    pdff_d = uniform_filter1d(gaussian_filter(pdff_w, (0, 1.5, 1.5)), 3, axis=0)
    A = z_['A'][sel]
    F0ds = np.maximum(np.percentile(np.asarray(images[ctx0:ctx1]), 10, axis=0) - S['dark'], 1.0)
    neur = np.tensordot(C[:, W0:W1].T, A, axes=(1, 0)) / F0ds                          # (L, d1, d2)
    H_, W_ = raw_w.shape[1:]
    neur_up = np.stack([cv2.resize(f, (W_, H_), interpolation=cv2.INTER_LINEAR) for f in neur])
    lo, hi = np.percentile(raw_w[:, lens], [0.5, 99.9]); vneur = float(np.percentile(neur_up[neur_up > 0], 99.5)) if (neur_up > 0).any() else 1.0
    cmap = matplotlib.colormaps['inferno']; scale = max(1, int(np.ceil(600 / W_)))
    def to8(img, vmin, vmax, colour):
        x = np.clip((img - vmin) / max(vmax - vmin, 1e-9), 0, 1)
        rgb = (cmap(x)[..., :3] * 255).astype(np.uint8) if colour else (np.stack([x] * 3, -1) * 255).astype(np.uint8)
        rgb = cv2.resize(rgb, (W_ * scale, H_ * scale), interpolation=cv2.INTER_LINEAR)
        return rgb
    def stamp(img, txt):
        img = np.ascontiguousarray(img); cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA); return img
    kw = dict(fps=fps, codec='libx264', quality=8, macro_block_size=2, pixelformat='yuv420p')
    names = {k_: os.path.join(O, f'video_{k_}_{tagw}.mp4') for k_ in ('raw', 'dff', 'neural_dff', 'side_by_side')}
    ws = {k_: iio.get_writer(v, **kw) for k_, v in names.items()}
    for i in range(L):
        tl = f't = {t[W0 + i]:.2f} s'
        f1 = stamp(to8(raw_w[i], lo, hi, False), 'raw  ' + tl); f2 = stamp(to8(pdff_d[i], -0.01, a.vmax_dff, True), 'dF/F  ' + tl)
        f3 = stamp(to8(neur_up[i], 0, vneur, True), 'CNMF-E neural dF/F  ' + tl)
        ws['raw'].append_data(f1); ws['dff'].append_data(f2); ws['neural_dff'].append_data(f3)
        ws['side_by_side'].append_data(np.concatenate([f1, f2, f3], 1))
    for w in ws.values():
        w.close()
    import tifffile
    tifffile.imwrite(os.path.join(O, f'window_raw_{tagw}.tif'), raw_w.astype(np.uint16 if src['kind'] == 'raw' else np.float32), imagej=True, metadata={'axes': 'TYX', 'finterval': 1 / fps})
    tifffile.imwrite(os.path.join(O, f'window_dff_{tagw}.tif'), pdff_w, imagej=True, metadata={'axes': 'TYX', 'finterval': 1 / fps})
    # ---------- figures ----------
    com = z_['com_ds'][sel]; area = z_['area_ds'][sel]; tier = z_['tier'][sel]
    cy, cx = (com[:, 0] + 0.5) * ds - 0.5, (com[:, 1] + 0.5) * ds - 0.5; rad = 0.8 * np.sqrt(area / np.pi) * ds + 2
    fi = fw - W0
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.4))
    ax[0].imshow(raw_w[fi], cmap='gray', vmin=lo, vmax=hi); ax[1].imshow(neur_up[fi], cmap='inferno', vmin=0, vmax=vneur)
    for x_ in ax:
        for i in act_ids:
            x_.add_patch(Circle((cx[i], cy[i]), rad[i], fill=False, ec='yellow', lw=1.6))
        x_.set_xticks([]); x_.set_yticks([])
    ax[0].set_title(f'Raw fluorescence, t = {t[fw]:.2f} s', loc='left'); ax[1].set_title('CNMF-E neural signal (dF/F), same frame', loc='left')
    fig.suptitle(f'{len(act_ids)} cells active simultaneously (yellow) out of {n} extracted', x=0.02, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(O, 'peak_frame_active_cells_circled.png'), dpi=200); plt.close(fig)
    cn = np.load(os.path.join(O, 'cn.npy')); pnr = np.load(os.path.join(O, 'pnr.npy')); img = cn * pnr
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap='gray', vmax=np.percentile(img, 99.8), extent=(-0.5, dims[1] * ds - 0.5, dims[0] * ds - 0.5, -0.5))
    for i in range(n):
        ax.add_patch(Circle((cx[i], cy[i]), rad[i], fill=False, ec='yellow' if tier[i] == 'accepted' else 'cyan', lw=1.0, ls='-' if tier[i] == 'accepted' else '--'))
        ax.text(cx[i] + rad[i] * 0.7, cy[i] - rad[i] * 0.7, str(i + 1), color='w', fontsize=5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'{n} cells: solid yellow = CaImAn-accepted ({(tier == "accepted").sum()}), dashed cyan = review tier ({(tier == "review").sum()})', loc='left', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(O, 'cell_map.png'), dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, max(4, 0.16 * n + 1.5)))
    for i in range(n):
        ax.plot(t, np.clip(zt[i], -3, None) / 10 + i, lw=.35, color='k')
        ax.plot(t[events[i]], np.full(len(events[i]), i + 0.75), '|', color='tab:orange', ms=2.5, mew=.6)
    ax.axvspan(t[W0], t[min(W1, T - 1)], color='gold', alpha=.3, lw=0)
    for m_, c_ in ((motion, '0.75'), (imu_mask, '#c5b0d5')):
        lab = np.diff(np.r_[0, m_.astype(int), 0])
        for s_, e_ in zip(np.nonzero(lab == 1)[0], np.nonzero(lab == -1)[0]):
            ax.axvspan(t[s_], t[min(e_, T - 1)], color=c_, alpha=.5, lw=0)
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(-1, n + 1); ax.set_xlabel('Time (s)'); ax.set_ylabel('Cell # (z, 10 SD per row)')
    ax.set_title('Demixed traces (C+YrA); orange = transients; gold = video window; grey = motion events; purple = IMU spikes', loc='left', fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(O, 'cell_traces.png'), dpi=150); plt.close(fig)
    # ---------- tables ----------
    x0, y0 = crop[2], crop[0]; dur_min = (t[-1] - t[0]) / 60
    tab = pd.DataFrame(dict(cell_id=np.arange(1, n + 1), component=sel, tier=tier, x_px_sensor=np.round(cx + x0, 1), y_px_sensor=np.round(cy + y0, 1),
                            area_px_fullres=area * ds * ds, caiman_snr=np.round(z_['snr'][sel], 2), caiman_rval=np.round(z_['rval'][sel], 2),
                            peak_snr=np.round(z_['psnr'][sel], 1), n_transients=[len(e) for e in events],
                            rate_per_min=np.round([len(e) / dur_min for e in events], 2), peak_dff_pct=np.round(dff.max(1) * 100, 2),
                            active_in_window=evm[:, W0:W1].any(1), active_at_peak_frame=np.isin(np.arange(n), act_ids),
                            decay_g=np.round(z_['g'][sel], 3)))
    tab.to_csv(os.path.join(O, 'cells_summary.csv'), index=False)
    cols = ['t_s'] + [f'cell{i}' for i in range(1, n + 1)]
    pd.DataFrame(np.c_[t, dff.T * 100], columns=cols).round(4).to_csv(os.path.join(O, 'traces_dff_percent.csv'), index=False)
    pd.DataFrame(np.c_[t, (C / z_['F0'][sel]).T * 100], columns=cols).round(4).to_csv(os.path.join(O, 'traces_denoised_dff_percent.csv'), index=False)
    pd.DataFrame(np.c_[t, Sp.T], columns=cols).round(5).to_csv(os.path.join(O, 'spikes_oasis.csv'), index=False)
    pd.DataFrame([(i + 1, int(f), round(float(t[f]), 3), round(float(zt[i, f]), 2)) for i, e in enumerate(events) for f in e],
                 columns=['cell_id', 'frame', 't_s', 'peak_z']).to_csv(os.path.join(O, 'transient_events.csv'), index=False)
    frac = active.mean(0)
    summ = dict(tag=a.tag, tiers=tiers, n_cells=n, n_accepted=int((tier == 'accepted').sum()), n_review=int((tier == 'review').sum()),
                window_s=[round(float(t[W0]), 2), round(float(t[min(W1, T - 1)]), 2)], window_frames=[W0, W1 - 1], window_note=window_note,
                cells_with_transients_in_window=nwin, peak_frame=int(fw), peak_frame_t_s=round(float(t[fw]), 2), cells_active_at_peak=int(len(act_ids)),
                median_rate_per_min=float(np.median(tab.rate_per_min)), total_transients=int(sum(len(e) for e in events)),
                coactive_fraction_in_motion_events=float(frac[motion].mean()) if motion.any() else None,
                coactive_fraction_elsewhere=float(frac[~motion].mean()), shift_sign_used=best_sign,
                motion_event_intervals_s=s1['motion_event_intervals_s'], videos=names, seconds=round(time.time() - t0))
    save_json(summ, os.path.join(O, 'summary.json'))
    s3 = load_json(os.path.join(O, f'step3_{a.tag}.json'))
    ci, ce = summ['coactive_fraction_in_motion_events'], summ['coactive_fraction_elsewhere']
    coact_in = 'n/a (no motion events)' if ci is None else f'{ci:.3f}'
    if ci is None:
        coact_verdict = 'no motion events to compare'
    elif ci > 1.5 * ce:
        coact_verdict = f'{ci / max(ce, 1e-9):.1f}x higher inside motion events - possible motion artefact, inspect those intervals'
    else:
        coact_verdict = f'not elevated inside motion events (ratio {ci / max(ce, 1e-9):.2f}) - no sign of motion-driven co-activation'
    readme = f"""# Miniscope CNMF-E results ({a.tag})

- Cells reported: **{n}** ({summ['n_accepted']} CaImAn-accepted + {summ['n_review']} review tier) from {s3['n_candidates']} CNMF-E candidates
- Recording: {T} frames, {fps:.2f} fps, {t[-1]-t[0]:.1f} s; crop y {crop[0]}-{crop[1]}, x {crop[2]}-{crop[3]} (sensor px), {ds}x spatial downsampling for CNMF-E
- Motion: {len(s1['motion_event_intervals_s'])} motion-event intervals (> {s1['event_thr_fullres_px']} px): {s1['motion_event_intervals_s']}
- Video window: {summ['window_s'][0]}-{summ['window_s'][1]} s ({window_note}); {nwin}/{n} cells with transients
- Peak frame {fw} (t = {t[fw]:.2f} s): {len(act_ids)} cells active simultaneously
- Transients: median {summ['median_rate_per_min']:.1f}/min per cell; total {summ['total_transients']}
- Co-active fraction inside motion events {coact_in} vs elsewhere {summ['coactive_fraction_elsewhere']:.3f}: {coact_verdict}

## Methods (draft text)
Raw frames were cropped to the lens field of view and spatially downsampled {ds}x. Rigid motion was corrected with
NoRMCorre ({'piecewise-rigid' if s1['pw_rigid'] else 'rigid'}, high-pass gSig_filt) and cells were extracted with CNMF-E
(CaImAn {cm.__version__}; gSig={s3['params']['gSig']}, min_corr={s3['params']['min_corr']}, min_pnr={s3['params']['min_pnr']},
ring background, OASIS AR({s3['params']['p']}) deconvolution). Components were accepted by CaImAn evaluation (min_SNR={s3['quality']['min_SNR']},
rval_thr={s3['quality']['rval_thr']}); rejected components with transient peak SNR >= {s3['quality']['review_psnr']}, positive skew and
normal size were visually reviewed (review tier). dF/F = (C+YrA)/F0 with F0 the 30-s running 10th percentile of the
footprint-projected raw signal (background-inclusive, conservative). Transients: peaks > {a.z} robust SD (3-frame smoothing).

## Files
videos: {', '.join(os.path.basename(v) for v in names.values())}; window TIFs; peak_frame_active_cells_circled.png; cell_map.png;
cell_traces.png; cells_summary.csv; traces_dff_percent.csv; traces_denoised_dff_percent.csv; spikes_oasis.csv; transient_events.csv;
QC: qc0_session.png, qc1_motion.png, qc2_corr_pnr.png, qc3_contours_{a.tag}.png, qc3_review_{a.tag}.png
"""
    open(os.path.join(O, 'README.md'), 'w', encoding='utf-8').write(readme)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('videos', 'motion_event_intervals_s')}), flush=True)


if __name__ == '__main__':
    main()
