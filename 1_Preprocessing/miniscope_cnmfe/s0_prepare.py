"""Step 0 - inspect a session folder, auto-crop the lens FOV, spatially downsample, write the CaImAn
input movie (float32 BigTIFF) + session.json + QC figure. Also aligns IMU |acc| to frames if present.

Usage: python s0_prepare.py --session <folder> --out <outdir> [--ds 2] [--crop y0 y1 x0 x1] [--pad 48]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mscope_common import open_session, read_frames, save_json, sandbox_shims
import numpy as np


def local_corr(Z):
    """Mean correlation with the 8 neighbours for z-scored movie Z (t, y, x)."""
    cn = np.zeros(Z.shape[1:], np.float32)
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        c = (Z * np.roll(np.roll(Z, dy, 1), dx, 2)).mean(0)
        cn += c + np.roll(np.roll(c, -dy, 0), -dx, 1)
    return cn / 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--ds', type=int, default=2); ap.add_argument('--pad', type=int, default=64)
    ap.add_argument('--crop', type=int, nargs=4, default=None, metavar=('Y0', 'Y1', 'X0', 'X1'))
    ap.add_argument('--chunk', type=int, default=500)
    a = ap.parse_args()
    sandbox_shims()
    from scipy.ndimage import gaussian_filter
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    src = open_session(a.session); T, H, W, ds = src['T'], src['H'], src['W'], a.ds
    print(f"source {src['kind']} T={T} {H}x{W} fps={src['fps']:.3f}", flush=True)
    L = min(200, T); starts = sorted(set([0, max(0, T // 2 - L // 2), max(0, T - L)]))
    samp = np.concatenate([read_frames(src, s, s + L) for s in starts])
    meanfull = samp.mean(0); dark = float(np.percentile(meanfull, 0.1))
    b = samp[:, :H // 2 * 2, :W // 2 * 2].reshape(len(samp), H // 2, 2, W // 2, 2).mean((2, 4)); del samp
    hp = gaussian_filter(b, (0, 0.75, 0.75)) - gaussian_filter(b, (0, 4, 4)); del b
    hp -= hp.mean(0); hp /= hp.std(0) + 1e-6
    cn = local_corr(hp); del hp
    mb = gaussian_filter(meanfull[:H // 2 * 2:2, :W // 2 * 2:2], 4)
    lens = mb > np.percentile(mb, 30)
    if a.crop:
        y0, y1, x0, x1 = a.crop
    else:
        act = (cn > np.percentile(cn[lens], 99.5)) & lens
        m = gaussian_filter(act.astype(np.float32), 2.5) > 0.05
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min() * 2 - a.pad, ys.max() * 2 + 2 + a.pad, xs.min() * 2 - a.pad, xs.max() * 2 + 2 + a.pad
    q = 2 * ds   # keep crop a multiple of 2*ds so downsampled dims and video dims stay even
    y0, x0 = max(0, int(y0)), max(0, int(x0))
    y1, x1 = min(H, y0 + (int(y1) - y0) // q * q), min(W, x0 + (int(x1) - x0) // q * q)
    y1, x1 = y0 + (y1 - y0) // q * q, x0 + (x1 - x0) // q * q
    crop = (y0, y1, x0, x1); dims = ((y1 - y0) // ds, (x1 - x0) // ds)
    print(f'crop y {y0}-{y1} x {x0}-{x1} -> ds{ds} dims {dims}; dark offset {dark:.1f}', flush=True)
    import tifffile
    tif = os.path.join(a.out, 'movie_ds.tif'); fmean = np.zeros(T, np.float32)

    def frame_iter():   # one 3-D series written page by page (keeps memory flat for long sessions)
        for s in range(0, T, a.chunk):
            fr = read_frames(src, s, s + a.chunk, crop)
            if ds > 1:
                fr = fr.reshape(len(fr), dims[0], ds, dims[1], ds).mean((2, 4))
            fmean[s:s + len(fr)] = fr.mean((1, 2))
            for f in fr.astype(np.float32):
                yield f
    tifffile.imwrite(tif, frame_iter(), shape=(T, dims[0], dims[1]), dtype='float32', bigtiff=True)
    np.save(os.path.join(a.out, 'frame_mean.npy'), fmean)
    # frame times + IMU
    t_frames = np.arange(T) / src['fps']; imu_ok = False; time_base = 'nominal fps'
    import pandas as pd
    ft = src['extras'].get('frame_times')
    if ft:
        d = pd.read_csv(ft)
        if 't_s' in d and len(d) == T:
            t_abs = d['t_s'].values; t_frames = t_abs - t_abs[0]; time_base = 'ONIX clock / nominal 250 MHz (t_s)'
            # t_s divides ONIX ticks by the nominal 250 MHz; the real ONIX clock was measured ~1838 ppm slower
            # (t_s ~6.6 s short per hour). harp_time (MiniscopeGUI >= 2026-11-09) is real time: prefer it.
            if 'harp_time' in d and d['harp_time'].notna().all() and T > 1:
                h = d['harp_time'].values.astype(np.float64)
                if np.all(np.diff(h) > 0):
                    t_frames = h - h[0]; src['fps'] = float((T - 1) / t_frames[-1]); time_base = 'Harp (harp_time column)'
            # IMU stays aligned on t_s: frames and IMU share the same ONIX clock, so the ratio error cancels
            imu = src['extras'].get('imu')
            if imu:
                di = pd.read_csv(imu)
                if {'t_s', 'acc_x', 'acc_y', 'acc_z'} <= set(di.columns):
                    if 'bad' in di:
                        di = di[di['bad'] == 0]
                    acc = np.linalg.norm(di[['acc_x', 'acc_y', 'acc_z']].values, axis=1)
                    np.save(os.path.join(a.out, 'imu_acc.npy'), np.interp(t_abs, di['t_s'].values, acc).astype(np.float32))
                    imu_ok = True
    np.save(os.path.join(a.out, 'frame_t.npy'), t_frames)
    sess = dict(source=src, crop=crop, ds=ds, dims=dims, dark=dark, fps=src['fps'], T=T, tif=tif, has_imu=imu_ok,
                time_base=time_base, out=os.path.abspath(a.out))
    print(f"time base: {time_base}; fps {src['fps']:.4f}; duration {t_frames[-1]:.2f} s", flush=True)
    save_json(sess, os.path.join(a.out, 'session.json'))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [1, 1, 1.6]})
    ax[0].imshow(meanfull, cmap='gray'); ax[0].set_title('mean frame (sensor)')
    ax[1].imshow(cn, cmap='gray', vmin=np.percentile(cn, 1), vmax=np.percentile(cn, 99.8), extent=(0, W // 2 * 2, H // 2 * 2, 0))
    ax[1].set_title('local correlation (high-passed)')
    for x_ in ax[:2]:
        x_.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='yellow', lw=1.5)); x_.axis('off')
    ax[2].plot(t_frames, fmean, lw=.5); ax[2].set_xlabel('time (s)'); ax[2].set_ylabel('crop mean (counts)')
    if imu_ok:
        a2 = ax[2].twinx(); a2.plot(t_frames, np.load(os.path.join(a.out, 'imu_acc.npy')), lw=.3, color='tab:orange', alpha=.6)
        a2.set_ylabel('IMU |acc|', color='tab:orange')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'qc0_session.png'), dpi=80)
    print(f'wrote {tif} ({os.path.getsize(tif) / 2**20:.0f} MB) imu={imu_ok} in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
