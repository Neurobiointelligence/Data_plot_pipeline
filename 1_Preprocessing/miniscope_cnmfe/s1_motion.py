"""Step 1 - NoRMCorre motion correction (rigid default, --pw-rigid for large/non-uniform motion),
motion-event flagging, C-order memmap for CNMF-E, shift QC figure.

Usage: python s1_motion.py --out <outdir> [--pw-rigid] [--max-shift 5] [--gsig-filt 3] [--event-thr 2.0]
  --event-thr: |rigid shift - median| in FULL-RES pixels above which frames are flagged as motion events
"""
import argparse, os, sys, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mscope_common import load_json, save_json, caiman_bootstrap
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--pw-rigid', action='store_true')
    ap.add_argument('--max-shift', type=int, default=5, help='max shift in downsampled px')
    ap.add_argument('--gsig-filt', type=int, default=3); ap.add_argument('--event-thr', type=float, default=2.0)
    a = ap.parse_args()
    t0 = time.time()
    cm = caiman_bootstrap()
    from caiman.source_extraction.cnmf import params
    from caiman.motion_correction import MotionCorrect
    from scipy.ndimage import binary_dilation, uniform_filter1d, median_filter
    S = load_json(os.path.join(a.out, 'session.json')); fps, ds = S['fps'], S['ds']
    for f in glob.glob(os.path.join(a.out, 'memmap_*.mmap')):
        os.remove(f)
    opts = params.CNMFParams(params_dict=dict(
        fnames=[S['tif']], fr=fps, pw_rigid=a.pw_rigid, max_shifts=(a.max_shift, a.max_shift),
        gSig_filt=(a.gsig_filt, a.gsig_filt), strides=(48, 48), overlaps=(24, 24), max_deviation_rigid=3,
        border_nan='copy'))
    mc = MotionCorrect(S['tif'], dview=None, **opts.get_group('motion'))
    mc.motion_correct(save_movie=True)
    sh = np.array(mc.shifts_rig, dtype=np.float32) if len(getattr(mc, 'shifts_rig', [])) else None
    if a.pw_rigid:
        xe, ye = np.array(mc.x_shifts_els), np.array(mc.y_shifts_els)
        if sh is None or len(sh) != len(xe):
            sh = np.c_[ye.mean(1), xe.mean(1)].astype(np.float32)
        np.save(os.path.join(a.out, 'shifts_pw_maxdev.npy'), np.hypot(ye - ye.mean(1, keepdims=True), xe - xe.mean(1, keepdims=True)).max(1))
    np.save(os.path.join(a.out, 'shifts_rig.npy'), sh)
    # 0.2-s running median removes single-frame estimation spikes before thresholding
    k_med = max(3, int(round(0.2 * fps)) | 1)
    shm = median_filter(sh, size=(k_med, 1), mode='nearest')
    mag = np.hypot(*(shm - np.median(shm, 0)).T) * ds                # full-res px
    ev = binary_dilation(mag > a.event_thr, iterations=max(1, int(round(0.5 * fps))))
    np.save(os.path.join(a.out, 'motion_events.npy'), ev)
    lab = np.diff(np.r_[0, ev.astype(int), 0]); on, off = np.nonzero(lab == 1)[0], np.nonzero(lab == -1)[0]
    intervals = [[round(s / fps, 2), round(e / fps, 2)] for s, e in zip(on, off)]
    bord = int(np.ceil(np.max(np.abs(sh)))) if a.pw_rigid is False else int(np.ceil(np.max(np.abs(sh)) + 3))
    fname_new = cm.save_memmap(mc.mmap_file, base_name=os.path.join(a.out, 'memmap_'), order='C', border_to_0=bord)
    for f in mc.mmap_file:
        try:
            os.remove(f)
        except OSError:
            pass
    stats = {nm: dict(min_fullres=float(sh[:, d].min() * ds), max_fullres=float(sh[:, d].max() * ds),
                      lag1_autocorr=float(np.corrcoef(sh[:-1, d], sh[1:, d])[0, 1]),
                      sd_1s_fullres=float(uniform_filter1d(sh[:, d], max(1, int(fps))).std() * ds))
             for d, nm in enumerate(['y', 'x'])}
    out = dict(memmap=fname_new, border=bord, pw_rigid=a.pw_rigid, event_thr_fullres_px=a.event_thr,
               motion_event_frames=int(ev.sum()), motion_event_intervals_s=intervals, shift_stats=stats)
    save_json(out, os.path.join(a.out, 'step1.json'))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    t = np.load(os.path.join(a.out, 'frame_t.npy'))
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(t, sh[:, 0] * ds, lw=.4, label='y'); ax.plot(t, sh[:, 1] * ds, lw=.4, label='x')
    for s_, e_ in intervals:
        ax.axvspan(s_, e_, color='0.8', zorder=0)
    ax.set_xlabel('time (s)'); ax.set_ylabel('rigid shift (full-res px)'); ax.legend(frameon=False)
    ax.set_title(f'NoRMCorre shifts; grey = motion events (>{a.event_thr} px), {len(intervals)} intervals', loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'qc1_motion.png'), dpi=80)
    print(f'motion done {time.time() - t0:.0f} s; events {len(intervals)} intervals ({int(ev.sum())} frames); memmap {os.path.basename(fname_new)}', flush=True)


if __name__ == '__main__':
    main()
