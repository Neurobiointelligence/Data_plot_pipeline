"""Shared helpers for the miniscope-cnmfe pipeline scripts (session I/O, CaImAn bootstrap, small utils)."""
import os, sys, json, glob, re, tempfile
import numpy as np


def load_json(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(obj, p):
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


def sandbox_shims():
    """Compatibility shims; harmless outside the sandbox. Call before importing matplotlib/caiman."""
    import pathlib, inspect
    # py3.10 + sandbox: an os.mkdir hook stored as a plain function on pathlib's accessor gets bound as a method
    acc = getattr(pathlib, '_NormalAccessor', None)
    if acc is not None and inspect.isfunction(acc.__dict__.get('mkdir')):
        acc.mkdir = staticmethod(acc.__dict__['mkdir'])
    # pims 0.6 imports numpy.lib.arraypad, which moved in numpy 2
    try:
        import numpy.lib._arraypad_impl as _ap
        sys.modules.setdefault('numpy.lib.arraypad', _ap)
    except ImportError:
        pass


def caiman_bootstrap(pkg_dir=None):
    """Import CaImAn from an extracted site-packages dir (see fetch_caiman_pkg.py) with sandbox shims.
    pkg_dir: directory that CONTAINS the 'caiman' package; default env CAIMAN_PKG_DIR."""
    for k, v in dict(MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CAIMAN_RELEASE='1', KERAS_BACKEND='torch').items():
        os.environ.setdefault(k, v)
    pkg_dir = pkg_dir or os.environ.get('CAIMAN_PKG_DIR')
    if pkg_dir and os.path.isdir(pkg_dir) and pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    # Scratch memmaps go in the OS temp dir, not the analysis --out folder: they're multi-GB,
    # fully re-creatable from movie_ds.tif, and were previously left mixed in with real results.
    # Override with MSCOPE_CAIMAN_CACHE (or pre-set CAIMAN_DATA) to pick a different location.
    default_cache = os.environ.get('MSCOPE_CAIMAN_CACHE') or os.path.join(tempfile.gettempdir(), 'miniscope-cnmfe-caiman')
    os.environ.setdefault('CAIMAN_DATA', default_cache)
    os.makedirs(os.path.join(os.environ['CAIMAN_DATA'], 'temp'), exist_ok=True)
    sandbox_shims()
    import caiman
    return caiman


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(s))]


def _fps_from_ucla_meta(path, default):
    try:
        v = load_json(path).get('frameRate', default)
        return float(re.findall(r'[\d.]+', str(v))[0])
    except Exception:
        return float(default)


def open_session(session_dir):
    """Describe the calcium movie in a session folder.
    Supports: MiniscopeGUI/ONIX (*frames*.raw + metadata.json), UCLA DAQ (*.avi, numbered), tif stacks."""
    session_dir = os.path.abspath(session_dir)
    md_path = os.path.join(session_dir, 'metadata.json')
    extras = {}
    for k in ('imu', 'frame_times', 'events', 'sync_digital', 'sync_harp'):
        hits = glob.glob(os.path.join(session_dir, f'{k}_*.csv'))
        extras[k] = hits[0] if hits else None
    if os.path.exists(md_path):
        md = load_json(md_path)
        rec = md.get('recording', {})
        frames = [f for f in glob.glob(os.path.join(session_dir, '*frames*.raw')) if 'dff' not in os.path.basename(f).lower()]
        if frames and 'frame_width' in rec:
            H, W = int(rec['frame_height']), int(rec['frame_width'])
            bpf = int(rec.get('bytes_per_frame', H * W * 2))
            dtype = '<u2' if bpf == H * W * 2 else '<u1'
            T = os.path.getsize(frames[0]) // bpf
            fps = float(md.get('stats', {}).get('mean_fps') or md.get('camera', {}).get('fps_setting', 30))
            return dict(kind='raw', paths=[frames[0]], counts=[T], T=T, H=H, W=W, dtype=dtype, fps=fps,
                        extras=extras, metadata=md_path, session_dir=session_dir)
    avis = sorted(glob.glob(os.path.join(session_dir, '*.avi')), key=natural_key)
    if avis:
        import cv2
        counts = []
        for p in avis:
            cap = cv2.VideoCapture(p); counts.append(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            H, W = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
        mdj = os.path.join(session_dir, 'metaData.json')
        if os.path.exists(mdj):
            fps = _fps_from_ucla_meta(mdj, fps)
        return dict(kind='avi', paths=avis, counts=counts, T=int(sum(counts)), H=H, W=W, dtype='uint8', fps=float(fps),
                    extras=extras, metadata=mdj if os.path.exists(mdj) else None, session_dir=session_dir)
    tifs = sorted(glob.glob(os.path.join(session_dir, '*.tif')) + glob.glob(os.path.join(session_dir, '*.tiff')), key=natural_key)
    if tifs:
        import tifffile
        counts = []
        for p in tifs:
            with tifffile.TiffFile(p) as tf:
                counts.append(len(tf.pages)); H, W = tf.pages[0].shape[-2:]; dt = str(tf.pages[0].dtype)
        return dict(kind='tif', paths=tifs, counts=counts, T=int(sum(counts)), H=int(H), W=int(W), dtype=dt, fps=30.0,
                    extras=extras, metadata=None, session_dir=session_dir)
    raise FileNotFoundError(f'No *frames*.raw+metadata.json, *.avi or *.tif movie found in {session_dir}')


def read_frames(src, start, stop, crop=None):
    """Frames [start, stop) as float32 (n, h, w); crop = (y0, y1, x0, x1) in sensor pixels."""
    start, stop = max(0, int(start)), min(src['T'], int(stop))
    y0, y1, x0, x1 = crop if crop is not None else (0, src['H'], 0, src['W'])
    if src['kind'] == 'raw':
        mm = np.memmap(src['paths'][0], dtype=src['dtype'], mode='r').reshape(-1, src['H'], src['W'])
        return np.asarray(mm[start:stop, y0:y1, x0:x1], dtype=np.float32)
    out = []
    offs = np.cumsum([0] + list(src['counts']))
    for fi, p in enumerate(src['paths']):
        a, b = max(start, offs[fi]), min(stop, offs[fi + 1])
        if a >= b:
            continue
        if src['kind'] == 'avi':
            import cv2
            cap = cv2.VideoCapture(p); cap.set(cv2.CAP_PROP_POS_FRAMES, int(a - offs[fi]))
            for _ in range(int(b - a)):
                ok, fr = cap.read()
                if not ok:
                    break
                out.append((fr[..., 0] if fr.ndim == 3 else fr)[y0:y1, x0:x1].astype(np.float32))
            cap.release()
        else:
            import tifffile
            arr = tifffile.imread(p, key=range(int(a - offs[fi]), int(b - offs[fi])))
            arr = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
            out.extend(arr[:, y0:y1, x0:x1].astype(np.float32))
    return np.stack(out) if out else np.zeros((0, y1 - y0, x1 - x0), np.float32)


def running_baseline(x, fps, win_s=30.0, q=10, bin_n=10):
    """Running q-th percentile baseline of a 1-D trace (computed on bin_n-frame means, interpolated back)."""
    from scipy.ndimage import percentile_filter
    x = np.asarray(x, dtype=np.float64)
    n = len(x) // bin_n * bin_n
    if n < bin_n * 3:
        return np.full(len(x), np.percentile(x, q))
    xb = x[:n].reshape(-1, bin_n).mean(1)
    size = max(3, int(round(win_s * fps / bin_n)))
    b = percentile_filter(xb, q, size=size, mode='nearest')
    return np.interp(np.arange(len(x)), np.arange(len(b)) * bin_n + (bin_n - 1) / 2, b)


def robust_sd_neg(x):
    """SD estimated from the samples below the median (robust to positive calcium transients)."""
    m = np.median(x); d = x[x < m] - m
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else float(np.std(x))


def script_dir():
    return os.path.dirname(os.path.abspath(__file__))
