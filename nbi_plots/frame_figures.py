"""영상 프레임 한 장을 배경으로 쓰는 그림.

프레임은 전처리 결과에 없으므로 **원본 세션 폴더의 영상**에서 한 장을 골라 `Analysis/plots/` 에 저장해 두고,
그 뒤로는 저장된 png 만 쓴다 (`pick_frame` → `trajectory_on_frame`).
좌표는 전처리 결과 (`_beh_preprocessed.pkl`) 의 px 좌표를 그대로 쓰므로 영상에 바로 겹쳐진다.
"""
import glob
import json
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pipeline_utils as U
from matplotlib.collections import LineCollection

from .settings import *

# ── 영상 · 로그 찾는 곳 (세션 폴더 기준, 먼저 맞는 것) ──────────────────
VIDEO_GLOBS = ('behavior-videos/*topcamera.avi', 'behavior-videos/*topcamera.mp4',
               'behavior/*topcamera.avi', 'behavior-videos/*.avi')
LOG_GLOBS   = ('behavior/*topcamera_log.csv', '*topcamera_log.csv')

PREVIEW_W   = 900          # 고르는 창의 미리보기 폭 (px)
PICK_STEP_S = 0.1          # 슬라이더 한 칸 (s)
MARK_R      = 7            # 미리보기에 그리는 몸 중심 표시 반지름 (px)

# ── 궤적 그림 ───────────────────────────────────────────────────────────
TRAJ_CMAP     = 'viridis'
TRAJ_LW       = 2.0
TRAJ_SPEED_MAX = 40.0      # 색 상한 (cm/s). None = 자동
TRAJ_WIN      = (-1.0, 10.0)   # threat onset 기준 궤적 구간 (s)
TRAJ_MAX_PANEL = 8         # 한 장에 그리는 threat 수
TRAJ_DIM      = 0.45       # 배경 프레임을 이만큼 밝게 깔기 (0 = 원본, 1 = 흰색)
TRAJ_SCALE_CM = 10         # 눈금자 길이 (cm)


# ── 읽기 ────────────────────────────────────────────────────────────────
def _pkl(sess):
    hits = sorted(glob.glob(os.path.join(sess['path'], U.BEH_SUBDIR, '*_beh_preprocessed.pkl')))
    if not hits:
        raise FileNotFoundError(f"{sess['session_id']}: _beh_preprocessed.pkl 이 없습니다 (behavior 전처리를 먼저 돌리세요)")
    with open(hits[0], 'rb') as f:
        return pickle.load(f)


def load_px(sess):
    """px 좌표 · 속도 · 프레임 번호 · ROI (전처리 결과 그대로)."""
    B = _pkl(sess)
    b, g = B['beh'], B['geom']
    return dict(t=np.asarray(b['t'], float), x=np.asarray(b['x'], float), y=np.asarray(b['y'], float),
                speed=np.asarray(b['speed'], float), frame_id=np.asarray(b['frame_id'], np.int64),
                fps=float(b['fps']), px_per_cm=float(g['px_per_cm']),
                arena_c=(float(g['arena_cx']), float(g['arena_cy'])), arena_r=float(g['arena_radius_px']),
                shelter_poly=np.asarray(g['shelter_poly_px'], float),
                shelter_c=(float(g['shelter_cx']), float(g['shelter_cy'])),
                events=B['events'], sess_start=float(B.get('sess_start') or 0.0))


def _find(sess, globs, what):
    for p in globs:
        hits = sorted(h for h in glob.glob(os.path.join(sess['path'], p)) if 'labeled' not in os.path.basename(h))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{sess['session_id']}: {what} 을 찾지 못했습니다 (찾은 곳: " +
                            ', '.join(globs) + '). 원본 세션 폴더가 있어야 프레임을 고를 수 있습니다')


def frame_index(sess, track):
    """세션 시각 → 영상 프레임 번호. 카메라 로그의 줄 번호가 곧 영상 프레임 번호."""
    log = _find(sess, LOG_GLOBS, '카메라 로그 (*_topcamera_log.csv)')
    ids = pd.read_csv(log, header=None, usecols=[0]).iloc[:, 0].to_numpy(np.int64)
    pos = {int(v): i for i, v in enumerate(ids)}
    idx = np.array([pos.get(int(f), -1) for f in track['frame_id']], int)
    if (idx < 0).all():
        raise ValueError(f"{sess['session_id']}: 카메라 로그와 전처리 결과의 프레임 번호가 맞지 않습니다")
    return idx, log


def bg_files(sess):
    d = U.out_dir_of(sess['path'], os.path.join('Analysis', PLOT_SUBDIR))
    base = os.path.join(d, f"{sess['session_id']}_bg_frame")
    return base + '.png', base + '.json'


def read_frame(cap, vidx):
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(vidx))
    ok, fr = cap.read()
    if not ok:
        return None
    return fr[:, :, ::-1].copy()      # BGR → RGB


def event_windows(track):
    """고를 수 있는 구간 목록 [(이름, 시작 s, 끝 s)]. 자극 길이는 이벤트 표의 on/off 를 그대로 쓴다."""
    ev, t = track['events'], track['t']
    out = [('세션 전체', float(t[0]), float(t[-1]))]
    for name, on_k, off_k in (('threat', 'threat_on', 'threat_off'), ('opto', 'opto_on', 'opto_off')):
        on, off = np.asarray(ev.get(on_k, []), float), np.asarray(ev.get(off_k, []), float)
        for i, a in enumerate(on):
            b = off[i] if i < len(off) and np.isfinite(off[i]) else a + 10.0
            out.append((f'{name} {i + 1}', float(a), float(b)))
    for i, a in enumerate(np.asarray(ev.get('shelter_rm', []), float)):
        out.append((f'shelter remove {i + 1}', float(a) - 2.0, float(a) + 10.0))
    return out


def save_frame(sess, t_s, img, info):
    png, js = bg_files(sess)
    plt.imsave(png, img)
    with open(js, 'w', encoding='utf-8') as f:
        json.dump(dict(info, time_s=round(float(t_s), 3), session_id=sess['session_id']), f, ensure_ascii=False, indent=1)
    print(f'  saved: {png}  (t = {t_s:.2f} s, {info.get("event", "")})')
    return png


def pick_frame(sessions, at=None, event=None, show=True):
    """배경으로 쓸 영상 프레임을 고른다.

    at    = 세션 시각 (s) 을 주면 창 없이 그 프레임을 저장
    event = 'threat 2' 처럼 구간 이름을 주면 그 구간 가운데 프레임을 저장
    둘 다 없으면 작은 창이 떠서 이벤트와 프레임을 고를 수 있다 (threat 이면 그 threat 이 울리는 동안만).
    """
    import cv2
    out = []
    for sess in (sessions if isinstance(sessions, (list, tuple)) else [sessions]):
        track = load_px(sess)
        vid = _find(sess, VIDEO_GLOBS, '영상 (behavior-videos/*topcamera.avi)')
        idx, _ = frame_index(sess, track)
        cap = cv2.VideoCapture(vid)
        try:
            wins = event_windows(track)
            if at is not None or event is not None:
                if event is not None:
                    w = next((w for w in wins if w[0] == event), None)
                    if w is None:
                        raise ValueError(f'{event} 구간이 없습니다. 있는 구간: ' + ', '.join(w[0] for w in wins))
                    t_s = 0.5 * (w[1] + w[2])
                    name = w[0]
                else:
                    t_s, name = float(at), 'at'
                i = int(np.argmin(np.abs(track['t'] - t_s)))
                img = read_frame(cap, idx[i])
                if img is None:
                    raise ValueError(f'{t_s:.2f} s 프레임을 읽지 못했습니다')
                out.append(save_frame(sess, track['t'][i], img,
                                      dict(event=name, frame_id=int(track['frame_id'][i]),
                                           video_index=int(idx[i]), video=os.path.basename(vid))))
            else:
                out.append(_pick_gui(sess, track, idx, cap, wins, vid))
        finally:
            cap.release()
    return out


def _pick_gui(sess, track, idx, cap, wins, vid):
    """프레임 고르는 작은 창 (왼쪽 = 구간, 아래 = 슬라이더)."""
    import tkinter as tk
    from PIL import Image, ImageDraw, ImageTk

    state = dict(win=wins[1] if len(wins) > 1 else wins[0], t=None, saved=None, photo=None)
    root = tk.Tk()
    root.title(f"{sess['session_id']} — 배경으로 쓸 프레임 고르기")
    left = tk.Frame(root)
    left.pack(side='left', fill='y', padx=6, pady=6)
    tk.Label(left, text='구간', font=('', 10, 'bold')).pack(anchor='w')
    lb = tk.Listbox(left, width=22, height=18, exportselection=False)
    for w in wins:
        lb.insert('end', f'{w[0]}   ({w[1]:.0f}–{w[2]:.0f} s)')
    lb.selection_set(1 if len(wins) > 1 else 0)
    lb.pack(fill='y', expand=True)
    right = tk.Frame(root)
    right.pack(side='left', padx=6, pady=6)
    canvas = tk.Label(right)
    canvas.pack()
    info = tk.Label(right, text='', font=('', 10))
    info.pack(pady=2)
    sld = tk.Scale(right, from_=0, to=100, orient='horizontal', length=PREVIEW_W, showvalue=False)
    sld.pack(fill='x')
    btns = tk.Frame(right)
    btns.pack(pady=4)

    def draw(_=None):
        a, b = state['win'][1], state['win'][2]
        n = max(int(round((b - a) / PICK_STEP_S)), 1)
        sld.configure(to=n)
        t_s = a + (b - a) * (sld.get() / n)
        i = int(np.argmin(np.abs(track['t'] - t_s)))
        img = read_frame(cap, idx[i])
        if img is None:
            info.configure(text=f'{t_s:.2f} s — 프레임을 읽지 못했습니다')
            return
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        p = [tuple(q) for q in track['shelter_poly']]
        d.line(p + p[:1], fill=(80, 140, 255), width=2)
        x, y = track['x'][i], track['y'][i]
        if np.isfinite(x):
            d.ellipse([x - MARK_R, y - MARK_R, x + MARK_R, y + MARK_R], outline=(255, 60, 60), width=2)
        sc = PREVIEW_W / im.width
        im = im.resize((PREVIEW_W, int(im.height * sc)))
        state['photo'] = ImageTk.PhotoImage(im)
        canvas.configure(image=state['photo'])
        state['t'], state['i'] = float(track['t'][i]), i
        info.configure(text=f"t = {state['t']:.2f} s   ({state['win'][0]} 안에서 {state['t'] - a:+.2f} s)   "
                            f'· 파랑 = shelter, 빨강 = 몸 중심')

    def on_list(_=None):
        sel = lb.curselection()
        if sel:
            state['win'] = wins[sel[0]]
            sld.set(0)
            draw()

    def on_save():
        state['saved'] = save_frame(sess, state['t'], read_frame(cap, idx[state['i']]),
                                    dict(event=state['win'][0], frame_id=int(track['frame_id'][state['i']]),
                                         video_index=int(idx[state['i']]), video=os.path.basename(vid)))
        root.destroy()

    lb.bind('<<ListboxSelect>>', on_list)
    sld.configure(command=draw)
    tk.Button(btns, text='이 프레임 저장', width=16, command=on_save).pack(side='left', padx=4)
    tk.Button(btns, text='건너뛰기', width=10, command=root.destroy).pack(side='left', padx=4)
    draw()
    root.mainloop()
    if state['saved'] is None:
        print(f"  [{sess['session_id']}] 프레임을 고르지 않았습니다")
    return state['saved']


# ── 궤적 그림 ───────────────────────────────────────────────────────────
def _bg(sess):
    png, js = bg_files(sess)
    if not os.path.exists(png):
        return None, None
    meta = json.load(open(js, encoding='utf-8')) if os.path.exists(js) else {}
    return plt.imread(png), meta


def _draw_bg(ax, img, track):
    ax.imshow(img, zorder=0)
    ax.imshow(np.ones(img.shape[:2]), cmap='gray', vmin=0, vmax=1, alpha=TRAJ_DIM, zorder=1)
    p = np.vstack([track['shelter_poly'], track['shelter_poly'][:1]])
    ax.plot(p[:, 0], p[:, 1], color=SHELTER_C, lw=1.6, zorder=4)
    ax.add_patch(plt.Circle(track['arena_c'], track['arena_r'], fill=False, color='#cccccc', lw=1.0, zorder=3))
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _traj(ax, track, m, vmax):
    """속도로 색을 입힌 궤적."""
    x, y, v = track['x'][m], track['y'][m], track['speed'][m]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, v = x[ok], y[ok], v[ok]
    if len(x) < 2:
        return None
    seg = np.stack([np.column_stack([x[:-1], y[:-1]]), np.column_stack([x[1:], y[1:]])], axis=1)
    lc = LineCollection(seg, cmap=TRAJ_CMAP, norm=plt.Normalize(0, vmax), zorder=5)
    lc.set_array(np.nanmean([v[:-1], v[1:]], 0))
    lc.set_linewidth(TRAJ_LW)
    ax.add_collection(lc)
    ax.plot(x[0], y[0], 'o', color='white', mec='#222222', ms=6, zorder=6)      # 시작
    ax.plot(x[-1], y[-1], 's', color='#222222', ms=5, zorder=6)                 # 끝
    return lc


def _scale_bar(ax, track, img):
    n = TRAJ_SCALE_CM * track['px_per_cm']
    x0, y0 = img.shape[1] * 0.05, img.shape[0] * 0.95
    ax.plot([x0, x0 + n], [y0, y0], color='#111111', lw=2.5, zorder=7)
    ax.text(x0 + n / 2, y0 - 6, f'{TRAJ_SCALE_CM} cm', ha='center', va='bottom', fontsize=8, zorder=7)


def trajectory_on_frame(sess, win=None, max_panel=None):
    """고른 영상 프레임 위에 궤적을 속도 색으로 겹쳐 그린다 (세션 전체 + threat 마다)."""
    img, meta = _bg(sess)
    if img is None:
        print(f"  [{sess['session_id']}] 배경 프레임이 없습니다 — 먼저 npl.pick_frame(sessions) 로 한 장 고르세요")
        return
    track = load_px(sess)
    win = win or TRAJ_WIN
    vmax = TRAJ_SPEED_MAX or float(np.nanpercentile(track['speed'], 99))
    t = track['t']

    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    _draw_bg(ax, img, track)
    lc = _traj(ax, track, np.ones(len(t), bool), vmax)
    _scale_bar(ax, track, img)
    if lc is not None:
        cb = fig.colorbar(lc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label('속도 (cm/s)')
    ax.set_title(f"{sess['session_id']}   세션 전체 궤적   (배경: {meta.get('event', '')} {meta.get('time_s', '')} s)", fontsize=10)
    yield 'trajectory_frame_session', fig

    on = np.asarray(track['events'].get('threat_on', []), float)
    if not len(on):
        return
    on = on[:max_panel or TRAJ_MAX_PANEL]
    n = len(on)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.7 * rows), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.axis('off')
            continue
        _draw_bg(ax, img, track)
        m = (t >= on[k] + win[0]) & (t <= on[k] + win[1])
        lc = _traj(ax, track, m, vmax)
        ax.set_title(f'threat {k + 1}   ({win[0]:+g} ~ {win[1]:+g} s)', fontsize=9)
    _scale_bar(axes[0][0], track, img)
    if lc is not None:
        cb = fig.colorbar(lc, ax=axes, fraction=0.025, pad=0.01)
        cb.set_label('속도 (cm/s)')
    fig.suptitle(f"{sess['session_id']}   threat 마다 도피 궤적", fontsize=11)
    yield 'trajectory_frame_threat', fig
