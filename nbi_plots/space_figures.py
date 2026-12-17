"""위치를 쓰는 그림: escape response panel, 3D 궤적. 카메라 프레임 값은 _beh_preprocessed.pkl (없으면 csv) 에서 읽는다."""
import glob
import os
import pickle

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from pipeline_utils import BEH_SUBDIR
from mpl_toolkits.mplot3d import Axes3D                      # noqa: F401  (projection='3d')
from mpl_toolkits.mplot3d import proj3d as _proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import gaussian_filter

from .draw import *
from .draw import _sd
from .settings import *

ESC_PRE_S, ESC_POST_S = 0.1, 6.0     # onset 앞 / 뒤 (s) — 궤적 · 시계열을 자르는 창
ESC_PLOT_POST_S = 4.0                # 시계열 x 축 끝 (s)
ESC_LIKELI_THR  = 0.6                # head (nose · R_ear · L_ear) DLC likelihood 기준
ESC_SMOOTH_N    = 15                 # 속도 · cos(goal angle) 이동 평균 (카메라 프레임)
ESC_SPLIT       = 'remove'           # 'remove' → shelter 제거 전 / 후도 따로 | {'shelterO': (1, 5), 'shelterX': (6, 6)} → threat 번호 범위 (1부터, 끝 포함) | None → 전체만
ESC_ARROW_STRIDE, ESC_ARROW_DENSITY = 1, 1   # 화살표 간격 (프레임) / 밀도 (0–1)
ESC_ARROW_CM    = 5.0                # 화살표 길이 (cm)
ESC_ARROW_W_MV, ESC_ARROW_W_HD = 0.003, 0.003
ESC_C_TRACE, ESC_C_HEAD, ESC_C_SHELTER, ESC_C_SEM = '#A9A9A9', '#2F9BFF', '#A2D9F8', '#A2D9F8'
ESC_QKW = dict(pivot='tail', scale=1.0, scale_units='xy', angles='xy', headwidth=10, headlength=10, headaxislength=3)


def _interp_nan(x):
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.all() or not bad.any():
        return x
    i = np.arange(x.size)
    x[bad] = np.interp(i[bad], i[~bad], x[~bad])
    return x


def _movavg(x, w):
    return np.convolve(x, np.ones(w) / w, mode='same') if w and w > 1 else np.asarray(x, float)


def _nearest(t, x):
    """시각 x 에 가장 가까운 프레임 번호."""
    i = int(np.searchsorted(t, float(x)))
    if i <= 0:
        return 0
    if i >= len(t):
        return len(t) - 1
    return i if (t[i] - x) < (x - t[i - 1]) else i - 1


def load_cam_track(sess):
    """4_Behavior_preprocessing 의 카메라 프레임 값 → cm 좌표 (arena 중심 = 0, 위 = +y). 세션 dict 에 캐시."""
    if '_cam' in sess:
        return sess['_cam']
    bdir, sid = os.path.join(sess['path'], BEH_SUBDIR), sess['session_id']
    pk = os.path.join(bdir, f'{sid}_beh_preprocessed.pkl')
    if not os.path.isfile(pk):
        hits = sorted(glob.glob(os.path.join(bdir, '*_beh_preprocessed.pkl')))
        pk = hits[0] if hits else None
    hxy = None
    if pk:
        with open(pk, 'rb') as f:
            B = pickle.load(f)
        be, g, roi, dlc = B['beh'], B['geom'], B.get('roi') or {}, B.get('dlc')
        t, x, y, dist, spd = be['t'], be['x'], be['y'], be['dist_cm'], be['speed']
        parts = ('nose', 'R_ear', 'L_ear')
        if dlc is not None and len(dlc) == len(t) and all(f'{p}_x' in dlc.columns for p in parts):
            P = {p: [dlc[f'{p}_{a}'].to_numpy(float) if f'{p}_{a}' in dlc.columns else np.ones(len(dlc))
                     for a in ('x', 'y', 'p')] for p in parts}
            n_ok = P['nose'][2] >= ESC_LIKELI_THR
            ears = (P['R_ear'][2] >= ESC_LIKELI_THR) & (P['L_ear'][2] >= ESC_LIKELI_THR)
            hx, hy = np.full(len(t), np.nan), np.full(len(t), np.nan)
            a = n_ok & ears                                   # nose + 양 귀 평균
            hx[a] = (P['nose'][0][a] + P['R_ear'][0][a] + P['L_ear'][0][a]) / 3
            hy[a] = (P['nose'][1][a] + P['R_ear'][1][a] + P['L_ear'][1][a]) / 3
            a = ~n_ok & ears                                  # 코가 안 보이면 양 귀 평균
            hx[a] = (P['R_ear'][0][a] + P['L_ear'][0][a]) / 2
            hy[a] = (P['R_ear'][1][a] + P['L_ear'][1][a]) / 2
            hxy = (hx, hy)
        else:
            print(f'  ⚠ {sid}: pkl 에 nose / R_ear / L_ear 가 없음 (또는 프레임 수 다름) → head direction 없이')
        src = os.path.basename(pk)
    else:
        if not sess['files'].get('beh'):
            raise FileNotFoundError(f'{sid}: _beh_preprocessed.pkl / .csv 없음')
        d = pd.read_csv(sess['files']['beh'], encoding='utf-8-sig',
                        usecols=['time_s', 'x', 'y', 'dist_shelter_cm', 'speed_cm_s'])
        t, x, y = d['time_s'].to_numpy(float), d['x'].to_numpy(float), d['y'].to_numpy(float)
        dist, spd = d['dist_shelter_cm'].to_numpy(float), d['speed_cm_s'].to_numpy(float)
        roi = sess['beh_params'].get('roi') or {}
        g = dict(px_per_cm=roi['px_per_cm'], arena_cx=roi['arena_center'][0], arena_cy=roi['arena_center'][1],
                 arena_radius_px=roi.get('arena_radius'), shelter_cx=roi['shelter_center'][0],
                 shelter_cy=roi['shelter_center'][1],
                 shelter_poly_px=np.array(roi['shelter_points'], float) if 'shelter_points' in roi else None)
        src = os.path.basename(sess['files']['beh']) + ' (pkl 없음 → head direction 없이)'
    ppc, acx, acy = float(g['px_per_cm']), float(g['arena_cx']), float(g['arena_cy'])
    to_cm = lambda X, Y: np.c_[(np.asarray(X, float) - acx) / ppc, -(np.asarray(Y, float) - acy) / ppc]
    ar_px = g.get('arena_radius_px') or roi.get('arena_radius')
    body = to_cm(x, y)
    head = None
    if hxy is not None:
        hx, hy = hxy
        if ar_px:                                             # arena 밖 head 좌표 제거 후 보간
            out = np.hypot(hx - acx, hy - acy) > float(ar_px) * 1.05
            hx[out], hy[out] = np.nan, np.nan
        head = to_cm(_interp_nan(hx), _interp_nan(hy))
    poly = g.get('shelter_poly_px')
    poly = None if poly is None else np.asarray(poly, float)
    t = np.asarray(t, float)
    cam = dict(t=t, fps=1.0 / float(np.median(np.diff(t))), body_cm=body, head_cm=head,
               shelter_cm=to_cm(g['shelter_cx'], g['shelter_cy'])[0],
               shelter_poly_cm=None if poly is None else to_cm(poly[:, 0], poly[:, 1]),
               arena_r_cm=float(ar_px) / ppc if ar_px else float(np.nanmax(np.hypot(body[:, 0], body[:, 1]))),
               lm_cm=[dict(xy_cm=to_cm(*roi[k])[0], r_cm=float(roi[k.replace('center', 'radius')]) / ppc)
                      for k in ('landmark1_center', 'landmark2_center')
                      if k in roi and k.replace('center', 'radius') in roi],
               shelter_r_cm=beh_setting(sess, 'shelter_r', 8.0),
               dist=np.asarray(dist, float), speed=np.asarray(spd, float), src=src)
    sess['_cam'] = cam
    return cam


def escape_trials(sess, cam):
    """onset 마다 궤적 프레임 구간 · 정규화 거리 · 속도 · cos(goal angle) (공통 시간축 grid 로 보간)."""
    se = stim_events(sess)
    if se is None:
        return None
    t, fps = cam['t'], cam['fps']
    pre, post = int(round(ESC_PRE_S * fps)), int(round(ESC_POST_S * fps))
    grid = np.linspace(-ESC_PRE_S, ESC_POST_S, pre + post)
    spd_sm = _movavg(np.nan_to_num(cam['speed']), ESC_SMOOTH_N)
    cos_sm = None
    if cam['head_cm'] is not None:
        sv = cam['shelter_cm'][None, :] - cam['body_cm']
        hv = cam['head_cm'] - cam['body_cm']
        sm, hm = np.hypot(sv[:, 0], sv[:, 1]), np.hypot(hv[:, 0], hv[:, 1])
        with np.errstate(invalid='ignore', divide='ignore'):
            cosg = np.where((sm > 0) & (hm > 0), np.sum(sv * hv, axis=1) / (sm * hm), np.nan)
        cos_sm = _movavg(np.nan_to_num(cosg), ESC_SMOOTH_N)
    rows = []
    for i, t_on in enumerate(se[0]):
        if t_on - ESC_PRE_S < t[0] or t_on + ESC_POST_S > t[-1]:
            continue                                         # 창이 녹화 밖
        tq = t_on + grid
        d0 = float(np.interp(t_on, t, cam['dist']))
        d0 = d0 if d0 > 1e-6 else 1.0
        rows.append(dict(num=i + 1, t_on=float(t_on),
                         traj=(_nearest(t, t_on), _nearest(t, t_on - ESC_PRE_S), _nearest(t, t_on + ESC_POST_S) + 1),
                         norm_dist=np.clip(np.interp(tq, t, cam['dist']) / d0, 0, 1.5),
                         speed=np.interp(tq, t, spd_sm),
                         cos=np.interp(tq, t, cos_sm) if cos_sm is not None else np.full(grid.size, np.nan)))
    return dict(rows=rows, grid=grid, name=se[2])


def escape_groups(sess, rows):
    """→ [(파일 tag, 제목, trial 목록)]. ESC_SPLIT 에 따라 전체 + Shelter O / X."""
    out = [('all', 'all', rows)]
    if ESC_SPLIT == 'remove':
        rm = np.asarray(sess['evts']['shelter_rm'], float)
        if len(rm):
            out += [('shelterO', 'Shelter O (before removal)', [r for r in rows if r['t_on'] < rm.min()]),
                    ('shelterX', 'Shelter X (after removal)', [r for r in rows if r['t_on'] >= rm.min()])]
    elif isinstance(ESC_SPLIT, dict):
        for key, (a, b) in ESC_SPLIT.items():
            out.append((key, f'{key} (#{a}–{b})', [r for r in rows if a <= r['num'] <= b]))
    return [x for x in out if x[2]]


def _in_shelter(cam, xy):
    """xy (N×2, cm) 가 shelter 안인지 — polygon (없으면 중심 shelter_r 이내)."""
    if cam['shelter_poly_cm'] is not None:
        return MplPath(cam['shelter_poly_cm']).contains_points(xy)
    return np.hypot(xy[:, 0] - cam['shelter_cm'][0], xy[:, 1] - cam['shelter_cm'][1]) < cam['shelter_r_cm']


def _dist_to_poly(pts, poly):
    """점들 → shelter polygon 경계까지 최소 거리 (안쪽 = 0)."""
    px, py = pts[:, 0], pts[:, 1]
    d = np.full(len(px), np.inf)
    for i in range(len(poly)):
        A, B = poly[i], poly[(i + 1) % len(poly)]
        AB = B - A
        L2 = float(AB @ AB)
        u = np.zeros(len(px)) if L2 < 1e-12 else np.clip(((px - A[0]) * AB[0] + (py - A[1]) * AB[1]) / L2, 0, 1)
        d = np.minimum(d, np.hypot(px - (A[0] + u * AB[0]), py - (A[1] + u * AB[1])))
    d[MplPath(poly).contains_points(pts)] = 0.0
    return d


def _norm_trace(cam, s, e):
    """정규화 궤적: shelter 방향이 +y 가 되게 회전, x = 옆 이탈 / d0, y = shelter 경계 (polygon 없으면 중심) 거리 / d0."""
    seg, sh, poly = cam['body_cm'][s:e], cam['shelter_cm'], cam['shelter_poly_cm']
    if len(seg) < 2:
        return None, None
    rel0 = seg[0] - sh
    d0c = float(np.hypot(*rel0))
    if d0c < 1e-6:
        return None, None
    th = np.pi / 2 - np.arctan2(rel0[1], rel0[0])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rot = (seg - sh) @ R.T
    if poly is None:
        return rot[:, 0] / d0c, rot[:, 1] / d0c
    dd = _dist_to_poly(seg, poly)
    return (None, None) if dd[0] < 1e-6 else (rot[:, 0] / dd[0], dd / dd[0])


def _ts_mean_sem(ax, data, grid, ylabel):
    A = np.vstack(data)
    with np.errstate(all='ignore'):
        mu = np.nanmean(A, 0)
        se = _sd(A) / np.sqrt(np.maximum(np.sum(np.isfinite(A), 0), 1))
    ax.fill_between(grid, mu - se, mu + se, color=ESC_C_SEM, alpha=0.4)
    ax.plot(grid, mu, color=ESC_C_HEAD, lw=1.5)
    ax.axvline(0, color='black', ls='--', lw=1)
    ax.set_ylabel(ylabel, fontsize=16, labelpad=4)
    ax.set_xlim(-ESC_PRE_S, ESC_PLOT_POST_S)
    ax.tick_params(axis='both', labelsize=13)


def plot_escape_panel(cam, rows, grid, title, ev_name):
    body, head, sh, poly = cam['body_cm'], cam['head_cm'], cam['shelter_cm'], cam['shelter_poly_cm']
    ar, fps = cam['arena_r_cm'], cam['fps']
    fig = plt.figure(figsize=(13, 6))
    fig.patch.set_facecolor('white')
    gs = gridspec.GridSpec(3, 3, figure=fig, width_ratios=[2, 1.2, 0.9], hspace=0.45, wspace=0.55)
    ax1, ax2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
    ax3, ax4, ax5 = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2]), fig.add_subplot(gs[2, 2])

    # ── ax1: arena 위에서 본 궤적 ──
    ax1.set_aspect('equal'); ax1.axis('off')
    th = np.linspace(0, 2 * np.pi, 400)
    ax1.plot(np.cos(th) * ar, np.sin(th) * ar, lw=1.5, color='black', zorder=0)
    for lm in cam['lm_cm']:
        ax1.add_patch(plt.Circle(lm['xy_cm'], lm['r_cm'], facecolor='gray', alpha=0.4, edgecolor='dimgray',
                                 linewidth=1.5, zorder=2))
    for r in rows:
        _, s, e = r['traj']
        tx, ty = body[s:e, 0], body[s:e, 1]
        ins = np.where(_in_shelter(cam, np.column_stack([tx, ty])))[0]
        stop = ins[0] if len(ins) else len(tx)                # shelter 에 들어가는 순간까지
        tx, ty = tx[:stop], ty[:stop]
        if not len(tx):
            continue
        ax1.plot(tx, ty, color=ESC_C_TRACE, lw=1.5, alpha=0.5, zorder=3)
        dx, dy = np.diff(tx, prepend=tx[0]), np.diff(ty, prepend=ty[0])
        nrm = np.hypot(dx, dy); ok = nrm > 1e-6
        dx[ok] /= nrm[ok]; dy[ok] /= nrm[ok]; dx[~ok] = 0; dy[~ok] = 0
        all_s = np.arange(0, len(tx), max(1, int(ESC_ARROW_STRIDE)))
        idx = all_s[np.round(np.linspace(0, len(all_s) - 1, max(1, int(len(all_s) * ESC_ARROW_DENSITY)))).astype(int)]
        ax1.quiver(tx[idx], ty[idx], dx[idx] * ESC_ARROW_CM, dy[idx] * ESC_ARROW_CM, color=ESC_C_TRACE,
                   width=ESC_ARROW_W_MV, alpha=0.6, zorder=3, **ESC_QKW)
        if head is not None:
            u, v = head[s:e, 0][:stop][idx] - tx[idx], head[s:e, 1][:stop][idx] - ty[idx]
            nrm = np.hypot(u, v); ok = nrm > 1e-6
            u[ok] /= nrm[ok]; v[ok] /= nrm[ok]; u[~ok] = 0; v[~ok] = 0
            ax1.quiver(tx[idx], ty[idx], u * ESC_ARROW_CM, v * ESC_ARROW_CM, color=ESC_C_HEAD,
                       width=ESC_ARROW_W_HD, alpha=0.8, zorder=4, **ESC_QKW)
    if poly is not None:
        ax1.add_patch(mpatches.Polygon(poly, closed=True, facecolor=ESC_C_SHELTER, alpha=0.9, edgecolor='#2C5F8A',
                                       linewidth=1.5, zorder=6))
        s_c = poly.mean(axis=0)
    else:
        ax1.add_patch(mpatches.Ellipse(xy=sh, width=cam['shelter_r_cm'] * 3, height=cam['shelter_r_cm'] * 1.2,
                                       facecolor=ESC_C_SHELTER, alpha=0.9, edgecolor='none', zorder=6))
        s_c = sh
    ax1.text(s_c[0], s_c[1], 'S', fontsize=12, fontweight='bold', color='#2C5F8A', ha='center', va='center', zorder=7)
    ax1.set_xlim(-ar * 1.2, ar * 1.2); ax1.set_ylim(-ar * 1.2, ar * 1.2)
    bx1, by_ = ar * 1.05, -ar * 1.05                          # 10 cm 스케일
    ax1.plot([bx1 - 10, bx1], [by_, by_], color='black', lw=2, solid_capstyle='butt', zorder=8)
    ax1.text(bx1 - 5, by_ - ar * 0.04, '10 cm', ha='center', va='top', fontsize=9, zorder=8)
    lg = [Line2D([0], [0], color=ESC_C_TRACE, lw=2.5, label='Movement direction')]
    if head is not None:
        lg.insert(0, Line2D([0], [0], color=ESC_C_HEAD, lw=2.5, label='Head direction'))
    ax1.legend(handles=lg, loc='upper left', fontsize=16, bbox_to_anchor=(0.0, -0.02), bbox_transform=ax1.transAxes)

    # ── ax2: 정규화 궤적 ──
    for r in rows:
        _, s, e = r['traj']
        xn, yn = _norm_trace(cam, s, e)
        if xn is None:
            continue
        ins = np.where(_in_shelter(cam, body[s:e]))[0]
        stop = ins[0] if len(ins) else len(xn)
        xn, yn = xn[:stop], yn[:stop]
        if not len(xn):
            continue
        ax2.plot(xn, yn, color=ESC_C_HEAD, alpha=0.7, lw=1.8, zorder=3)
        nb = min(int(fps * 0.25), len(xn) - 1)
        if nb > 0:                                            # 끝에 화살촉
            u, v = xn[-1] - xn[-(nb + 1)], yn[-1] - yn[-(nb + 1)]
            nrm = np.hypot(u, v)
            if nrm > 1e-6:
                u, v = u / nrm, v / nrm
                ax2.annotate('', xy=(xn[-1], yn[-1]), xytext=(xn[-1] - u * 0.02, yn[-1] - v * 0.02),
                             arrowprops=dict(arrowstyle='-|>, head_width=0.25, head_length=0.7', mutation_scale=16,
                                             lw=0, color=ESC_C_HEAD, facecolor=ESC_C_HEAD), zorder=5)
    ax2.scatter([0], [0], s=400, color=ESC_C_SHELTER, edgecolors='#2C5F8A', alpha=0.9, zorder=6)
    ax2.text(0, 0, 'S', fontsize=12, fontweight='bold', color='#2C5F8A', ha='center', va='center', zorder=7)
    ax2.set_ylim(1.05, -0.15); ax2.set_xlim(-0.6, 0.6)
    ax2.set_ylabel('Normalized distance to shelter', fontsize=20, labelpad=8)
    ax2.set_xticks([])
    ax2.tick_params(axis='y', labelsize=13)
    for sp in ('top', 'right', 'bottom'):
        ax2.spines[sp].set_visible(False)

    # ── ax3–5: 시계열 mean ± SEM ──
    _ts_mean_sem(ax3, [r['speed'] for r in rows], grid, 'Speed\n(cm/s)')
    _ts_mean_sem(ax4, [r['norm_dist'] for r in rows], grid, 'Norm. distance\nto shelter')
    _ts_mean_sem(ax5, [r['cos'] for r in rows], grid, 'cos\n(goal angle)')
    ax4.set_ylim(0, 1.05); ax5.set_ylim(-0.2, 1.1)
    ax3.set_xticklabels([]); ax4.set_xticklabels([])
    ax5.set_xlabel(f'Time from\n{ev_name.lower()} onset (s)', fontsize=16)
    fig.suptitle(f'{title}  n={len(rows)} trials', fontsize=15, y=1.01)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.12)
    return fig


ESC3D_BIN_CM, ESC3D_SMOOTH = 3.0, 1.5    # 점유 bin (cm) / gaussian sigma (bin)
ESC3D_SCATTER_STEP = 20                  # 회색 점 간격 (프레임)
ESC3D_Z_MAX        = 3000                # 위 패널 z 높이
ESC3D_BOX_TOP, ESC3D_BOX_BOT = (1, 1, 0.22), (1, 1, 0.25)
ESC3D_ELEV, ESC3D_AZIM = 25, 35


def plot_trajectory_3d(cam, rows, title):
    body, sh, poly, ar, fps = cam['body_cm'], cam['shelter_cm'], cam['shelter_poly_cm'], cam['arena_r_cm'], cam['fps']
    rot = np.pi / 2 - np.arctan2(sh[1], sh[0])                # shelter → +y
    cr, sr = np.cos(rot), np.sin(rot)
    rotate = lambda X, Y: (cr * X - sr * Y, sr * X + cr * Y)
    bxr, byr = rotate(body[:, 0], body[:, 1])
    sxr, syr = rotate(sh[0], sh[1])
    if poly is not None:
        pxr, pyr = rotate(poly[:, 0], poly[:, 1])
        sh_path = MplPath(np.column_stack([pxr, pyr]))
    window = int(ESC_PRE_S * fps) + int(ESC_POST_S * fps)
    n_fr = len(bxr)
    z_scale = ESC3D_Z_MAX / (len(rows) * window) if rows and window else 1
    th = np.linspace(0, 2 * np.pi, 300)
    tick_r = int(ar // 10) * 10

    fig = plt.figure(figsize=(6, 9))
    fig.patch.set_facecolor('white')
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.1, 1], hspace=0.05)
    # ── 위: 3D 궤적 ──
    a3 = fig.add_subplot(gs[0], projection='3d')
    i_sc = np.arange(0, n_fr, ESC3D_SCATTER_STEP)
    a3.scatter(bxr[i_sc], byr[i_sc], i_sc / n_fr * ESC3D_Z_MAX, c='lightgray', s=0.5, alpha=0.25, depthshade=False)
    a3.plot(np.cos(th) * ar, np.sin(th) * ar, np.zeros(300), 'k-', lw=1.0, alpha=0.5)
    if poly is not None:
        walls = [[(pxr[i], pyr[i], 0), (pxr[(i + 1) % len(pxr)], pyr[(i + 1) % len(pxr)], 0),
                  (pxr[(i + 1) % len(pxr)], pyr[(i + 1) % len(pxr)], ESC3D_Z_MAX), (pxr[i], pyr[i], ESC3D_Z_MAX)]
                 for i in range(len(pxr))]
        a3.add_collection3d(Poly3DCollection(walls, alpha=0.15, facecolor='lightblue', edgecolor='#2C5F8A',
                                             linewidth=0.8))
    else:
        T_C, Z_C = np.meshgrid(np.linspace(0, 2 * np.pi, 40), [0, ESC3D_Z_MAX])
        rr = cam['shelter_r_cm']
        a3.plot_surface(sxr + rr * np.cos(T_C), syr + rr * np.sin(T_C), Z_C, alpha=0.12, color='lightblue',
                        linewidth=0, antialiased=False)
    for ti, r in enumerate(rows):
        _, s, e = r['traj']
        tx, ty = bxr[s:e], byr[s:e]
        tz = np.arange(len(tx)) * z_scale + ti * window * z_scale
        if poly is not None:
            ins = np.where(sh_path.contains_points(np.column_stack([tx, ty])))[0]
        else:
            ins = np.where(np.hypot(tx - sxr, ty - syr) < cam['shelter_r_cm'])[0]
        stop = ins[0] if len(ins) else len(tx)
        a3.plot(tx[:stop], ty[:stop], tz[:stop], color=ESC_C_HEAD, lw=1.2, alpha=0.85)
    a3.set_xlim(-ar, ar); a3.set_ylim(-ar, ar); a3.set_zlim(0, ESC3D_Z_MAX)
    a3.set_xticks([-tick_r, 0, tick_r]); a3.set_yticks([-tick_r, 0, tick_r])
    a3.set_zticks([ESC3D_Z_MAX / 3, ESC3D_Z_MAX * 2 / 3, ESC3D_Z_MAX])
    a3.tick_params(labelsize=11, pad=0)
    a3.set_box_aspect(ESC3D_BOX_TOP)
    a3.view_init(elev=ESC3D_ELEV, azim=ESC3D_AZIM)
    a3.zaxis._axinfo['juggled'] = (1, 2, 0)
    scx, scy = (float(np.mean(pxr)), float(np.mean(pyr))) if poly is not None else (float(sxr), float(syr))
    x2d, y2d, _ = _proj3d.proj_transform(scx, scy, 0, a3.get_proj())
    a3.annotate('Shelter', xy=(x2d, y2d), xycoords='data', xytext=(0.92, 0.38), textcoords='axes fraction',
                fontsize=10, fontweight='bold', color='#1A3A5C', ha='left', va='center', annotation_clip=False,
                arrowprops=dict(arrowstyle='-', color='#1A3A5C', lw=1.0, shrinkA=3, shrinkB=5))
    a3.add_artist(Line2D([0.04, 0.18], [-0.06, -0.06], transform=a3.transAxes, lw=2.5, color='black', clip_on=False))
    a3.text2D(0.11, -0.09, '10 cm', transform=a3.transAxes, ha='center', va='top', fontsize=10, clip_on=False)

    # ── 아래: 점유 확률 3D 막대 ──
    a2 = fig.add_subplot(gs[1], projection='3d')
    bins = np.arange(-ar, ar + ESC3D_BIN_CM, ESC3D_BIN_CM)
    ok = np.isfinite(bxr) & np.isfinite(byr)
    H, xe, ye = np.histogram2d(bxr[ok], byr[ok], bins=[bins, bins])
    H = H.T.astype(float)
    XX, YY = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2)
    outside = XX ** 2 + YY ** 2 > ar ** 2
    Hs = gaussian_filter(H, sigma=ESC3D_SMOOTH)
    Hs[outside] = 0
    Hp = Hs / Hs.sum() * 100 if Hs.sum() > 0 else Hs
    Hplot = Hp.copy()
    Hplot[(~outside) & (Hplot < 0.001)] = 0.001
    pmax = float(Hp.max()) if Hp.size else 1.0
    v = ~outside
    norm = mpl.colors.Normalize(vmin=0, vmax=pmax if pmax > 0 else 1)
    a2.bar3d(XX[v] - ESC3D_BIN_CM / 2, YY[v] - ESC3D_BIN_CM / 2, np.zeros(v.sum()), ESC3D_BIN_CM, ESC3D_BIN_CM,
             Hplot[v], color=mpl.cm.viridis(norm(Hplot[v])), alpha=0.9, shade=True, zsort='average')
    a2.set_xlim(-ar, ar); a2.set_ylim(-ar, ar); a2.set_zlim(0, max(10, int(pmax) + 1))
    a2.set_xticks([-tick_r, 0, tick_r]); a2.set_yticks([-tick_r, 0, tick_r]); a2.set_zticks([5, 10])
    a2.tick_params(labelsize=11, pad=0)
    a2.set_box_aspect(ESC3D_BOX_BOT)
    a2.view_init(elev=ESC3D_ELEV, azim=ESC3D_AZIM)
    a2.zaxis._axinfo['juggled'] = (1, 2, 0)
    sm_ = mpl.cm.ScalarMappable(cmap='viridis', norm=norm)
    sm_.set_array([])
    cb = plt.colorbar(sm_, ax=a2, fraction=0.055, pad=0.12, shrink=0.45)
    cb.set_label('Probability (%)', fontsize=8)
    cb.set_ticks(sorted({0, 5, 10, int(pmax)} & set(range(0, int(pmax) + 1))) or [0])
    cb.ax.tick_params(labelsize=9)
    fig.suptitle(f'{title}  |  Trajectory & Occupancy  (n={len(rows)})', fontsize=11, y=1.01)
    return fig
