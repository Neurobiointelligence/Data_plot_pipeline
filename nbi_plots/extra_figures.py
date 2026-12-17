"""다른 파이프라인에는 있었지만 이 저장소에 없던 그림들. 모두 전처리 산출물만 읽는다."""
import glob
import os

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pipeline_utils as U
from scipy import stats
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks

from . import space_figures
from .draw import (CMAP_BEH, SIG_UNIT, _sd, event_aligned, mean_sem, sig_of, stim_events)
from .settings import *

# ── trial progression (경험에 따른 변화) ────────────────────────────────
TP_STATES   = ('spont_entry_all', 'threat_onset')   # 이 state 마다 한 장
TP_PRE_S, TP_POST_S = 2.0, 4.0     # 보여주는 창 (s)
TP_N_GROUP  = 3                    # trial 을 몇 덩어리로 나눠 평균낼지 (이른 trial 진함 → 늦은 trial 연함)
TP_MIN      = 3                    # trial 이 이보다 적으면 생략
TP_HEAT     = (-3.0, 3.0)          # 히트맵 색 범위 (z 일 때)

# ── trial 상세 패널 ─────────────────────────────────────────────────────
TD_STATES   = ('threat_onset',)
TD_PRE_S, TD_POST_S = 2.0, 4.0
TD_PER_PAGE = 6                    # 한 장에 trial 몇 개
TD_MAX      = 24                   # state 당 최대 trial 수 (넘으면 고르게 표집, threat 은 전부)

# ── trial 쌓아 그리기 (EEG 식) ──────────────────────────────────────────
TS_STATES   = ('spont_entry_all', 'threat_onset')
TS_PRE_S, TS_POST_S = 5.0, 10.0
TS_GAP      = 0.10                 # 이웃 trace 사이 여백 (trial 진폭 대비)
TS_AVG_GAP  = 0.35                 # 평균 trace 와 첫 trial 사이 여백
TS_INCH     = 0.42                 # trial 한 칸 높이 (inch)
TS_MAX_H    = 40.0                 # 그림 최대 높이 (inch)
TS_SCALE_S  = 1.0                  # 가로 scale bar 길이 (s)

# ── FIP 보정 단계 ───────────────────────────────────────────────────────
FC_ZOOM_S   = 60.0                 # 확대 구간 길이 (s). None 이면 전체만
FC_MAX_PTS  = 6000                 # 표시용 점 수 (값은 그대로, 그리기만 솎음)
FC_ISO_C, FC_FIT_C = '#7f7f7f', '#111111'

# ── opto 전후 행동 ──────────────────────────────────────────────────────
OP_PRE_S, OP_POST_S = 2.0, 10.0    # 자극 전 · 자극 끝 뒤 (s)
OP_HZ       = 50.0                 # 공통 시간축 (Hz)
OP_LIGHT_C  = '#cfe6f5'
OP_TRACE_C  = '#1f4f85'

# ── 위치별 지도 ─────────────────────────────────────────────────────────
PM_BIN_CM   = 2.5                  # 칸 크기 (cm)
PM_SIGMA    = 1.2                  # 스무딩 (칸)
PM_MIN_FR   = 30                   # 칸마다 이보다 적은 프레임은 비움

# ── transient (신호 피크) ───────────────────────────────────────────────
TR_MIN_SD, TR_PROM_SD, TR_GAP_S = 2.0, 1.5, 0.5   # robust SD 단위 높이 · 튀어나온 정도 · 최소 간격
TR_N_RING   = 8                    # 거리 고리 수 (shelter 안은 따로)
TR_MIN_S    = 20.0                 # 고리마다 최소 체류 시간 (s)

# ── 여러 마리 entry / exit 풀링 ─────────────────────────────────────────
PL_WIN      = 2.0                  # 정렬 창 ±(s)
PL_BINS     = [(-2, -1), (-1, 0), (0, 1), (1, 2)]   # 1 s bin
PL_STATES   = ('learning_entry', 'learning_exit', 'spont_entry', 'spont_exit',
               'threat_onset', 'threat_entry', 'threat_end', 'threat_exit')
PL_TEST     = 'friedman'           # 'friedman' (비모수) | 'rm_anova' (pingouin 있으면)
PL_COLORS   = dict(dist='#2b2b2b', dist_fill='#8f8f8f', speed='#2a9fd6', shelter='#c9d6ee', onset='#555555')


def sig_key(sess, k, mode):
    """trial 배열 이름: mode = 'dff' → dF/F (%), 'zscore' → trial z (settings ZTRIAL 창)."""
    return f'dff_{k}' if mode == 'dff' else f'ztrial_{k}'


def trial_mat(sess, key, state, pre_s, post_s):
    """state 의 (trial × 시간) 배열과 시간축. 창은 저장 창 (SAVE_PRE_S ~ SAVE_POST_S) 안에서 자른다."""
    tr, g = sess['trials'], sess['grid']
    rows = (tr['state'].to_numpy(str) == state)
    w = (g >= -pre_s - 1e-9) & (g < post_s - 1e-9)
    return np.asarray(sess['arr'][key], float)[rows][:, w], g[w]


def state_events(sess, state):
    """state 의 이벤트 시각 (trial 표 순서 그대로)."""
    tr = sess['trials']
    return tr.loc[tr['state'].to_numpy(str) == state, 'event_s'].to_numpy(float)


def shade_ramp(base, n, dark=0.45, light=0.75):
    """이른 trial 진함 → 늦은 trial 연함 (K04 §A-3b 와 같은 규칙)."""
    c = np.array(mcolors.to_rgb(base))
    out = []
    for f in np.linspace(0.0, 1.0, max(n, 1)):
        if f <= 0.5:
            out.append(tuple(np.clip(c * (1 - (0.5 - f) / 0.5 * dark), 0, 1)))
        else:
            w = (f - 0.5) / 0.5
            out.append(tuple(np.clip(c * (1 - w * light) + w * light, 0, 1)))
    return out


def in_shelter_signal(sess):
    """FIP 시간축에서 shelter 안이면 1, 밖이면 0."""
    t = sess['fip_t']
    v = np.zeros(len(t))
    for a, b in zip(sess['beh']['shelter_on'], sess['beh']['shelter_off']):
        v[(t >= a) & (t <= b)] = 1.0
    return v


def _spines(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def _bouts(mask, min_len=2):
    m = np.asarray(mask, bool)
    d = np.diff(m.astype(np.int8))
    s = list(np.where(d == 1)[0] + 1)
    e = list(np.where(d == -1)[0] + 1)
    if m.size and m[0]:
        s = [0] + s
    if m.size and m[-1]:
        e = e + [m.size]
    return [(a, b) for a, b in zip(s, e) if b - a >= min_len]


def threat_dur(sess):
    """threat 길이의 중앙값 (s). threat 이 없으면 None."""
    on, off = np.asarray(sess['evts']['threat_on'], float), np.asarray(sess['evts']['threat_off'], float)
    d = off[:len(on)] - on[:len(off)]
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if len(d) else None


# ══ 1. trial progression — 경험에 따라 반응이 어떻게 변하는가 ═══════════
def plot_progression(sess, state, k, mode, n_group):
    """왼쪽 = trial 전부 겹쳐 그리기 (색 = 순서), 가운데 = trial 마다 한 줄, 오른쪽 = 초기 → 후기 평균."""
    M, g = trial_mat(sess, sig_key(sess, k, mode), state, TP_PRE_S, TP_POST_S)
    M = M[np.isfinite(M).any(1)]
    n = len(M)
    if n < TP_MIN:
        return None
    c = sess['channels'][k]
    tcols, gcols = shade_ramp(c['color'], n), shade_ramp(c['color'], n_group)
    unit = SIG_UNIT[mode]
    fig = plt.figure(figsize=(14.5, 3.4 + 0.95 * n_group))
    gs = gridspec.GridSpec(n_group, 3, figure=fig, width_ratios=[1.25, 1.0, 1.0], hspace=0.30, wspace=0.36)
    axA, axB = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])
    for i in range(n):
        axA.plot(g, M[i], color=tcols[i], lw=0.85, alpha=0.75, zorder=2)
    axA.plot(g, np.nanmean(M, 0), color='#111111', lw=2.5, zorder=n + 5, label=f'mean of {n} trials')
    axA.set_ylabel(f"{c['label']}   {unit}")
    axA.legend(fontsize=9, frameon=False, loc='upper right')
    axA.set_title('A. 모든 trial 겹쳐 그리기 (평균 아님)', fontsize=11.5, fontweight='bold', loc='left', pad=14)
    sm = plt.cm.ScalarMappable(cmap=mcolors.LinearSegmentedColormap.from_list('ord', [tcols[0], tcols[-1]]),
                               norm=mcolors.Normalize(vmin=1, vmax=n))
    cb = fig.colorbar(sm, ax=axA, fraction=0.028, pad=0.055)
    cb.set_label('trial 순서', fontsize=8.5, labelpad=2)
    cb.ax.tick_params(labelsize=7.5)
    v = TP_HEAT if mode == 'zscore' else (lambda q: (-q, q))(float(np.nanpercentile(np.abs(M), 98)) or 1.0)
    im = axB.imshow(M, aspect='auto', cmap='RdBu_r', vmin=v[0], vmax=v[1],
                    extent=[g[0], g[-1], n + 0.5, 0.5], interpolation='nearest')
    axB.set_ylabel('trial 번호 (시간 순)', labelpad=1)
    axB.set_title('B. trial 마다 한 줄', fontsize=11.5, fontweight='bold', loc='left', pad=14)
    cb2 = fig.colorbar(im, ax=axB, fraction=0.030, pad=0.02)
    cb2.set_label(unit, fontsize=8.5)
    cb2.ax.tick_params(labelsize=7.5)
    lo, hi = np.nanmin(M), np.nanmax(M)
    bounds = np.linspace(0, n, n_group + 1).astype(int)
    for gi in range(n_group):
        ax = fig.add_subplot(gs[gi, 2])
        a, b = bounds[gi], bounds[gi + 1]
        if b <= a:
            ax.axis('off')
            continue
        m, e = mean_sem(M[a:b])
        ax.plot(g, m, color=gcols[gi], lw=2.2)
        ax.fill_between(g, m - e, m + e, color=gcols[gi], alpha=0.26, lw=0)
        ax.axhline(0, color='#bbbbbb', lw=0.7, ls='--')
        ax.set_ylim(lo, hi)
        ax.set_ylabel(unit, fontsize=9)
        ax.set_title(f'trial {a + 1}–{b}', fontsize=9.5, color=gcols[gi], fontweight='bold', loc='right', pad=2)
        if gi == 0:
            ax.text(0.0, 1.18, 'C. 경험 구간별 평균 ± s.e.m. (진함 → 연함)', transform=ax.transAxes,
                    fontsize=11.5, fontweight='bold', ha='left', va='bottom')
        ax.set_xlabel(f'time from {STATE_TITLE.get(state, state)} (s)'.replace('\n', ' ')) if gi == n_group - 1 else ax.set_xticklabels([])
        ax.axvline(0, color=STD['onset'], ls='--', lw=1.2, zorder=8)
        ax.set_xlim(g[0], g[-1])
        _spines(ax)
    for ax in (axA, axB):
        ax.axvline(0, color=STD['onset'], ls='--', lw=1.4, zorder=8)
        ax.set_xlim(g[0], g[-1])
        ax.set_xlabel(f"time from {STATE_TITLE.get(state, state)} (s)".replace('\n', ' '))
    axA.set_ylim(lo, hi)
    _spines(axA)
    fig.suptitle(f"{sess['session_id']}   {c['label']}   {STATE_TITLE.get(state, state)}".replace('\n', ' ')
                 + f'   ({unit})', fontsize=12.5, y=1.06)
    return fig


def trial_progression(sess, mode, states=None, n_group=None):
    for st in (states or TP_STATES):
        for k in sess['channels']:
            fig = plot_progression(sess, st, k, mode, n_group or TP_N_GROUP)
            if fig is not None:
                yield f"progression_{st}_{sess['channels'][k]['short']}", fig


# ══ 2. trial 상세 패널 — trial 하나하나를 나란히 ════════════════════════
def trial_details(sess, mode, states=None, per_page=None, max_trials=None):
    per_page, max_trials = per_page or TD_PER_PAGE, max_trials or TD_MAX
    ins = in_shelter_signal(sess)
    dur = threat_dur(sess)
    for st in (states or TD_STATES):
        ev = state_events(sess, st)
        if not len(ev):
            continue
        idx = np.arange(len(ev))
        if not st.startswith('threat') and len(ev) > max_trials:
            idx = np.unique(np.linspace(0, len(ev) - 1, max_trials).astype(int))
        rows = [(sig_key(sess, k, mode), f"{c['label']}\n{SIG_UNIT[mode]}", c['color']) for k, c in sess['channels'].items()]
        rows += [('speed', 'speed (cm/s)', STD['speed']), ('dist', 'shelter 거리\n(cm)', STD['dist'])]
        data = {key: trial_mat(sess, key, st, TD_PRE_S, TD_POST_S) for key, _, _ in rows}
        g = list(data.values())[0][1]
        SH, _ = event_aligned(ins, sess['fip_t'], ev, TD_PRE_S, TD_POST_S, sess['fps_fip'])
        lims = {key: (np.nanmin(M), np.nanmax(M)) for key, (M, _) in data.items() if np.isfinite(M).any()}
        for page in range(int(np.ceil(len(idx) / per_page))):
            sel = idx[page * per_page:(page + 1) * per_page]
            if not len(sel):
                continue
            fig, axes = plt.subplots(len(rows), len(sel), squeeze=False, sharex=True,
                                     figsize=(2.7 * len(sel), 2.0 * len(rows)))
            for ci, j in enumerate(sel):
                for ri, (key, ylab, col) in enumerate(rows):
                    ax = axes[ri][ci]
                    M = data[key][0]
                    if st.startswith('threat') and st.endswith('onset') and dur:
                        ax.axvspan(0, min(dur, g[-1]), color=THREAT_C, alpha=0.14, lw=0, zorder=0)
                    for a0, b0 in _bouts(SH[j] > 0.5):
                        ax.axvspan(g[a0], g[min(b0, len(g) - 1)], color=SHELTER_C, alpha=0.35, lw=0, zorder=1)
                    if j < len(M):
                        ax.plot(g, M[j], color=col, lw=1.3, zorder=3)
                    ax.axvline(0, color=STD['onset'], ls='--', lw=1.2, zorder=4)
                    if key in lims:
                        ax.set_ylim(*lims[key])
                    ax.set_xlim(g[0], g[-1])
                    ax.set_ylabel(ylab, fontsize=9) if ci == 0 else ax.set_yticklabels([])
                    if ri == 0:
                        ax.set_title(f'#{j + 1}', fontsize=10, fontweight='bold')
                    if ri == len(rows) - 1:
                        ax.set_xlabel('time (s)', fontsize=9)
                    _spines(ax)
            fig.suptitle(f"{sess['session_id']}   {STATE_TITLE.get(st, st)} trial #{sel[0] + 1}–#{sel[-1] + 1}".replace('\n', ' ')
                         + '   ·   파랑 = shelter 안' + ('   빨강 = threat' if st.startswith('threat') else ''), fontsize=12, y=1.004)
            fig.tight_layout()
            yield f'trial_details_{st}_p{page + 1}', fig


# ══ 3. trial 쌓아 그리기 (EEG 식) ═══════════════════════════════════════
def trial_stack(sess, mode, states=None):
    """trial 을 위아래로 쌓고 맨 위에 평균 (필요하면 배율) · 눈금자 · threat trial 화살표."""
    for st in (states or TS_STATES):
        ev = state_events(sess, st)
        thr_on = np.asarray(sess['evts']['threat_on'], float)
        for k, c in sess['channels'].items():
            M, g = trial_mat(sess, sig_key(sess, k, mode), st, TS_PRE_S, TS_POST_S)
            ok = np.isfinite(M).any(1)
            M = M[ok]
            if len(M) < 2:
                continue
            ref = float(np.nanmedian(np.nanmax(M, 1) - np.nanmin(M, 1))) or 1.0
            gap = TS_GAP * ref
            pos, bottom = np.zeros(len(M)), None
            for i in range(len(M)):
                lo, hi = np.nanmin(M[i]), np.nanmax(M[i])
                pos[i] = 0.0 if bottom is None else bottom - gap - hi
                bottom = pos[i] + lo
            top = float(np.nanmax(pos + np.nanmax(M, 1)))
            mu, se = mean_sem(M)
            p2p = float(np.nanmax(mu + se) - np.nanmin(mu - se))
            kk = float(np.clip(ref / p2p, 1.0, 20.0)) if p2p > 1e-12 else 1.0
            avg_pos = top + TS_AVG_GAP * ref - float(np.nanmin(mu - se)) * kk
            h = float(np.clip((avg_pos + np.nanmax(mu + se) * kk - bottom) / ref * TS_INCH + 1.8, 4.0, TS_MAX_H))
            fig, ax = plt.subplots(figsize=(6.2, h))
            ax.axvline(0, color=STD['onset'], ls='--', lw=1.0, zorder=1)
            ax.fill_between(g, (mu - se) * kk + avg_pos, (mu + se) * kk + avg_pos, color=c['color'], alpha=0.25, lw=0, zorder=2)
            ax.plot(g, mu * kk + avg_pos, color=c['color'], lw=2.0, zorder=3)
            ax.text(g[0], avg_pos, 'Avg' + (f' ×{kk:.0f}' if kk > 1.5 else ''), fontsize=9, va='bottom', ha='left', fontweight='bold')
            for i in range(len(M)):
                ax.plot(g, M[i] + pos[i], color=c['color'], lw=0.7, zorder=2)
            for i, e in enumerate(ev[ok][:len(M)]):      # threat 직후 trial 에 화살표
                if len(thr_on) and np.any((thr_on <= e) & (e - thr_on <= THREAT_ENTRY_MAX_LAT if THREAT_ENTRY_MAX_LAT else True)):
                    ax.plot(g[0], pos[i], marker='>', color=THREAT_C, ms=6, clip_on=False, zorder=5)
            bar = round(ref / 3, 2) or 1.0              # 눈금자
            x0 = g[-1] - TS_SCALE_S
            y0 = bottom
            ax.plot([x0, x0 + TS_SCALE_S], [y0, y0], color='#333', lw=2, clip_on=False)
            ax.plot([x0, x0], [y0, y0 + bar], color='#333', lw=2, clip_on=False)
            ax.text(x0 + TS_SCALE_S / 2, y0 - 0.3 * gap, f'{TS_SCALE_S:g} s', ha='center', va='top', fontsize=8)
            ax.text(x0 - 0.1, y0 + bar / 2, f'{bar:g} {SIG_UNIT[mode]}', ha='right', va='center', fontsize=8)
            ax.set_yticks(pos[::max(1, len(M) // 25)])
            ax.set_yticklabels([str(i + 1) for i in range(0, len(M), max(1, len(M) // 25))], fontsize=7)
            ax.set_ylabel('trial 번호')
            ax.set_xlim(g[0], g[-1])
            ax.set_xlabel(f'time from {STATE_TITLE.get(st, st)} (s)'.replace('\n', ' '))
            for s in ('top', 'right', 'left'):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{sess['session_id']}  {c['label']}  n={len(M)}  ({SIG_UNIT[mode]})", fontsize=10)
            yield f"trial_stack_{st}_{c['short']}", fig


# ══ 4. FIP 보정 단계 ════════════════════════════════════════════════════
def _dec(t, y):
    if len(t) <= FC_MAX_PTS:
        return t, y
    s = int(np.ceil(len(t) / FC_MAX_PTS))
    return t[::s], y[::s]


def _raw_csv(sess, wl):
    """원본 세션 폴더의 fip/*_<파장>nm_raw.csv (없으면 None). 전처리 산출물에는 raw 가 없다."""
    p = sess.get('raw_path')
    if not p or not os.path.isdir(p):
        return None
    hits = sorted(glob.glob(os.path.join(p, 'fip', f'*{wl}_raw.csv')))
    if not hits:
        return None
    d = pd.read_csv(hits[0], header=None)
    t = pd.to_numeric(d[0], errors='coerce').to_numpy(float)
    v = pd.to_numeric(d[1], errors='coerce').to_numpy(float)
    t0 = float((sess['fip_params'].get('settings') or {}).get('session_start_s') or 0) or None
    if t0 is None:                        # 세션 시작 시각이 없으면 FIP 첫 시각에 맞춘다
        t = t - np.nanmin(t) + float(sess['fip_t'][0])
    else:
        t = t - t0
    ok = np.isfinite(t) & np.isfinite(v)
    return t[ok], v[ok]


def fip_correction(sess, t_window=None):
    """raw → low-pass → fitted reference → dF → dF/F → z 를 채널마다 한 열씩. 세션 전체와 확대 구간."""
    f = sess['files'].get('fip')
    if not f:
        return
    d = pd.read_csv(f, encoding='utf-8-sig')
    t = d['time_s'].to_numpy(float)
    wls = [c['wavelength'] for c in sess['channels'].values()]
    wins = [(None, 'full session')]
    if FC_ZOOM_S and t[-1] - t[0] > FC_ZOOM_S:
        mid = 0.5 * (t[0] + t[-1])
        wins.append(((mid - FC_ZOOM_S / 2, mid + FC_ZOOM_S / 2), f'{FC_ZOOM_S:g} s zoom'))
    for win, lab in ([(t_window, 'window')] if t_window else wins):
        t0, t1 = (t[0], t[-1]) if win is None else win
        m = (t >= t0) & (t <= t1)
        if m.sum() < 3:
            continue
        iso = d['415nm_lowpass'].to_numpy(float) if '415nm_lowpass' in d else np.full(len(t), np.nan)
        rows = []
        raws = {wl: _raw_csv(sess, wl) for wl in wls}
        iso_raw = _raw_csv(sess, '415nm')
        if iso_raw is not None and all(raws[wl] is not None for wl in wls):
            rows.append(('Raw', 'Raw\n(a.u.)', 'raw'))
        if not rows:
            print(f"  [{sess['session_id']}] 원본 fip/*_raw.csv 가 없어 Raw 행은 생략 (전처리 산출물에는 raw 가 없음)")
        rows += [('Low-pass', 'low-pass\n(a.u.)', 'lp'), ('Fitted reference', 'fitted ref.\n(a.u.)', 'fit'),
                 ('dF', 'dF\n(a.u.)', 'dF'), ('dF/F', 'dF/F\n(%)', 'dFF'), ('z-score (session)', 'z-score', 'z')]
        fig, axes = plt.subplots(len(rows), len(wls), figsize=(5.0 * len(wls), 1.35 * len(rows) + 0.8),
                                 sharex=True, squeeze=False, layout='constrained')
        for ri, (title, ylab, kind) in enumerate(rows):
            for ci, wl in enumerate(wls):
                ax = axes[ri][ci]
                col = next(c['color'] for c in sess['channels'].values() if c['wavelength'] == wl)
                if kind == 'raw':
                    for (tt, vv), c0, lb in ((iso_raw, FC_ISO_C, '415 nm'), (raws[wl], col, f'{wl}')):
                        mm = (tt >= t0) & (tt <= t1)
                        ax.plot(*_dec(tt[mm], vv[mm]), color=c0, lw=0.8, label=lb)
                elif kind == 'lp':
                    ax.plot(*_dec(t[m], iso[m]), color=FC_ISO_C, lw=0.9, label='415 nm')
                    ax.plot(*_dec(t[m], d[f'{wl}_lowpass'].to_numpy(float)[m]), color=col, lw=0.9, label=wl)
                elif kind == 'fit':
                    y, fit = d[f'{wl}_lowpass'].to_numpy(float), d[f'{wl}_fitted_iso'].to_numpy(float)
                    ax.plot(*_dec(t[m], y[m]), color=col, lw=0.9, label=f'{wl} low-pass')
                    ax.plot(*_dec(t[m], fit[m]), color=FC_FIT_C, lw=0.9, ls='--', label='fitted reference')
                    o = np.isfinite(y) & np.isfinite(fit)
                    r2 = 1 - np.sum((y[o] - fit[o]) ** 2) / np.sum((y[o] - y[o].mean()) ** 2) if o.sum() > 3 else np.nan
                    ax.text(0.015, 0.06, f'$R^2$ = {r2:.3f}', transform=ax.transAxes, fontsize=8, va='bottom',
                            bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5))
                else:
                    cname = {'dF': f'{wl}_dF', 'dFF': f'{wl}_dFF(%)', 'z': f'{wl}_z'}[kind]
                    y = d[cname].to_numpy(float) if cname in d else np.full(len(t), np.nan)
                    ax.plot(*_dec(t[m], y[m]), color=col, lw=0.9)
                    ax.axhline(0, color='#999999', lw=0.5, ls=':')
                if ri == 0:
                    ax.set_title(f'{wl}', fontsize=10, fontweight='bold')
                    ax.legend(fontsize=7, frameon=False, ncol=2)
                if ci == 0:
                    ax.set_ylabel(ylab, fontsize=9)
                if ri == len(rows) - 1:
                    ax.set_xlabel('time (s)')
                _spines(ax)
                ax.set_xlim(t0, t1)
        fig.suptitle(f"{sess['session_id']}  FIP 보정 단계  ({lab})", fontsize=12)
        yield 'fip_correction' + ('' if win is None else '_zoom'), fig


# ══ 5. opto 전후 행동 (속도 · 목표까지 거리) ════════════════════════════
def opto_peri(sess, save_csv=True):
    """자극마다 −2 ~ (자극 길이 + 10) s 의 속도 · shelter 거리. 평균 ± s.e.m. 과 trial 별 선, 수치는 csv."""
    on = np.asarray(sess['evts']['opto_on'], float)
    off = np.asarray(sess['evts']['opto_off'], float)
    if not len(on):
        return
    dur = float(np.median(np.where(np.isfinite(off[:len(on)]), off[:len(on)] - on, np.nan)))
    dur = dur if np.isfinite(dur) and dur > 0 else 0.0
    g = np.arange(-OP_PRE_S, dur + OP_POST_S + 1e-9, 1.0 / OP_HZ)
    t, D, S = sess['fip_t'], [], []
    used = []
    for i, a in enumerate(on):
        dd = np.interp(a + g, t, sess['beh']['dist_fip'], left=np.nan, right=np.nan)
        ss = np.interp(a + g, t, sess['beh']['spd_fip'], left=np.nan, right=np.nan)
        if np.isnan(dd).any() or np.isnan(ss).any():
            continue
        D.append(dd)
        S.append(ss)
        used.append(i + 1)
    if not used:
        print(f"  [{sess['session_id']}] opto 창이 녹화 밖 — 건너뜀")
        return
    D, S = np.vstack(D), np.vstack(S)
    for tag, mode_ in (('opto_peri', 'mean'), ('opto_peri_trials', 'trials')):
        fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), gridspec_kw={'wspace': 0.35})
        for ax, M, ylab in ((axs[0], S, 'speed (cm/s)'), (axs[1], D, 'shelter 거리 (cm)')):
            ax.axvspan(0, dur, color=OP_LIGHT_C, lw=0, zorder=0)
            cmap = plt.get_cmap('viridis')
            for j, row in enumerate(M):
                ax.plot(g, row, lw=0.6, alpha=0.4 if mode_ == 'mean' else 0.9,
                        color=OP_TRACE_C if mode_ == 'mean' else cmap(j / max(1, len(M) - 1)), zorder=1)
            if mode_ == 'mean':                                  # trial 별 그림에는 평균을 겹치지 않는다
                m, e = mean_sem(M)
                ax.fill_between(g, m - e, m + e, color=OP_TRACE_C, alpha=0.25, lw=0, zorder=2)
                ax.plot(g, m, color=OP_TRACE_C, lw=1.4, zorder=3)
            ax.set_xlim(g[0], g[-1])
            ax.set_ylim(bottom=0)
            ax.set_xlabel('time from opto onset (s)')
            ax.set_ylabel(ylab)
            _spines(ax)
        axs[0].text(dur / 2, axs[0].get_ylim()[1] * 0.97, 'Light on', ha='center', va='top', fontsize=8, color='#3C7DA6')
        fig.suptitle(f"{sess['session_id']}   opto n = {len(used)} trials   (자극 {dur:g} s)", fontsize=10, y=1.03)
        yield tag, fig
    if save_csv:
        base = os.path.join(U.out_dir_of(sess['path'], os.path.join('Analysis', PLOT_SUBDIR, 'data')),
                            f"{sess['session_id']}_opto_peri")
        i0 = int(np.argmin(np.abs(g)))
        pd.DataFrame(dict(trial=used, onset_s=np.round(on[np.array(used) - 1], 1),
                          dist_at_on_cm=np.round(D[:, i0], 1), min_dist_cm=np.round(D.min(1), 1),
                          peak_speed_cm_s=np.round(S.max(1), 1), peak_lat_s=np.round(g[S.argmax(1)], 2))
                     ).to_csv(base + '_summary.csv', index=False, encoding='utf-8-sig')
        ms, es = mean_sem(S)
        md, ed = mean_sem(D)
        pd.DataFrame(dict(time_s=g, speed_mean=ms, speed_sem=es, dist_mean=md, dist_sem=ed)
                     ).to_csv(base + '_trace.csv', index=False, encoding='utf-8-sig')
        print(f'  saved: {base}_summary.csv · _trace.csv')


# ══ 6. tracking QC ══════════════════════════════════════════════════════
def tracking_qc(sess):
    """bodypart 별 DLC 신뢰도와, 몸 중심의 신뢰도 · 점프 · arena 밖 비율을 시간축과 함께."""
    import pickle
    bdir = os.path.join(sess['path'], U.BEH_SUBDIR)
    hits = sorted(glob.glob(os.path.join(bdir, '*_beh_preprocessed.pkl')))
    if not hits:
        print(f"  [{sess['session_id']}] _beh_preprocessed.pkl 없음 — 건너뜀")
        return
    with open(hits[0], 'rb') as fh:
        B = pickle.load(fh)
    dlc, be = B.get('dlc'), B['beh']
    if dlc is None:
        print(f"  [{sess['session_id']}] pkl 에 dlc 가 없음 — 건너뜀")
        return
    thr = beh_setting(sess, 'DLC_LIKELI_THR', 0.5)
    jump_thr = beh_setting(sess, 'SPD_JUMP_THR', 500.0)
    parts = sorted({c[:-2] for c in dlc.columns if c.endswith('_p')})
    rows = [dict(bodypart=p, mean_p=float(np.nanmean(dlc[f'{p}_p'])), median_p=float(np.nanmedian(dlc[f'{p}_p'])),
                 below=100 * float(np.nanmean(dlc[f'{p}_p'].to_numpy(float) < thr))) for p in parts]
    tb = pd.DataFrame(rows).sort_values('below', ascending=False)
    cam = space_figures.load_cam_track(sess)
    t, xy = cam['t'], cam['body_cm']
    rad = np.hypot(xy[:, 0], xy[:, 1])
    dt = np.diff(t, prepend=t[0] - 1.0 / cam['fps'])
    dt[dt <= 0] = 1.0 / cam['fps']
    step = np.hypot(np.diff(xy[:, 0], prepend=xy[0, 0]), np.diff(xy[:, 1], prepend=xy[0, 1]))
    inst = step / dt
    body_p = dlc['body_center_p'].to_numpy(float)[:len(t)] if 'body_center_p' in dlc else np.ones(len(t))
    low, out, jump = body_p < thr, rad > cam['arena_r_cm'] * 1.05, inst > jump_thr
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), gridspec_kw=dict(height_ratios=[1.3, 1.0, 1.0], hspace=0.45))
    ax = axes[0]
    ax.barh(tb.bodypart, tb.below, color='#2a9fd6')
    ax.set_xlabel(f'likelihood < {thr:g} 인 프레임 (%)')
    ax.set_title(f"{sess['session_id']}   tracking QC   (프레임 {len(t)}개, {cam['fps']:.1f} fps)", fontsize=11, loc='left')
    _spines(ax)
    ax = axes[1]
    ax.plot(t / 60, body_p[:len(t)], color='#555', lw=0.4)
    ax.axhline(thr, color='#d40000', ls='--', lw=1)
    ax.set_ylabel('body_center\nlikelihood')
    ax.set_ylim(0, 1.02)
    _spines(ax)
    ax = axes[2]
    for mask, c, lab in ((low, '#d40000', f'likelihood < {thr:g}'), (jump, '#ff8c1a', f'점프 (> {jump_thr:g} cm/s)'),
                         (out, '#8e44ad', 'arena 밖')):
        for a, b in _bouts(mask, 1):
            ax.axvspan(t[a] / 60, t[min(b, len(t) - 1)] / 60, color=c, alpha=0.6, lw=0)
        ax.plot([], [], color=c, lw=3, label=f'{lab}  ({100 * mask.mean():.2f} %)')
    ax.legend(fontsize=8, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.35))
    ax.set_yticks([])
    ax.set_xlabel('time (min)')
    ax.set_xlim(t[0] / 60, t[-1] / 60)
    for a in axes[1:]:
        a.set_xlim(t[0] / 60, t[-1] / 60)
    _spines(ax)
    yield 'tracking_qc', fig


def beh_setting(sess, key, default):
    """behavior 전처리가 쓴 설정 값 (없으면 기본값)."""
    v = ((sess.get('beh_params') or {}).get('settings') or {}).get(key)
    return float(v) if isinstance(v, (int, float)) else float(default)


# ══ 7. 위치별 지도 (체류 · 신호 · 속도) ═════════════════════════════════
def _grid_map(cam, bin_cm):
    r = cam['arena_r_cm'] * 1.05
    e = np.arange(-r, r + bin_cm, bin_cm)
    c = 0.5 * (e[:-1] + e[1:])
    X, Y = np.meshgrid(c, c, indexing='ij')
    return e, c, np.hypot(X, Y) <= cam['arena_r_cm']


def position_map(sess, mode):
    """어디에 오래 머물렀는지 (체류), 그 자리에서 신호 · 속도가 평균 얼마였는지."""
    cam = space_figures.load_cam_track(sess)
    e, c, inside = _grid_map(cam, PM_BIN_CM)
    xy, ok = cam['body_cm'], np.isfinite(cam['body_cm'][:, 0]) & np.isfinite(cam['body_cm'][:, 1])
    occ, _, _ = np.histogram2d(xy[ok, 0], xy[ok, 1], bins=[e, e])
    occ_s = gaussian_filter(occ, PM_SIGMA, mode='nearest')
    vis = (occ_s >= 1) & inside            # 한 번도 지나지 않은 칸은 비워 둔다
    occ_s_min = np.where(vis, occ_s / cam['fps'] / 60.0, np.nan)
    layers = [('occupancy', '체류 시간 (분, 로그 눈금)', occ_s_min, 'magma', 'log')]
    for k, ch in sess['channels'].items():
        y = np.interp(cam['t'], sess['fip_t'], sig_of(sess, k, mode), left=np.nan, right=np.nan)
        g_ok = ok & np.isfinite(y)
        W, _, _ = np.histogram2d(xy[g_ok, 0], xy[g_ok, 1], bins=[e, e], weights=y[g_ok])
        N, _, _ = np.histogram2d(xy[g_ok, 0], xy[g_ok, 1], bins=[e, e])
        with np.errstate(invalid='ignore', divide='ignore'):
            M = gaussian_filter(W, PM_SIGMA, mode='nearest') / gaussian_filter(N, PM_SIGMA, mode='nearest')
        M[(occ < PM_MIN_FR) | ~inside] = np.nan
        layers.append((ch['short'], f"{ch['label']}  {SIG_UNIT[mode]}", M, 'RdBu_r', 'sym'))
    sp = cam['speed']
    g_ok = ok & np.isfinite(sp)
    W, _, _ = np.histogram2d(xy[g_ok, 0], xy[g_ok, 1], bins=[e, e], weights=sp[g_ok])
    N, _, _ = np.histogram2d(xy[g_ok, 0], xy[g_ok, 1], bins=[e, e])
    with np.errstate(invalid='ignore', divide='ignore'):
        SP = gaussian_filter(W, PM_SIGMA, mode='nearest') / gaussian_filter(N, PM_SIGMA, mode='nearest')
    SP[(occ < PM_MIN_FR) | ~inside] = np.nan
    layers.append(('speed', '속도 (cm/s)', SP, CMAP_BEH, None))
    n = len(layers)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.9), squeeze=False)
    for ax, (tag, lab, M, cmap, sym) in zip(axes[0], layers):
        kw = {}
        if sym == 'sym' and np.isfinite(M).any():
            v = float(np.nanpercentile(np.abs(M), 98))
            kw = dict(vmin=-v, vmax=v) if v else {}
        elif sym == 'log' and np.isfinite(M).any():
            kw = dict(norm=mcolors.LogNorm(vmin=max(float(np.nanmin(M)), 1e-3), vmax=float(np.nanmax(M))))
        im = ax.pcolormesh(e, e, M.T, cmap=cmap, shading='auto', **kw)
        if cam['shelter_poly_cm'] is not None:
            p = np.vstack([cam['shelter_poly_cm'], cam['shelter_poly_cm'][:1]])
            ax.plot(p[:, 0], p[:, 1], color=SHELTER_C, lw=1.6)
        ax.add_patch(plt.Circle((0, 0), cam['arena_r_cm'], fill=False, color='#999', lw=1))
        ax.set_aspect('equal')
        ax.set_title(lab, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle(f"{sess['session_id']}   위치별 지도  ({PM_BIN_CM:g} cm 칸)", fontsize=11)
    fig.tight_layout()
    yield 'position_map', fig


# ══ 8. transient (신호 피크) 와 shelter 거리 ════════════════════════════
def robust_sd(y):
    y = np.asarray(y, float)
    return float(np.nanmedian(np.abs(y - np.nanmedian(y))) * 1.4826)


def transients(y, fs):
    """robust SD (MAD) 를 단위로 한 피크 찾기 → (피크 번호, robust SD)."""
    sd = robust_sd(y)
    if not np.isfinite(sd) or sd <= 0:
        return np.array([], int), np.nan
    pk, _ = find_peaks(y, height=TR_MIN_SD * sd, prominence=TR_PROM_SD * sd,
                       distance=max(int(round(TR_GAP_S * fs)), 1))
    return pk, sd


def transient_distance(sess):
    """세션 신호 위의 transient 표시와, shelter 까지 거리 대역별 transient 빈도 (분당)."""
    t, dist, fs = sess['fip_t'], sess['beh']['dist_fip'], sess['fps_fip']
    fig, axes = plt.subplots(2, len(sess['channels']), figsize=(6.2 * len(sess['channels']), 5.4),
                             squeeze=False, gridspec_kw=dict(hspace=0.45))
    for ci, (k, ch) in enumerate(sess['channels'].items()):
        y = sess['dff'][k]
        pk, sd = transients(y, fs)
        ax = axes[0][ci]
        ax.plot(t / 60, y, color=ch['color'], lw=0.3)
        ax.plot(t[pk] / 60, y[pk], 'v', color='#111', ms=3)
        ax.set_xlabel('time (min)')
        ax.set_ylabel(f"{ch['label']}  dF/F (%)")
        ax.set_title(f'transient {len(pk)}개  (≥ {TR_MIN_SD:g} × robust SD = {TR_MIN_SD * sd:.2f} %)', fontsize=9, loc='left')
        _spines(ax)
        ax = axes[1][ci]
        d = dist[np.isfinite(dist)]
        out = d[d > 1e-9]
        if out.size < 50:
            ax.axis('off')
            continue
        edges = np.unique(np.percentile(out, np.linspace(0, 100, TR_N_RING + 1)))   # 등체류시간 고리
        edges = np.r_[0.0, edges[edges > 1e-9]]
        occ, _ = np.histogram(dist[np.isfinite(dist)], bins=edges)
        occ_min = occ / fs / 60.0
        cnt, _ = np.histogram(dist[pk], bins=edges)
        cen = 0.5 * (edges[:-1] + edges[1:])
        rate = np.where(occ_min * 60 >= TR_MIN_S, cnt / np.maximum(occ_min, 1e-9), np.nan)
        err = np.where(np.isfinite(rate), np.sqrt(np.maximum(cnt, 0)) / np.maximum(occ_min, 1e-9), np.nan)
        ax.errorbar(cen, rate, yerr=err, fmt='o-', color=ch['color'], ms=5, lw=1.4, capsize=2)
        ax.set_xlabel('shelter 까지 거리 (cm)   ※ 0 = shelter 안')
        ax.set_ylabel('transient / min')
        ax.set_ylim(bottom=0)
        _spines(ax)
    fig.suptitle(f"{sess['session_id']}   transient 와 shelter 거리", fontsize=11)
    yield 'transient_distance', fig


# ══ 9. 여러 마리 entry / exit 풀링 ══════════════════════════════════════
def _pool(sessions, state, win):
    """세션들의 trial 을 하나로 모은다 (fps 가 달라도 공통 시간축으로)."""
    G0 = None
    dist, speed, sig, cols, labs, n_sess = [], [], {}, {}, {}, 0
    for s_ in sessions:
        q = s_['sess']
        M, g = trial_mat(q, 'dist', state, win, win)
        if not len(M):
            continue
        n_sess += 1
        if G0 is None:
            G0 = g
        rg = lambda A, gg: A if (len(gg) == len(G0) and np.allclose(gg, G0)) else np.vstack(
            [np.interp(G0, gg, r, left=np.nan, right=np.nan) for r in A])
        dist.append(rg(M, g))
        S, g2 = trial_mat(q, 'speed', state, win, win)
        speed.append(rg(S, g2))
        for k, ch in q['channels'].items():
            Z, g3 = trial_mat(q, f'ztrial_{k}', state, win, win)
            sig.setdefault(ch['short'], []).append(rg(Z, g3))
            cols[ch['short']], labs[ch['short']] = ch['color'], ch['label']
    if not dist:
        return None
    return dict(grid=G0, dist=np.vstack(dist), speed=np.vstack(speed),
                sigs={k: np.vstack(v) for k, v in sig.items()}, colors=cols, labels=labs,
                n=sum(len(x) for x in dist), n_sess=n_sess)


def _bin_means(M, g):
    return np.column_stack([np.nanmean(M[:, (g >= a) & (g < b)], 1) for a, b in PL_BINS])


def _rep_test(B):
    """bin 간 반복측정 검정 → (p, 쓴 trial 수)."""
    B = B[np.all(np.isfinite(B), 1)]
    if len(B) < 3:
        return np.nan, len(B)
    if PL_TEST == 'rm_anova':
        try:
            import pingouin as pg
            df = pd.DataFrame([dict(trial=i, bin=j, y=B[i, j]) for i in range(B.shape[0]) for j in range(B.shape[1])])
            return float(pg.rm_anova(df, dv='y', within='bin', subject='trial')['p-unc'].iloc[0]), len(B)
        except Exception as e:
            print(f'  ⚠ rm_anova 실패 ({e}) → friedman 사용')
    return float(stats.friedmanchisquare(*B.T).pvalue), len(B)


def _stars(p):
    if not np.isfinite(p):
        return 'n/a'
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def pooled_entry_exit(cohort, sessions, out_dir, states=None):
    """그림 1 = 거리 + 속도 / 신호, 그림 2 = 1 s bin 점과 bin 간 검정. trial 을 모두 모아 n = trial 수."""
    pools = []
    for st in (states or PL_STATES):
        P = _pool(sessions, st, PL_WIN)
        if P is None or P['n'] < 2:
            print(f'  {STATE_TITLE.get(st, st)}: trial 부족 — 생략'.replace('\n', ' '))
            continue
        print(f"  {STATE_TITLE.get(st, st)}: n = {P['n']} trials ({P['n_sess']} 세션)".replace('\n', ' '))
        pools.append((STATE_TITLE.get(st, st), st, P))
    if not pools:
        return
    n = len(pools)
    fig, axes = plt.subplots(2, n, figsize=(4.4 * n, 5.2), sharex=True, squeeze=False,
                             gridspec_kw=dict(hspace=0.12, wspace=0.5))
    for ci, (title, st, P) in enumerate(pools):
        g, ax_d, ax_f = P['grid'], axes[0, ci], axes[1, ci]
        span = (g[0], 0) if st.endswith('exit') else (0, g[-1]) if st.endswith('entry') else None
        for ax in (ax_d, ax_f):
            if span:
                ax.axvspan(*span, color=PL_COLORS['shelter'], alpha=0.7, lw=0, zorder=0)
            ax.axvline(0, color=PL_COLORS['onset'], ls='--', lw=1.0, zorder=5)
        m, e = mean_sem(P['dist'])
        ax_d.fill_between(g, m - e, m + e, color=PL_COLORS['dist_fill'], alpha=0.3, lw=0)
        ax_d.plot(g, m, color=PL_COLORS['dist'], lw=1.6)
        ax_d.set_ylabel('shelter 거리 (cm)')
        ax_d.set_title(f"{title}   (n = {P['n']})".replace('\n', ' '), fontsize=11, fontweight='bold')
        ax_s = ax_d.twinx()
        m, e = mean_sem(P['speed'])
        ax_s.fill_between(g, m - e, m + e, color=PL_COLORS['speed'], alpha=0.3, lw=0)
        ax_s.plot(g, m, color=PL_COLORS['speed'], lw=1.6)
        ax_s.spines['right'].set_visible(True)
        ax_s.spines['right'].set_color(PL_COLORS['speed'])
        ax_s.tick_params(axis='y', colors=PL_COLORS['speed'])
        if ci == n - 1:
            ax_s.set_ylabel('속도 (cm/s)', color=PL_COLORS['speed'])
        for k, Z in P['sigs'].items():
            m, e = mean_sem(Z)
            ax_f.fill_between(g, m - e, m + e, color=P['colors'][k], alpha=0.3, lw=0)
            ax_f.plot(g, m, color=P['colors'][k], lw=1.6, label=P['labels'][k])
        ax_f.axhline(0, color='#bbbbbb', lw=0.6)
        ax_f.set_ylabel('z-score (trial window)')
        ax_f.set_xlabel('time (s)')
        ax_f.set_xlim(g[0], g[-1])
        ax_f.legend(loc='upper left', frameon=False, fontsize=8)
    fig.suptitle(f'[{cohort}]  entering / leaving shelter  —  모든 세션의 trial 을 모음', fontsize=10, y=1.0)
    yield 'pooled_entry_exit', fig

    keys = sorted({k for _, _, P in pools for k in P['sigs']}, key=lambda k: 0 if k.lower().startswith('ca') else 1)
    x = np.array([a for a, _ in PL_BINS], float)
    fig, axes = plt.subplots(len(keys), n, squeeze=False, sharex=True, figsize=(2.3 * n, 2.6 * len(keys)),
                             gridspec_kw=dict(hspace=0.35, wspace=0.45))
    rows = []
    for ci, (title, st, P) in enumerate(pools):
        for ri, k in enumerate(keys):
            ax = axes[ri, ci]
            if k not in P['sigs']:
                ax.axis('off')
                continue
            B = _bin_means(P['sigs'][k], P['grid'])
            mu, se = np.nanmean(B, 0), _sd(B) / np.sqrt(np.maximum(np.sum(np.isfinite(B), 0), 1))
            p, n_ok = _rep_test(B)
            ax.errorbar(x, mu, yerr=se, fmt='o', color=P['colors'][k], ms=6, elinewidth=1.2, capsize=0)
            lo, hi = np.nanmin(mu - se), np.nanmax(mu + se)
            pad = max(hi - lo, 0.2)
            ax.plot([x[0], x[-1]], [hi + 0.25 * pad] * 2, color='k', lw=1.0)
            ax.text(x.mean(), hi + 0.25 * pad, _stars(p), ha='center', va='bottom', fontsize=10)
            ax.set_ylim(lo - 0.25 * pad, hi + 0.6 * pad)
            ax.set_xticks(x)
            ax.set_title(f'[{P["labels"][k]}]', color=P['colors'][k], fontsize=9)
            if ci == 0:
                ax.set_ylabel('z-score')
            if ri == len(keys) - 1:
                ax.set_xlabel('time (s)')
            if ri == 0:
                ax.text(0.5, 1.22, title.replace('\n', ' '), transform=ax.transAxes, ha='center', fontsize=9, fontweight='bold')
            _spines(ax)
            rows.append(dict(state=st, signal=k, n_trials=n_ok, test=PL_TEST, p=p, stars=_stars(p),
                             **{f'mean_{a:+g}s': v for (a, _), v in zip(PL_BINS, mu)},
                             **{f'sem_{a:+g}s': v for (a, _), v in zip(PL_BINS, se)}))
    fig.suptitle(f'[{cohort}]  1 s bin 평균 ± s.e.m.  ·  bin 간 {PL_TEST}', fontsize=9, y=1.1)
    yield 'pooled_entry_exit_bins', fig
    if out_dir and rows:
        p = os.path.join(out_dir, 'pooled_entry_exit_bins.csv')
        pd.DataFrame(rows).to_csv(p, index=False, encoding='utf-8-sig')
        print(f'  saved: {p}')


# ══ 10. shelter 를 옮긴 세션: 구간별 비교 ═══════════════════════════════
SE_PRE_S, SE_POST_S = 3.0, 5.0     # entry 기준 창 (s)
SE_COLORS = ['#2a9fd6', '#ff8c1a', '#2ca02c', '#d62728', '#9467bd']


def shelter_epoch_files(sess):
    """전처리 저장소 `4b_Shelter_relocation` 이 만든 파일 (없으면 None)."""
    d = os.path.join(sess['path'], U.BEH_SUBDIR)
    f1 = sorted(glob.glob(os.path.join(d, '*_beh_shelter_epochs.csv')))
    f2 = sorted(glob.glob(os.path.join(d, '*_beh_events_shelter_epochs.csv')))
    return (f1[0], f2[0]) if f1 and f2 else (None, None)


def shelter_epochs(sess, mode, entry=None):
    """shelter 를 옮긴 세션에서 구간마다 entry 반응을 겹쳐 본다 (거리는 그 구간 shelter 기준으로 다시 계산한 값)."""
    f_fr, f_ev = shelter_epoch_files(sess)
    if f_fr is None:
        print(f"  [{sess['session_id']}] shelter 구간 파일이 없습니다 — 전처리의 4b_Shelter_relocation 을 먼저 돌리세요")
        return
    fr = pd.read_csv(f_fr, encoding='utf-8-sig')
    ev = pd.read_csv(f_ev, encoding='utf-8-sig')
    kind = entry or ENTRY_TYPE
    ev = ev[ev['kind'].to_numpy(str) == kind]
    if ev.empty:
        print(f"  [{sess['session_id']}] {kind} entry 가 없습니다")
        return
    t_fip, fs = sess['fip_t'], sess['fps_fip']
    dist = np.interp(t_fip, fr['time_s'], fr['dist_cm'], left=np.nan, right=np.nan)
    spd = np.interp(t_fip, fr['time_s'], fr['speed_cm_s'], left=np.nan, right=np.nan)
    rows = [('그 구간 shelter\n까지 거리 (cm)', dist), ('속도 (cm/s)', spd)]
    rows += [(f"{c['label']}\n{SIG_UNIT[mode]}", sig_of(sess, k, mode)) for k, c in sess['channels'].items()]
    eps = sorted(ev['shelter_epoch'].unique())
    fig, axes = plt.subplots(len(rows), 1, figsize=(5.4, 2.0 * len(rows)), sharex=True, squeeze=False)
    counts = []
    for j, ep in enumerate(eps):
        tt = ev.loc[ev['shelter_epoch'] == ep, 'onset_s'].to_numpy(float)
        counts.append(f'구간 {ep}: n = {len(tt)}')
        c = SE_COLORS[(int(ep) - 1) % len(SE_COLORS)]
        for ri, (lab, y) in enumerate(rows):
            ax = axes[ri][0]
            M, g = event_aligned(y, t_fip, tt, SE_PRE_S, SE_POST_S, fs)
            if not len(M):
                continue
            m, e = mean_sem(M)
            ax.fill_between(g, m - e, m + e, color=c, alpha=0.25, lw=0)
            ax.plot(g, m, color=c, lw=1.8, label=f'구간 {ep} (n = {len(M)})')
            ax.set_ylabel(lab, fontsize=9)
    for ri, ax in enumerate(axes[:, 0]):
        ax.axvline(0, color=STD['onset'], ls='--', lw=1.2)
        ax.set_xlim(-SE_PRE_S, SE_POST_S)
        _spines(ax)
        if ri == 0:
            ax.legend(fontsize=8, frameon=False)
    axes[-1][0].set_xlabel(f'time from shelter entry ({kind}) (s)')
    fig.suptitle(f"{sess['session_id']}   shelter 를 옮긴 구간별 entry 반응   " + ' · '.join(counts), fontsize=10)
    fig.tight_layout()
    yield 'shelter_epochs', fig


# ══ 11. 자극 정렬 신호 (위치가 없는 세션도 가능) ════════════════════════
SS_PRE_S, SS_POST_S = 5.0, 15.0    # 자극 기준 창 (s)
SS_HEAT = (-2.0, 2.0)              # 히트맵 색 범위 (z 일 때)
SS_SHADE = '#cfe6f5'


def stim_signal(sess, mode, stim=None, pre_s=None, post_s=None):
    """opto (없으면 threat) 자극마다: 세션 전체 trace · trial 히트맵 · 평균 ± s.e.m.

    위치 (DLC) 가 없는 homecage 세션처럼 신호와 자극 시각만 있어도 그려진다.
    """
    pre_s, post_s = pre_s or SS_PRE_S, post_s or SS_POST_S
    e = sess['evts']
    kinds = [('opto', e['opto_on'], e['opto_off']), ('threat', e['threat_on'], e['threat_off'])]
    if stim:
        kinds = [k for k in kinds if k[0] == stim]
    kinds = [(n, np.asarray(a, float), np.asarray(b, float)) for n, a, b in kinds if len(a)]
    if not kinds:
        print(f"  [{sess['session_id']}] opto · threat 이벤트가 없습니다 — 건너뜀")
        return
    name, on, off = kinds[0]
    dur = float(np.nanmedian(np.where(np.isfinite(off[:len(on)]), off[:len(on)] - on, np.nan)))
    dur = dur if np.isfinite(dur) and dur > 0 else 0.0
    t, fs = sess['fip_t'], sess['fps_fip']
    for k, c in sess['channels'].items():
        y = sig_of(sess, k, mode)
        M, g = event_aligned(y, t, on, pre_s, post_s, fs)
        if not len(M):
            continue
        fig = plt.figure(figsize=(11, 6.2))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.1], hspace=0.42, wspace=0.26)
        ax = fig.add_subplot(gs[0, :])
        ax.plot(t / 60, y, color=c['color'], lw=0.4)
        for a, b in zip(on, off):
            ax.axvspan(a / 60, max(b, a + 0.2) / 60, color=SS_SHADE, alpha=0.75, lw=0, zorder=0)
        ax.set_xlim(t[0] / 60, t[-1] / 60)
        ax.set_xlabel('time (min)')
        ax.set_ylabel(f"{c['label']}  {SIG_UNIT[mode]}")
        ax.set_title(f"세션 전체 · 파랑 = {name} {len(on)}회" + (f' ({dur:.1f} s)' if dur else ''), fontsize=10, loc='left')
        _spines(ax)
        axh = fig.add_subplot(gs[1, 0])
        v = SS_HEAT if mode == 'zscore' else (lambda q: (-q, q))(float(np.nanpercentile(np.abs(M), 98)) or 1.0)
        im = axh.imshow(M, aspect='auto', cmap='RdBu_r', vmin=v[0], vmax=v[1],
                        extent=[g[0], g[-1], len(M) + 0.5, 0.5], interpolation='nearest')
        axh.axvline(0, color=STD['onset'], ls='--', lw=1.2)
        if dur:
            axh.axvline(min(dur, g[-1]), color=STD['onset'], ls=':', lw=1.0)
        axh.set_xlabel(f'time from {name} onset (s)')
        axh.set_ylabel(f'{name} 번호 (시간 순)')
        cb = fig.colorbar(im, ax=axh, fraction=0.035, pad=0.02)
        cb.set_label(SIG_UNIT[mode], fontsize=8.5)
        axm = fig.add_subplot(gs[1, 1])
        if dur:
            axm.axvspan(0, min(dur, g[-1]), color=SS_SHADE, alpha=0.75, lw=0, zorder=0)
        m, s_ = mean_sem(M)
        axm.fill_between(g, m - s_, m + s_, color=c['color'], alpha=0.25, lw=0)
        axm.plot(g, m, color=c['color'], lw=1.8)
        axm.axvline(0, color=STD['onset'], ls='--', lw=1.2)
        axm.axhline(0, color='#bbbbbb', lw=0.6)
        axm.set_xlim(g[0], g[-1])
        axm.set_xlabel(f'time from {name} onset (s)')
        axm.set_ylabel(SIG_UNIT[mode])
        axm.set_title(f'평균 ± s.e.m.  (n = {len(M)})', fontsize=10)
        _spines(axm)
        fig.suptitle(f"{sess['session_id']}   {c['label']}   {name} 정렬", fontsize=12, y=0.98)
        yield f"stim_{name}_{c['short']}", fig
