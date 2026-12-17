"""세션 하나를 그리는 함수 (신호 · 거리 · 속도)."""
import tkinter as tk

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pipeline_utils as U

from .draw import *
from .draw import _save_fig, _sd
from .settings import *

STATE_COLORS = {'learning_entry': '#17becf', 'spont_entry': '#1f77b4', 'threat_entry': '#ff7f0e',
                'late_entry': '#9467bd',
                'learning_exit': '#bcbd22', 'spont_exit': '#9ecae1', 'threat_exit': '#ffbb78', 'late_exit': '#c5b0d5',
                'threat_onset': '#d62728', 'threat_end': '#8c564b', 'opto_on': '#e377c2'}


QC_UNIT  = {'dff': 'dF/F (%)', 'zscore': 'z-score (session)'}


def plot_states_qc(sess, mode='zscore', save_path=None, t_range_min=None):
    """위 = shelter 거리, 가운데 = state 별 이벤트, 아래 = 채널마다 한 줄 (mode: 'dff' = dF/F (%), 'zscore' = 세션 z).
    t_range_min = (시작, 끝) 분 — None 이면 settings 의 QC_TIME_RANGE_MIN (그것도 None 이면 세션 전체)."""
    t_range_min = QC_TIME_RANGE_MIN if t_range_min is None else t_range_min
    t, d = sess['fip_t'], sess['beh']['dist_fip']
    st2, st0 = sess['states2'], sess['states']
    t1 = np.min(sess['evts']['threat_on']) if len(sess['evts']['threat_on']) else np.inf
    ev = dict(st2)
    ev.update(late_entry=st0['late_entry'], late_exit=st0['late_exit'], opto_on=sess['evts']['opto_on'])
    keys = [k for k in STATE_COLORS if k not in ('opto_on',) or len(ev['opto_on'])]
    chans = sess['channels']

    hr = [1.2, 1.5] + [1.1] * len(chans)                        # 거리 · 이벤트 · 채널마다 한 줄
    fig, axes = plt.subplots(len(hr), 1, figsize=(16, 1.9 * sum(hr)), sharex=True,
                             gridspec_kw=dict(height_ratios=hr, hspace=0.1))
    a0, a1, ach = axes[0], axes[1], axes[2:]
    for a in axes:
        for x0, x1 in zip(sess['evts']['threat_on'], sess['evts']['threat_off']):
            a.axvspan(x0 / 60, x1 / 60, color='#d62728', alpha=0.18, lw=0)
        for r in sess['evts']['shelter_rm']:
            a.axvline(r / 60, color='k', ls=':', lw=1)
    for x0, x1 in zip(sess['beh']['shelter_on'], sess['beh']['shelter_off']):
        a0.axvspan(x0 / 60, x1 / 60, color='#f6b26b', alpha=0.35, lw=0)
    a0.plot(t / 60, d, color='#455a64', lw=0.5)
    a0.set_ylabel('shelter 거리 (cm)')
    a0.set_title(f"{sess['session_id']}  |  {sess['cohort']}  |  entry = {sess['entry']} stay  |  신호 = {QC_UNIT[mode]}",
                 loc='left', fontsize=10)

    for j, k in enumerate(keys):
        e = np.asarray(ev.get(k, []), float)
        a1.plot(e / 60, np.full(len(e), j), '|', ms=11, mew=1.8, color=STATE_COLORS[k])
    a1.set_yticks(range(len(keys)))
    a1.set_yticklabels([f"{STATE_TITLE.get(k, k).replace(chr(10), ' ')}  ({len(ev.get(k, []))})"
                        for k in keys], fontsize=8)
    a1.set_ylim(len(keys) - 0.5, -0.5)

    x0, x1 = (0.0, t[-1] / 60) if t_range_min is None else (float(t_range_min[0]), float(t_range_min[1]))
    vis = (t / 60 >= x0) & (t / 60 <= x1)
    for a, (k, c) in zip(ach, chans.items()):                  # 채널마다 따로, y 축 = 실제 값
        y = np.asarray(sess['dff'][k] if mode == 'dff' else sess['z'][k], float)
        a.plot(t / 60, y, color=c['color'], lw=0.4)
        a.axhline(0, color='#999999', ls=':', lw=0.6)
        a.set_ylabel(f"{c['label']}\n{QC_UNIT[mode]}", fontsize=8)
        yv = y[vis & np.isfinite(y)]
        if yv.size:                                             # 보이는 구간의 값으로 y 범위
            lo, hi = float(yv.min()), float(yv.max())
            pad = 0.05 * (hi - lo) if hi > lo else 1.0
            a.set_ylim(lo - pad, hi + pad)
    ach[-1].set_xlabel('세션 시작 기준 시간 (min)')
    ach[-1].set_xlim(x0, x1)
    if save_path:
        _save_fig(fig, save_path)
    return fig


STACK_UNIT = {'dff': 'dF/F (%)', 'zscore': 'z-score'}
STACK_BEH_ROWS = {'dist': 'distance', 'speed': 'speed'}        # 행 key → 행별 파일 이름


def _sem(A):
    n = np.sum(np.isfinite(A), 0)
    return _sd(A) / np.sqrt(np.maximum(n, 1))


def _zwin_txt():
    """trial z 창 설명 (그림 제목용)."""
    ex = ', '.join(f"{STATE_TITLE.get(s, s).split(chr(10))[0]} −{ZTRIAL_PRE_BY_STATE.get(s, ZTRIAL_PRE_S):g} ~ {ZTRIAL_POST_BY_STATE.get(s, ZTRIAL_POST_S):g} s"
                   for s in dict.fromkeys([*ZTRIAL_PRE_BY_STATE, *ZTRIAL_POST_BY_STATE]))
    return f"z 창 −{ZTRIAL_PRE_S:g} ~ {'+' if ZTRIAL_POST_S > 0 else ''}{ZTRIAL_POST_S:g} s" + (f", {ex}" if ex else '')


def stack_sig(mode):
    return '신호 = dF/F (%)' if mode == 'dff' else f'신호 = trial z ({_zwin_txt()})'


def _trial_ylim(mode):
    """FIG_TRIAL_YLIM → 이 단위의 신호 y 범위 (dict 면 단위별, 튜플 하나면 z-score 에만, None = 자동)."""
    y = FIG_TRIAL_YLIM
    if isinstance(y, dict):
        return y.get(mode)
    return y if mode == 'zscore' else None


def stack_columns(sess, mode, states, pre_s, post_s, verbose=True):
    """state 마다 행 목록 (거리 · 속도 · 채널). trial 2개 미만 state 는 생략."""
    T, A, g0 = sess['trials'], sess['arr'], sess['grid']
    m = (g0 >= -pre_s - 1e-9) & (g0 < post_s - 1e-9)
    cols = []
    for st in states:
        r = T.loc[T.state == st, 'row'].to_numpy(int)
        if len(r) < 2:
            if verbose:
                print(f"  [{sess['session_id']}] {st}: trial {len(r)}개 — 열 생략")
            continue
        rows = [dict(key='dist', M=A['dist'][r][:, m], label='Distance', unit='cm', color=STD['dist']),
                dict(key='speed', M=A['speed'][r][:, m], label='Speed', unit='cm/s', color=STD['speed'])]
        for k, c in sess['channels'].items():    # z = trial 마다 ZTRIAL 창으로 계산해 둔 값을 자르기만
            M = A[f'ztrial_{k}' if mode == 'zscore' else f'dff_{k}'][r][:, m]
            rows.append(dict(key=k, M=M, label=c['label'], unit=STACK_UNIT[mode], color=c['color']))
        cols.append(dict(st=st, rows=rows, n=len(r)))
    return cols, g0[m]


def plot_state_stack(sess, mode='zscore', row_keys=None, states=None, pre_s=None, post_s=None, save_path=None,
                     col_w=1.8, row_h=0.45, mean_h=0.45, sig_row_h=1.35, sig_mean_h=1.4, verbose=True):
    """열 = state, 행 = 거리 · 속도 · 채널 (row_keys 를 주면 그 행만). 각 행 = 히트맵 (trial × 시간) + 평균 ± s.e.m.
    채널 신호: mode = 'dff' → dF/F (%), 'zscore' → trial z (settings ZTRIAL 창 기준, 그룹 통계와 같은 값).
    보여주는 시간 창 = settings FIG_PRE_S · FIG_POST_S (z 값은 바꾸지 않음)."""
    states = FIG_STATES if states is None else states
    pre_s = FIG_PRE_S if pre_s is None else pre_s
    post_s = FIG_POST_S if post_s is None else post_s
    trial_ylim = _trial_ylim(mode)
    pre_s, post_s = min(pre_s, SAVE_PRE_S), min(post_s, SAVE_POST_S)   # trial 추출 창 밖은 데이터 없음
    cols, grid = stack_columns(sess, mode, states, pre_s, post_s, verbose)
    if not cols:
        if verbose:
            print(f"  [{sess['session_id']}] 그릴 state 없음")
        return None
    if row_keys is not None:
        for cd in cols:
            cd['rows'] = [R for R in cd['rows'] if R['key'] in row_keys]
    n_col, n_row = len(cols), len(cols[0]['rows'])
    dt = float(np.median(np.diff(grid))) if len(grid) > 1 else 0.0
    xticks = np.arange(-pre_s, post_s + 1e-9, FIG_XTICK_S)          # x 눈금 간격 = FIG_XTICK_S
    if not n_row:
        return None

    row_hts = [(row_h, mean_h) if R['key'] in STACK_BEH_ROWS else (sig_row_h, sig_mean_h) for R in cols[0]['rows']]
    top_in, bot_in = 0.75, 0.5                                  # 위 (열 제목) · 아래 (시간 축) 여백 (인치)
    fig_h = top_in + bot_in + sum(h + mh for h, mh in row_hts)
    fig = plt.figure(figsize=(n_col * (col_w + 0.45), fig_h))
    outer = gridspec.GridSpec(1, n_col, figure=fig, wspace=0.42, left=0.07, right=0.97,
                              top=1 - top_in / fig_h, bottom=bot_in / fig_h)
    for ci, cd in enumerate(cols):
        inner = gridspec.GridSpecFromSubplotSpec(n_row * 2, 2, subplot_spec=outer[ci],
                                                 height_ratios=sum([[h, mh] for h, mh in row_hts], []),
                                                 width_ratios=[22, 1], hspace=0.18, wspace=0.06)
        n_tr, col_axes = cd['n'], []
        for r, R in enumerate(cd['rows']):
            axh, axc, axm = fig.add_subplot(inner[2 * r, 0]), fig.add_subplot(inner[2 * r, 1]), fig.add_subplot(inner[2 * r + 1, 0])
            col_axes += [axh, axm]
            M = R['M']
            fin = M[np.isfinite(M)]
            vmin, vmax = (np.percentile(fin, 1), np.percentile(fin, 99)) if fin.size else (0, 1)
            im = axh.imshow(M, aspect='auto', origin='upper', cmap=CMAP_BEH, vmin=vmin, vmax=vmax,
                            interpolation='nearest', extent=[grid[0] - dt / 2, grid[-1] + dt / 2, n_tr + 0.5, 0.5])
            axh.set_xlim(-pre_s, post_s); axh.set_xticks(xticks)
            axh.set_yticks([1, n_tr]); axh.set_yticklabels(['1', str(n_tr)], fontsize=7)
            axh.tick_params(labelbottom=False, length=2)
            cb = fig.colorbar(im, cax=axc); cb.ax.tick_params(labelsize=6, length=2)
            cb.set_label(R['unit'], fontsize=7, labelpad=1)
            mu, se = np.nanmean(M, 0), _sem(M)
            if R['key'] in STACK_BEH_ROWS:
                axm.plot(grid, mu, color=R['color'], lw=1.6)
                axm.fill_between(grid, mu - se, mu + se, color=R['color'], alpha=0.28, lw=0)
            else:                       # trial 별 선 (채널 색, 연한 → 진한) + 검은 평균 ± s.e.m.
                shades = mpl.colors.LinearSegmentedColormap.from_list('shade', ['#ffffff', R['color'], '#000000'])
                for j, y in enumerate(M):
                    axm.plot(grid, y, color=shades(0.30 + 0.45 * j / max(len(M) - 1, 1)), lw=0.7, alpha=0.85, zorder=1)
                axm.fill_between(grid, mu - se, mu + se, color='k', alpha=0.22, lw=0, zorder=3)
                axm.plot(grid, mu, color='k', lw=2.0, zorder=4)
                axm.axhline(0, color='#999999', ls='--', lw=0.6, zorder=0)
                if trial_ylim is not None:
                    axm.set_ylim(*trial_ylim)
            if ci == 0:
                axm.set_ylabel(f"{R['label']}\n({R['unit']})", fontsize=7, labelpad=2)
            axm.set_xlim(-pre_s, post_s); axm.set_xticks(xticks); axm.tick_params(labelsize=7, length=2)
            if r < n_row - 1:
                axm.tick_params(labelbottom=False)
            else:
                axm.set_xlabel('Time (s)', fontsize=8)
        for ax in col_axes:
            ax.axvline(0, color=STD['onset'], ls='--', lw=1.1, zorder=8)
        pos = outer[ci].get_position(fig)
        fig.text((pos.x0 + pos.x1) / 2, pos.y1 + 0.08 / fig_h, f"{STATE_TITLE[cd['st']]}\nn = {n_tr}",
                 ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    shown = cols[0]['rows']
    sig = stack_sig(mode) if any(R['key'] not in STACK_BEH_ROWS for R in shown) else '행동'
    what = '' if row_keys is None else '  |  ' + ' · '.join(R['label'] for R in shown)
    fig.suptitle(f"{sess['session_id']}  |  {sess['cohort']}  |  {sig}  |  표시 창 {-pre_s:g} ~ {post_s:g} s{what}",
                 fontsize=10, y=1.0, va='bottom')
    if save_path:
        _save_fig(fig, save_path)
    return fig


def plot_overview(sess, mode):
    t, b, e = sess['fip_t'], sess['beh'], sess['evts']
    chans = sess['channels']
    n_sig = len(chans)
    fig, axes = plt.subplots(n_sig + 2, 1, figsize=(14, 2 + 2 * max(n_sig, 1)), sharex=True,
                             gridspec_kw=dict(height_ratios=[2] * n_sig + [1.2, 1.2], hspace=0.08))
    axes = np.atleast_1d(axes)
    fig.suptitle(f"{sess['session_id']}  ({sess['cohort']})", fontsize=14, y=1.01)
    for ax in axes:
        shade_window(ax, sess, -np.inf, np.inf, rm_lw=1.8)
        ax.tick_params(axis='y', labelsize=14)
    for t_rm in e['shelter_rm']:                                 # shelter 제거 라벨 (맨 위 패널)
        axes[0].text(t_rm, 0.98, ' Shelter removed', transform=axes[0].get_xaxis_transform(),
                     ha='left', va='top', fontsize=9, color=REMOVE_C, rotation=90, zorder=6)
    for i, (k, c) in enumerate(chans.items()):
        axes[i].plot(t, sig_of(sess, k, mode), color=c['color'], lw=0.5, rasterized=True)
        axes[i].axhline(0, color='#aaa', lw=0.4, ls=':')
        axes[i].set_ylabel(f"{c['label']}\n({SIG_UNIT[mode]})", fontsize=14, labelpad=8)
    axes[0].legend(handles=event_handles(sess, rm_lw=2), fontsize=14, frameon=False,
                   bbox_to_anchor=(1.01, 1.0), loc='upper left', handlelength=2.0, handleheight=1.0, handletextpad=0.8)
    ad, asp = axes[n_sig], axes[n_sig + 1]
    ad.plot(t, b['dist_fip'], color='#333', lw=0.5, rasterized=True)
    ad.set_ylabel('Dist.\n(cm)', fontsize=14, labelpad=8)
    ad.set_ylim(bottom=0)
    asp.plot(t, b['spd_fip'], color='#555', lw=0.5, rasterized=True)
    asp.set_ylabel('Speed\n(cm/s)', fontsize=14, labelpad=8)
    asp.set_ylim(bottom=0)
    asp.set_xlabel('Time (s)', fontsize=14)
    asp.tick_params(axis='x', labelsize=14)
    fig.align_ylabels(axes)
    plt.tight_layout()
    t_end = sess.get('sess_dur') or float(t[-1])                 # x 축 = 세션 0 ~ 끝 (xticks 를 정한 뒤 xlim)
    asp.set_xticks([x for x in asp.get_xticks() if 0 < x <= t_end])
    for ax in axes:
        ax.set_xlim(0, t_end)
    return fig


OPTO_PRE_S, OPTO_POST_S = 20.0, 20.0   # opto onset 앞 / 뒤 (s)


def plot_opto_all(sess):
    e, t, b = sess['evts'], sess['fip_t'], sess['beh']
    on, off = np.asarray(e['opto_on'], float), np.asarray(e['opto_off'], float)
    n = len(on)
    fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 5), sharex='col', sharey='row',
                             gridspec_kw=dict(hspace=0.08, wspace=0.25))
    axes = np.asarray(axes).reshape(2, n)
    fig.suptitle(f"All Opto  {sess['session_id']}  (−{OPTO_PRE_S:g} ~ +{OPTO_POST_S:g} s each)", fontsize=9, y=1.01)
    for ci, (t0, t1) in enumerate(zip(on, off)):
        m = (t >= t0 - OPTO_PRE_S) & (t <= t0 + OPTO_POST_S)
        x = t[m] - t0
        ad, asp = axes[0, ci], axes[1, ci]
        for ax in (ad, asp):
            ax.axvspan(0, t1 - t0, color=OPTO_C, alpha=0.40, lw=0)
            ax.axvline(0, color=OPTO_C, lw=1.0)
        ad.plot(x, b['dist_fip'][m], color='#333', lw=0.7)
        ad.axhline(beh_setting(sess, 'shelter_r', 8.0), color=SHELTER_C, lw=0.7, ls='--')
        ad.set_title(f'#{ci + 1}  t={t0:.0f}s', fontsize=7)
        asp.plot(x, b['spd_fip'][m], color='#555', lw=0.7)
        asp.axhline(beh_setting(sess, 'rest_thr', 2.0), color='steelblue', lw=0.6, ls='--')
        asp.axhline(beh_setting(sess, 'move_thr', 3.0), color='#e67c00', lw=0.6, ls='--')
        asp.set_xlabel('Time (s)', fontsize=7)
        if ci == 0:
            ad.set_ylabel('Dist. to shelter (cm)', fontsize=8)
            asp.set_ylabel('Speed (cm/s)', fontsize=8)
    axes[0, 0].set_ylim(bottom=0)            # 모든 열을 그린 뒤 (행끼리 y 공유)
    axes[1, 0].set_ylim(bottom=0)
    plt.tight_layout()
    return fig


ZOOM_PRE_S, ZOOM_POST_S = 5.0, 15.0   # 이벤트 앞 / 뒤 (s) → 20 s
ZOOM_N        = 6                     # 앞에서부터 몇 개
ZOOM_X_STEP   = 5                     # 시간축 눈금 간격 (s)
ZOOM_IN_PER_S = 4.0 / 15.0            # x 축 1 s 의 길이 (인치)
ZOOM_LEFT_IN, ZOOM_RIGHT_IN = 1.10, 0.25   # y 라벨 자리 · 오른쪽 여백 (인치)


def plot_zoom(sess, mode, fi, n_tot, t_c, ev_name):
    t, b = sess['fip_t'], sess['beh']
    chans = sess['channels']
    n_sig = len(chans)
    t0, t1 = t_c - ZOOM_PRE_S, t_c + ZOOM_POST_S
    m = (t >= t0) & (t <= t1)
    if not m.any():
        return None
    x = t[m] - t_c
    fig_w = ZOOM_IN_PER_S * (ZOOM_PRE_S + ZOOM_POST_S) + ZOOM_LEFT_IN + ZOOM_RIGHT_IN
    fig, axes = plt.subplots(n_sig + 2, 1, figsize=(fig_w, 2 + 2 * max(n_sig, 1)), sharex=True,
                             gridspec_kw=dict(height_ratios=[2] * n_sig + [1.2, 1.2], hspace=0.08))
    desc = '  +  '.join(c['label'] for c in chans.values())
    fig.suptitle(f"{sess['session_id']}  [{desc}]  [{ev_name} {fi + 1}/{n_tot}]  {t0:.0f}–{t1:.0f} s",
                 fontsize=14, y=1.01)
    for ax in axes:
        shade_window(ax, sess, t0, t1, origin=t_c, rm_lw=1.6)
        ax.set_xlim(-ZOOM_PRE_S, ZOOM_POST_S)
        ax.xaxis.set_major_locator(plt.MultipleLocator(ZOOM_X_STEP))
        ax.tick_params(axis='y', labelsize=14)
    for i, (k, c) in enumerate(chans.items()):
        axes[i].plot(x, window_zscore(sig_of(sess, k, mode)[m], mode), color=c['color'], lw=0.7)
        axes[i].axhline(0, color='#aaa', lw=0.4, ls=':')
        axes[i].set_ylabel(f"{c['label']}\n({SIG_UNIT[mode]})", fontsize=14, labelpad=8)
    axes[0].legend(handles=event_handles(sess), fontsize=10, frameon=False, bbox_to_anchor=(1.0, 1.0),
                   loc='lower right', ncol=3, handlelength=2.0, handletextpad=0.8)
    ad, asp = axes[n_sig], axes[n_sig + 1]
    ad.plot(x, b['dist_fip'][m], color='#333', lw=0.7)
    ad.set_ylabel('Dist.\n(cm)', fontsize=14, labelpad=8)
    ad.set_ylim(bottom=0)
    asp.plot(x, b['spd_fip'][m], color='#555', lw=0.7)
    asp.set_ylabel('Speed\n(cm/s)', fontsize=14, labelpad=8)
    asp.set_ylim(bottom=0)
    asp.set_xlabel(f'Time from {ev_name.lower()} onset (s)', fontsize=14)
    asp.tick_params(axis='x', labelsize=14)
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=ZOOM_LEFT_IN / fig_w, right=1 - ZOOM_RIGHT_IN / fig_w)   # 축 폭 고정 (tight_layout 대신)
    return fig


ZS_PRE_S, ZS_POST_S = 5.0, 15.0   # 자극 앞 / 뒤 (s)
ZS_N           = 6                # 앞에서부터 몇 개
ZS_FIG_W_IN    = 14.0             # 가로 (인치)
ZS_ROW_UNIT_IN = 0.78             # height_ratios 1 단위 (인치)
ZS_GAP_RATIO   = 0.5              # 블록 사이 빈 행 비율
ZS_X_STEP      = 5                # 시간축 눈금 간격 (s)
ZS_PAD_TOP_IN, ZS_PAD_BOT_IN = 0.85, 0.55


def _ordinal(n):
    suf = 'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')
    return f'{n}{suf}'


def plot_zoom_stack(sess, mode, centers, ev_name, x_mode):
    """x_mode = 'rel' (자극 = 0) | 'abs' (세션 시각)."""
    t, b, e = sess['fip_t'], sess['beh'], sess['evts']
    chans = sess['channels']
    n_sig, n_blk = len(chans), len(centers)
    rows_per, blk_ratios = n_sig + 1, [2] * n_sig + [1.2]
    hr, row0 = [], []
    for bi in range(n_blk):
        if bi:
            hr.append(ZS_GAP_RATIO)
        row0.append(len(hr))
        hr += blk_ratios
    fig_h = ZS_ROW_UNIT_IN * sum(hr) + ZS_PAD_TOP_IN + ZS_PAD_BOT_IN
    fig = plt.figure(figsize=(ZS_FIG_W_IN, fig_h))
    gs = gridspec.GridSpec(len(hr), 1, figure=fig, height_ratios=hr, top=1.0 - ZS_PAD_TOP_IN / fig_h,
                           bottom=ZS_PAD_BOT_IN / fig_h, hspace=0.12)
    desc = '  +  '.join(c['label'] for c in chans.values())
    fig.suptitle(f"{sess['session_id']}  [{desc}]   {ev_name}-aligned  ({n_blk} trials)"
                 + ('   [aligned]' if x_mode == 'rel' else '   [session time]'), fontsize=14, y=1.0 - 0.22 / fig_h)
    ref = None
    for bi, t_c in enumerate(centers):
        t0, t1 = t_c - ZS_PRE_S, t_c + ZS_POST_S
        m = (t >= t0) & (t <= t1)
        origin = t_c if x_mode == 'rel' else 0.0
        x = t[m] - origin
        col = []
        for ri in range(rows_per):
            kw = {}
            if ri:
                kw['sharex'] = col[0]
            if ref is not None:
                kw['sharey'] = ref[ri]
            col.append(fig.add_subplot(gs[row0[bi] + ri, 0], **kw))
        if ref is None:
            ref = col
        for ax in col:
            shade_window(ax, sess, t0, t1, origin=origin)
            ax.set_xlim(t0 - origin, t1 - origin)
            ax.xaxis.set_major_locator(plt.MultipleLocator(ZS_X_STEP))
            ax.tick_params(labelsize=12)
        for si, (k, c) in enumerate(chans.items()):
            col[si].plot(x, window_zscore(sig_of(sess, k, mode)[m], mode), color=c['color'], lw=0.7)
            col[si].axhline(0, color='#aaa', lw=0.4, ls=':')
            col[si].set_ylabel(f"{c['label']}\n({SIG_UNIT[mode]})", fontsize=13, labelpad=8)
            col[si].tick_params(labelbottom=False)
        col[n_sig].plot(x, b['dist_fip'][m], color='#333', lw=0.7)
        col[n_sig].set_ylabel('Dist.\n(cm)', fontsize=13, labelpad=8)
        col[0].set_title(f'{_ordinal(bi + 1)} {ev_name}', fontsize=13, pad=5)
        if bi == n_blk - 1:
            col[n_sig].set_xlabel(f'Time from {ev_name} onset (s)' if x_mode == 'rel' else 'Time (s, session)',
                                  fontsize=13)
        if bi == 0:
            h = event_handles(sess)
            col[0].legend(handles=h, fontsize=11, frameon=False, bbox_to_anchor=(1.0, 1.02), loc='lower right',
                          ncol=len(h), handlelength=1.8, handletextpad=0.6, columnspacing=1.4, borderpad=0.0)
    ref[n_sig].set_ylim(bottom=0)            # 모든 블록을 그린 뒤 (블록끼리 y 공유 → 전체 최대값까지)
    fig.align_ylabels(list(fig.axes))
    return fig


AH_PRE_S, AH_POST_S             = 5.0, 15.0   # threat onset 정렬 창 (s)
AH_ENTRY_PRE_S, AH_ENTRY_POST_S = 2.0, 5.0    # entry 정렬 창 (s)
AH_THREAT_WIN   = (0.0, 10.0)                 # threat onset 그림 아래 패널의 threat 음영 (s)
AH_THREAT_ALPHA = 0.35
AH_BEHAV        = ('dist',)                   # 히트맵 위 행동 패널. ('dist', 'spd') 로 속도 추가
AH_BEHAV_PANELS = {'dist': dict(key='dist_fip', label='Dist.\n(cm)', color='#333333'),
                   'spd':  dict(key='spd_fip', label='Speed\n(cm/s)', color='#e67c00')}
AH_CMAP         = CMAP_BEH                    # state_stack 과 같은 mako
AH_CBAR_INSET   = (1.02, 0.0, 0.03, 1.0)      # colorbar = 히트맵 축 오른쪽에 밀착 [x0, y0, 폭, 높이]
AH_TRIAL_COLOR, AH_TRIAL_LW, AH_TRIAL_ALPHA = '#808080', 0.7, 0.3   # 신호 평균 패널의 trial 별 선
AH_SEM_ALPHA, AH_TRIAL_YPAD = 0.25, 0.15      # SEM 진하기 / 평균 패널 y 여유 (mean ± SEM 범위의 비율)
AH_HEATMAP_RATIO, AH_COL_WIDTH_IN, AH_ROW_UNIT_IN, AH_ROW_GAP_IN = 2.6, 5.0, 0.91, 0.32   # 크기 (인치 고정)
AH_PAD_TOP, AH_PAD_BOT = 0.75, 0.60


def plot_aligned_stack(sess, events, ev_label, mode, ev_color=THREAT_C, behav=AH_BEHAV,
                       pre_s=AH_PRE_S, post_s=AH_POST_S, heat_ratio=None, col_width=None, row_unit=None,
                       scale=1.0, row_gap=None, pad_top=None, threat_win=None, vlim=None, show_trials=True,
                       mean_lw=1.5, threat_alpha=AH_THREAT_ALPHA):
    """채널마다 세로 3단 (위 행동 mean ± SEM / 가운데 신호 히트맵 / 아래 신호 mean ± SEM).
    heat_ratio · col_width · row_unit · row_gap · pad_top 은 크기 (None = AH_ 기본값), scale = 전체 배율,
    vlim = {채널: 값} → 히트맵 색 범위 ±값 고정 (None = |값| 98 백분위수), threat_win = 아래 패널 threat 음영 (s)."""
    t, beh, fs = sess['fip_t'], sess['beh'], sess['fps_fip']
    events = np.asarray(events, float)
    if events.size == 0:
        print(f"  [{sess['session_id']}] {ev_label}: trial 없음 — 건너뜀")
        return None
    chans = sess['channels']
    zs = mode == 'zscore'
    behav = [x for x in behav if x in AH_BEHAV_PANELS]
    beh_ms, t_ax = {}, None
    for x in behav:
        m_, t_ax = event_aligned(beh[AH_BEHAV_PANELS[x]['key']], t, events, pre_s, post_s, fs)
        beh_ms[x] = mean_sem(m_)
    n_tr, n_b, n_sig = len(events), len(behav), len(chans)
    t_step = 5 if pre_s + post_s >= 12 else (2 if pre_s + post_s >= 6 else 1)

    col_of, wr = [], []                       # 채널마다 본그림 칸, 채널 사이 여백 칸
    for si in range(n_sig):
        col_of.append(len(wr))
        wr += [24] + ([5] if si < n_sig - 1 else [])
    hr = [1] * n_b + [AH_HEATMAP_RATIO if heat_ratio is None else heat_ratio, 1.2]
    ru = (AH_ROW_UNIT_IN if row_unit is None else row_unit) * scale
    gap = (AH_ROW_GAP_IN if row_gap is None else row_gap) * scale
    pad_t = (AH_PAD_TOP if pad_top is None else pad_top) * scale
    pad_b = AH_PAD_BOT * scale
    fig_h = ru * sum(hr) + gap * (len(hr) - 1) + pad_t + pad_b
    fig_w = (AH_COL_WIDTH_IN if col_width is None else col_width) * n_sig * scale
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(len(hr), len(wr), figure=fig, height_ratios=hr, width_ratios=wr,
                           top=1.0 - pad_t / fig_h, bottom=pad_b / fig_h,
                           hspace=gap / (ru * sum(hr) / len(hr)), wspace=0.35)
    fig.suptitle(f"{sess['session_id']}   {ev_label}   n={n_tr}", fontsize=13, y=1.0 - 0.24 * pad_t / fig_h)

    main_axes = []
    for si, (k, c) in enumerate(chans.items()):
        c0, ax_top = col_of[si], None
        for bi, x in enumerate(behav):                                   # 위: 행동 mean ± SEM
            spec = AH_BEHAV_PANELS[x]
            ax = fig.add_subplot(gs[bi, c0], **({} if ax_top is None else {'sharex': ax_top}))
            if ax_top is None:
                ax_top = ax
            mu, se = beh_ms[x]
            ax.fill_between(t_ax, mu - se, mu + se, color=spec['color'], alpha=AH_SEM_ALPHA, lw=0)
            ax.plot(t_ax, mu, color=spec['color'], lw=1.5)
            ax.axvline(0, color=ev_color, lw=1.0, ls='--')
            ax.set_ylabel(spec['label'], fontsize=12)
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=10, labelbottom=False)
            if bi == 0:
                ax.set_title(c['label'], fontsize=13, pad=8)
            main_axes.append(ax)

        ax_h = fig.add_subplot(gs[n_b, c0], **({} if ax_top is None else {'sharex': ax_top}))   # 가운데: 히트맵
        if ax_top is None:
            ax_top = ax_h
            ax_h.set_title(c['label'], fontsize=13, pad=8)
        ax_c = ax_h.inset_axes(AH_CBAR_INSET)
        mat, t_ax = event_aligned(sig_of(sess, k, mode), t, events, pre_s, post_s, fs, zscore=zs)
        vmax = float(vlim[k]) if vlim and k in vlim else (
            float(np.nanpercentile(np.abs(mat), 98)) if np.isfinite(mat).any() else 1.0)
        vmax = vmax if vmax > 0 else 1.0
        im = ax_h.imshow(mat, aspect='auto', cmap=AH_CMAP, interpolation='none', vmin=-vmax, vmax=vmax,
                         extent=[t_ax[0], t_ax[-1], mat.shape[0] + .5, .5], origin='upper')
        ax_h.axvline(0, color='white', lw=1.0, ls='--')
        ax_h.set_ylabel('Trial', fontsize=12)
        ax_h.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax_h.tick_params(labelsize=10, labelbottom=False)
        cb = fig.colorbar(im, cax=ax_c)
        cb.set_ticks([-vmax, 0, vmax])
        cb.ax.set_yticklabels([f'{-vmax:.2f}', '0', f'{vmax:.2f}'])
        cb.set_label(SIG_DELTA[mode], fontsize=10)
        cb.ax.tick_params(labelsize=9)

        ax_m = fig.add_subplot(gs[n_b + 1, c0], sharex=ax_top)               # 아래: 신호 mean ± SEM
        if threat_win:
            ax_m.axvspan(threat_win[0], threat_win[1], color=THREAT_C, alpha=threat_alpha, lw=0, zorder=0)
        mu, se = mean_sem(mat)
        draw_tr = show_trials and mat.shape[0] > 0
        if draw_tr:
            ax_m.plot(t_ax, mat.T, color=AH_TRIAL_COLOR, lw=AH_TRIAL_LW, alpha=AH_TRIAL_ALPHA, zorder=1)
        ax_m.fill_between(t_ax, mu - se, mu + se, color=c['color'], alpha=AH_SEM_ALPHA, lw=0, zorder=2)
        ax_m.plot(t_ax, mu, color=c['color'], lw=mean_lw, zorder=3)
        if draw_tr and np.isfinite(mu).any():                                 # y 범위 = mean ± SEM 기준
            lo, hi = float(np.nanmin(mu - se)), float(np.nanmax(mu + se))
            pad = (hi - lo) * AH_TRIAL_YPAD if hi > lo else 1.0
            ax_m.set_ylim(lo - pad, hi + pad)
        ax_m.axvline(0, color=ev_color, lw=1.0, ls='--')
        ax_m.axhline(0, color='#999999', lw=0.4, ls=':')
        ax_m.set_xlabel(f'Time from {ev_label.lower()} (s)', fontsize=12)
        ax_m.set_ylabel(SIG_UNIT[mode], fontsize=12)
        ax_m.tick_params(labelsize=10)
        ax_top.set_xlim(t_ax[0], t_ax[-1])
        ax_top.xaxis.set_major_locator(plt.MultipleLocator(t_step))
        main_axes += [ax_h, ax_m]
    fig.align_ylabels(main_axes)
    if threat_win:
        ax_m.legend(handles=[mpatches.Patch(color=THREAT_C, alpha=0.6, label='Threat')], fontsize=9,
                    frameon=False, bbox_to_anchor=(1.01, 1.0), loc='upper left', handlelength=1.1,
                    handleheight=0.9, handletextpad=0.4, borderpad=0.0, borderaxespad=0.2)
    return fig


MZ_WIN = (-1.0, 3.0)   # 보여줄 구간 (s) — onset · offset 공통


def plot_mean_zoom(sess, events, ev_label, mode, ev_color=THREAT_C, off_events=None, off_label=None,
                   zoom=MZ_WIN, col_width=1.5, row_unit=0.65, scale=1.5625, pad_top=0.45,
                   threat_win=AH_THREAT_WIN, threat_alpha=0.15, mean_lw=1.0, show_trials=True):
    t, fs = sess['fip_t'], sess['fps_fip']
    events = np.asarray(events, float)
    if events.size == 0:
        return None
    chans = sess['channels']
    zs = mode == 'zscore'
    has_off = off_events is not None
    if has_off:
        off_events = np.asarray(off_events, float)
        ok_off = np.isfinite(off_events)
        has_off = bool(ok_off.any())
    panels = [(ev_label, events, np.ones(events.size, bool), threat_win)]       # (이름, 이벤트, 쓸 trial, 음영)
    if has_off:
        panels.append((off_label or 'Offset', off_events, ok_off,
                       (threat_win[0] - threat_win[1], 0.0) if threat_win else None))
    n_pan, n_sig = len(panels), len(chans)
    col_of, wr = [], []
    for si in range(n_sig):
        col_of.append(len(wr))
        wr += [24] + ([7] if si < n_sig - 1 else [])
    panel_h, row_gap = 1.2 * row_unit * scale, 0.42 * scale
    pad_t, pad_b = pad_top * scale, AH_PAD_BOT * scale
    fig_h = panel_h * n_pan + row_gap * (n_pan - 1) + pad_t + pad_b
    fig_w = col_width * scale * sum(wr) / 24
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(n_pan, len(wr), figure=fig, width_ratios=wr, top=1.0 - pad_t / fig_h,
                           bottom=pad_b / fig_h, hspace=row_gap / panel_h, wspace=0.0)
    n_txt = f'n={events.size}' if not has_off or ok_off.all() else f'n={events.size} / {int(ok_off.sum())}'
    fig.suptitle(f"{sess['session_id']}   {' / '.join(p[0] for p in panels)}   {n_txt}",
                 fontsize=13, y=1.0 - 0.24 * pad_t / fig_h)
    axes = []
    for si, (k, c) in enumerate(chans.items()):
        sig = sig_of(sess, k, mode)
        base, _ = event_aligned(sig, t, events, AH_PRE_S, AH_POST_S, fs)       # z 기준 = onset 창
        with np.errstate(all='ignore'):
            mu_b = np.nanmean(base, axis=1, keepdims=True)
            sd_b = np.nanstd(base, axis=1, keepdims=True)
        sd_b[~(sd_b > 0)] = np.nan
        ax0, lims = None, []
        for pi, (lab, evs, use, win) in enumerate(panels):
            ax = fig.add_subplot(gs[pi, col_of[si]], **({} if ax0 is None else {'sharey': ax0}))
            mat, t_ax = event_aligned(sig, t, evs[use], AH_PRE_S, AH_POST_S, fs)
            if zs:
                mat = (mat - mu_b[use]) / sd_b[use]
            keep = (t_ax >= zoom[0] - 1e-9) & (t_ax <= zoom[1] + 1e-9)
            mat, t_ax = mat[:, keep], t_ax[keep]
            if win:
                ax.axvspan(win[0], win[1], color=THREAT_C, alpha=threat_alpha, lw=0, zorder=0)
            mu, se = mean_sem(mat)
            draw_tr = show_trials and mat.shape[0] > 0
            if draw_tr:
                ax.plot(t_ax, mat.T, color=AH_TRIAL_COLOR, lw=AH_TRIAL_LW, alpha=AH_TRIAL_ALPHA, zorder=1)
            ax.fill_between(t_ax, mu - se, mu + se, color=c['color'], alpha=AH_SEM_ALPHA, lw=0, zorder=2)
            ax.plot(t_ax, mu, color=c['color'], lw=mean_lw, zorder=3)
            ax.axvline(0, color=ev_color, lw=1.0, ls='--')
            ax.axhline(0, color='#999999', lw=0.4, ls=':')
            ax.set_xlim(zoom)
            ax.xaxis.set_major_locator(plt.MultipleLocator(1))
            ax.set_xlabel(f'Time from {lab.lower()} (s)', fontsize=12)
            ax.set_ylabel(SIG_UNIT[mode], fontsize=12)
            ax.tick_params(labelsize=10)
            if pi == 0:
                ax0 = ax
                ax.set_title(c['label'], fontsize=13, pad=8)
            if draw_tr and np.isfinite(mu).any():
                lims += [float(np.nanmin(mu - se)), float(np.nanmax(mu + se))]
            axes.append(ax)
        if lims:
            lo, hi = min(lims), max(lims)
            pad = (hi - lo) * AH_TRIAL_YPAD if hi > lo else 1.0
            ax0.set_ylim(lo - pad, hi + pad)
    fig.align_ylabels(axes)
    if threat_win:
        axes[(n_sig - 1) * n_pan].legend(handles=[mpatches.Patch(color=THREAT_C, alpha=0.6, label='Threat')],
                                         fontsize=9, frameon=False, bbox_to_anchor=(1.01, 1.0), loc='upper left',
                                         handlelength=1.1, handleheight=0.9, handletextpad=0.4, borderpad=0.0,
                                         borderaxespad=0.2)
    return fig


EXF2F_SEGMENTS = [('threat_on', -1.0, 1.3),     # (정렬 기준, 앞, 뒤) s
                  ('shelter_in', -0.5, 4.0),
                  ('threat_off', -2.5, 2.0)]
EXF2F_MODES = ('zscore',)            # 이 그림을 그릴 단위 (dF/F 도 보려면 FIG_SIGNAL_MODES)
EXF2F_BIN_S = 0.1                    # bin 폭 (s). None = bin 없이 FIP 샘플 그대로
EXF2F_REQUIRE_STAY_AT_OFF = True     # threat 이 끝날 때 shelter 안에 있는 trial 만
EXF2F_EV_NAME = {'threat_on': 'Threat on', 'shelter_in': 'Shelter-In', 'threat_off': 'Threat off'}
EXF2F_XLABEL = {'threat_on': 'Time from\nthreat onset (s)', 'shelter_in': 'Time from shelter-in (s)',
                'threat_off': 'Time from threat offset (s)'}


def exf2f_trials(sess):
    """threat entry 마다 (threat onset, shelter-in, threat offset) → (n, 3). classify_states 의
    threat_onset · threat_entry · threat_end 는 같은 순서 (threat 하나에 하나씩)."""
    st0 = sess['states']
    rows = []
    for a, e_on, b in zip(st0['threat_onset'], st0['threat_entry'], st0['threat_end']):
        if not (b > a) or e_on >= b:                    # 종료 시각 없음 / threat 이 끝난 뒤 들어감
            continue
        stay_end = entry_stays(sess, [e_on])[0][1]
        if EXF2F_REQUIRE_STAY_AT_OFF and not (stay_end >= b):
            continue
        rows.append((a, e_on, b))
    return np.array(rows, float).reshape(-1, 3)


def exf2f_bin(mat, t_ax, bin_s):
    if not bin_s:
        return mat, t_ax
    idx = np.floor((t_ax - t_ax[0]) / bin_s + 1e-9).astype(int)
    nb = idx.max() + 1
    out = np.full((mat.shape[0], nb), np.nan)
    for b in range(nb):
        with np.errstate(all='ignore'):
            out[:, b] = np.nanmean(mat[:, idx == b], axis=1)
    return out, t_ax[0] + (np.arange(nb) + 0.5) * bin_s


def plot_exf2f(sess, trials, mode, seg_unit=0.55, row_h=1.6, bar_h=0.45):
    """채널마다 한 줄, 줄마다 세 구간. seg_unit = 1 s 당 가로 (인치), row_h · bar_h = 줄 · 맨 위 막대 높이 (인치)."""
    t, fs, chans = sess['fip_t'], sess['fps_fip'], sess['channels']
    col = {'threat_on': 0, 'shelter_in': 1, 'threat_off': 2}
    data = {}
    for k in chans:
        segs = [event_aligned(sig_of(sess, k, mode), t, trials[:, col[ev]], -a, b, fs) for ev, a, b in EXF2F_SEGMENTS]
        if mode == 'zscore':                            # trial 마다 세 구간을 합친 샘플 기준
            allv = np.hstack([m for m, _ in segs])
            with np.errstate(all='ignore'):
                mu = np.nanmean(allv, axis=1, keepdims=True)
                sd = np.nanstd(allv, axis=1, keepdims=True)
            sd[~(sd > 0)] = np.nan
            segs = [((m - mu) / sd, g) for m, g in segs]
        data[k] = [exf2f_bin(m, g, EXF2F_BIN_S) for m, g in segs]

    durs = [b - a for _, a, b in EXF2F_SEGMENTS]
    wr = []
    for i, d in enumerate(durs):
        wr += [d] + ([0.12 * max(durs)] if i < len(durs) - 1 else [])
    n_sig = len(chans)
    pad_l, pad_r, pad_t, pad_b = 0.85, 0.25, 0.55, 0.75
    fig_w = seg_unit * sum(wr) + pad_l + pad_r
    fig_h = bar_h + row_h * n_sig + 0.35 * (n_sig - 1) + pad_t + pad_b
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(1 + n_sig, len(wr), figure=fig, width_ratios=wr, height_ratios=[bar_h] + [row_h] * n_sig,
                           left=pad_l / fig_w, right=1 - pad_r / fig_w, top=1 - pad_t / fig_h,
                           bottom=pad_b / fig_h, wspace=0.0, hspace=0.35 / row_h)
    fig.suptitle(f"{sess['session_id']}   Threat → Shelter   n={len(trials)}", fontsize=11, y=1 - 0.2 * pad_t / fig_h)
    seg_axes = []
    for ri, (k, c) in enumerate(chans.items()):
        row = []
        for si, (ev, a, b) in enumerate(EXF2F_SEGMENTS):
            ax = fig.add_subplot(gs[1 + ri, 2 * si], **({'sharey': row[0]} if row else {}))
            m, tb = data[k][si]
            mu, se = mean_sem(m)
            ax.errorbar(tb, mu, yerr=se, color=c['color'], lw=1.0, elinewidth=0.8, capsize=0)
            ax.axvline(0, color='k', lw=0.8, ls='--')
            ax.set_xlim(a, b)
            ax.xaxis.set_major_locator(plt.MultipleLocator(1))
            ax.tick_params(labelsize=8)
            if si == 0:
                ax.set_ylabel(f"{c['label']}\n{SIG_UNIT[mode]}", fontsize=9)
            else:
                ax.spines['left'].set_visible(False)
                ax.tick_params(left=False, labelleft=False)
            if ri == n_sig - 1:
                ax.set_xlabel(EXF2F_XLABEL[ev], fontsize=9)
            else:
                ax.tick_params(labelbottom=False)
            row.append(ax)
        seg_axes.append(row)

    def fx(si, x):                                      # 구간 si 의 시간 x → figure 가로 좌표
        ax = seg_axes[0][si]
        p, (a, b) = ax.get_position(), ax.get_xlim()
        return p.x0 + (x - a) / (b - a) * p.width

    axb = fig.add_subplot(gs[0, :])                     # 맨 위 Threat / Shelter 막대 (구간 사이 여백을 건너 이어짐)
    axb.set_xlim(0, 1); axb.set_ylim(0, 2); axb.axis('off')
    pb = axb.get_position()
    to_b = lambda X: (X - pb.x0) / pb.width
    x_on, x_in, x_off = to_b(fx(0, 0)), to_b(fx(1, 0)), to_b(fx(2, 0))
    x_end = to_b(fx(2, EXF2F_SEGMENTS[2][2]))
    axb.add_patch(mpatches.Rectangle((x_on, 0.9), x_off - x_on, 0.5, color=THREAT_C, alpha=0.6, lw=0))
    axb.add_patch(mpatches.Rectangle((x_in, 0.3), x_end - x_in, 0.5, color=SHELTER_C, alpha=0.6, lw=0))
    axb.text((x_on + x_off) / 2, 1.15, 'Threat', ha='center', va='center', fontsize=8)
    axb.text((x_in + x_end) / 2, 0.55, 'Shelter', ha='center', va='center', fontsize=8)
    for ev, x in (('threat_on', x_on), ('shelter_in', x_in), ('threat_off', x_off)):
        axb.plot(x, 1.55, marker='v', color='k', ms=4, clip_on=False)
        axb.text(x, 1.75, EXF2F_EV_NAME[ev], ha='center', va='bottom', fontsize=9, style='italic', clip_on=False)
    return fig


EG_PRE_S, EG_POST_S = 5.0, 10.0   # entry 앞 / 뒤 (s)
EG_N_COL       = 4                # 한 줄에 놓을 entry 수
EG_FIG_W_IN    = 14.0             # 가로 (인치)
EG_ROW_UNIT_IN = 0.55             # 블록 안 height_ratios 1 단위 (인치)
EG_BLK_GAP_IN  = 0.70             # 블록 줄 사이 (인치)
EG_PAD_TOP_IN, EG_PAD_BOT_IN = 1.00, 0.60
EG_X_STEP      = 5


def grid_entries(sess, kind='all'):
    """격자 · 선택 창에 쓰는 entry 목록 [(entry, stay 끝, stay 길이)] — 창 안에 FIP 샘플이 없는 entry 는 뺀다."""
    t = sess['fip_t']
    return [e for e in entry_stays(sess, entry_times(sess, kind))
            if np.any((t >= e[0] - EG_PRE_S) & (t <= e[0] + EG_POST_S))]


def plot_entry_grid(sess, entries, ev_label, mode):
    t, b, e = sess['fip_t'], sess['beh'], sess['evts']
    chans = sess['channels']
    n_sig, n_ent = len(chans), len(entries)
    n_row = int(np.ceil(n_ent / EG_N_COL))
    rows_per, blk_ratios = n_sig + 1, [2] * n_sig + [1.2]
    blk_h = EG_ROW_UNIT_IN * sum(blk_ratios)
    fig_h = n_row * blk_h + (n_row - 1) * EG_BLK_GAP_IN + EG_PAD_TOP_IN + EG_PAD_BOT_IN
    fig = plt.figure(figsize=(EG_FIG_W_IN, fig_h))
    outer = gridspec.GridSpec(n_row, EG_N_COL, figure=fig, top=1.0 - EG_PAD_TOP_IN / fig_h,
                              bottom=EG_PAD_BOT_IN / fig_h, left=0.07, right=0.99,
                              hspace=EG_BLK_GAP_IN / blk_h, wspace=0.16)
    desc = '  +  '.join(c['label'] for c in chans.values())
    fig.suptitle(f"{sess['session_id']}  [{desc}]   {ev_label}  n={n_ent}  ({sess['entry']} stay)",
                 fontsize=14, y=1.0 - 0.25 / fig_h)
    ref, first_col = None, []
    for fi, (t_on, t_off, stay) in enumerate(entries):
        r, cc = divmod(fi, EG_N_COL)
        t0, t1 = t_on - EG_PRE_S, t_on + EG_POST_S
        m = (t >= t0) & (t <= t1)
        x = t[m] - t_on
        inner = gridspec.GridSpecFromSubplotSpec(rows_per, 1, subplot_spec=outer[r, cc],
                                                 height_ratios=blk_ratios, hspace=0.08)
        axes = []
        for ri in range(rows_per):
            kw = {}
            if ri:
                kw['sharex'] = axes[0]
            if ref is not None and ri == n_sig:                    # 거리만 블록끼리 y 공유
                kw['sharey'] = ref[ri]
            axes.append(fig.add_subplot(inner[ri], **kw))
        if ref is None:
            ref = axes
        for ax in axes:
            shade_window(ax, sess, t0, t1, origin=t_on)
            ax.axvline(0, color='k', lw=1.0, ls='--')
            ax.set_xlim(-EG_PRE_S, EG_POST_S)
            ax.xaxis.set_major_locator(plt.MultipleLocator(EG_X_STEP))
            ax.tick_params(labelsize=10, labelleft=True)
        for si, (k, c) in enumerate(chans.items()):
            axes[si].plot(x, window_zscore(sig_of(sess, k, mode)[m], mode), color=c['color'], lw=0.7)
            axes[si].axhline(0, color='#aaa', lw=0.4, ls=':')
            if cc == 0:
                axes[si].set_ylabel(f"{c['label']}\n({SIG_UNIT[mode]})", fontsize=11, labelpad=6)
        ad = axes[n_sig]
        ad.plot(x, b['dist_fip'][m], color='#333', lw=0.7)
        if cc == 0:
            ad.set_ylabel('Dist.\n(cm)', fontsize=11, labelpad=6)
            first_col += axes
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        for t_rm in e['shelter_rm']:                               # 보라 점선 이름표 (블록 안)
            if t0 <= t_rm <= t1:
                x_rm = t_rm - t_on
                right = x_rm < (EG_POST_S - EG_PRE_S) / 2
                axes[0].text(x_rm + (0.3 if right else -0.3), 0.96, 'Shelter removed',
                             transform=axes[0].get_xaxis_transform(), color=REMOVE_C, fontsize=8, va='top',
                             ha='left' if right else 'right')
        axes[0].set_title(f'#{fi + 1}   t={t_on:.0f} s   stay={stay:.1f} s', fontsize=10, pad=3)
        if fi + EG_N_COL >= n_ent:
            ad.set_xlabel(f'Time from {ev_label.lower()} (s)', fontsize=11)
    ref[n_sig].autoscale(axis='y')
    ref[n_sig].set_ylim(bottom=0)
    h = event_handles(sess) + [Line2D([0], [0], color='k', ls='--', lw=1, label=ev_label)]
    fig.legend(handles=h, fontsize=10, frameon=False, loc='upper right', bbox_to_anchor=(0.99, 1.0 - 0.55 / fig_h),
               ncol=len(h), handlelength=2.0, handletextpad=0.6, columnspacing=1.4)
    fig.align_ylabels(first_col)
    return fig


PICK_ENTRIES = None                  # None → 세션마다 선택 창 / {'세션 ID 또는 앞부분': [번호, ...]} → 창 없이 그 번호만
PICK_PRE_S, PICK_POST_S = 5.0, 10.0  # 구간 기본값 (창에서 바꿀 수 있음)
PICK_W_IN, PICK_UNIT_IN = 5.0, 0.75  # 그림 가로 (인치) / height_ratios 1 단위 (인치)


def pick_x_step(span):
    return 1 if span <= 6 else 2 if span <= 12 else 5 if span <= 40 else 10


def ask_entries_window(sess, entries, pre0, post0):
    """entry 목록 + 구간 입력 창 → (번호 리스트, pre_s, post_s). 취소 / 창 닫기 → ([], pre0, post0)."""
    r = U.tk_root()
    win = tk.Toplevel(r)
    win.title('Shelter entry · 구간 선택')
    win.attributes('-topmost', True)
    win.after(500, lambda: win.attributes('-topmost', False))     # 처음만 맨 앞 → 창을 연 채로 그림을 볼 수 있게
    tk.Label(win, text=f"{sess['session_id']}\n그릴 shelter entry 를 고르고 구간을 정하세요",
             font=('Malgun Gothic', 11, 'bold')).pack(padx=20, pady=(14, 2))
    tk.Label(win, text=f'번호 = entry_grid 그림의 #번호   (전체 {len(entries)}개)',
             font=('Malgun Gothic', 9), fg='gray').pack(padx=20, pady=(0, 8))
    frm = tk.Frame(win); frm.pack(padx=20, fill='both', expand=True)
    sb = tk.Scrollbar(frm, orient='vertical')
    lb = tk.Listbox(frm, selectmode=tk.MULTIPLE, font=('Consolas', 10), width=52,
                    height=min(max(len(entries), 5), 20), yscrollcommand=sb.set, exportselection=False,
                    activestyle='none', selectbackground='#4a7fd4')
    sb.config(command=lb.yview)
    lb.pack(side='left', fill='both', expand=True); sb.pack(side='right', fill='y')
    lb.insert('end', f"{'#':>3}  {'entry (s)':>9}  {'mm:ss':>6}  {'stay (s)':>8}  state")
    lb.itemconfig(0, fg='gray', selectbackground='white', selectforeground='gray')
    for i, (t_on, _, stay) in enumerate(entries, 1):
        mm, ss = divmod(int(round(t_on)), 60)
        lb.insert('end', f'{i:>3}  {t_on:>9.1f}  {mm:>3}:{ss:02d}  {stay:>8.1f}  {entry_kind(sess, t_on)}')
    lb.bind('<<ListboxSelect>>', lambda ev: lb.selection_clear(0))   # 머리줄은 선택 안 됨
    wf = tk.Frame(win); wf.pack(padx=20, pady=(10, 0))
    tk.Label(wf, text='구간   entry 앞').pack(side='left')
    pre_var, post_var = tk.StringVar(value=f'{pre0:g}'), tk.StringVar(value=f'{post0:g}')
    tk.Entry(wf, textvariable=pre_var, width=6, justify='right').pack(side='left', padx=(4, 2))
    tk.Label(wf, text='s   ~   뒤').pack(side='left')
    tk.Entry(wf, textvariable=post_var, width=6, justify='right').pack(side='left', padx=(4, 2))
    tk.Label(wf, text='s').pack(side='left')
    msg = tk.Label(win, text='예) 앞 2 · 뒤 3 → −2 ~ 3 s', fg='gray'); msg.pack(pady=(2, 0))
    res = {'nums': [], 'pre': pre0, 'post': post0}

    def on_ok():
        try:
            pre, post = float(pre_var.get()), float(post_var.get())
        except ValueError:
            msg.config(text='구간은 숫자로 적어 주세요', fg='red'); return
        if pre < 0 or post < 0 or pre + post <= 0:
            msg.config(text='앞 · 뒤는 0 이상, 합은 0 보다 커야 합니다', fg='red'); return
        res.update(nums=[i for i in lb.curselection() if i > 0], pre=pre, post=post)
        win.destroy()

    bf = tk.Frame(win); bf.pack(pady=12)
    tk.Button(bf, text='전체 선택', width=10, command=lambda: lb.selection_set(1, 'end')).pack(side='left', padx=4)
    tk.Button(bf, text='전체 해제', width=10, command=lambda: lb.selection_clear(0, 'end')).pack(side='left', padx=4)
    tk.Button(bf, text='확인', width=10, command=on_ok).pack(side='left', padx=4)
    win.wait_window()
    r.destroy()
    return res['nums'], res['pre'], res['post']


def plot_pick_entry(sess, num, entry, pre_s, post_s, mode, ev_label='Shelter entry'):
    t, b = sess['fip_t'], sess['beh']
    chans = sess['channels']
    n_sig = len(chans)
    t_on, _, stay = entry
    t0, t1 = t_on - pre_s, t_on + post_s
    m = (t >= t0) & (t <= t1)
    if not m.any():
        print(f'  #{num}: 구간 안에 FIP 샘플 없음 — 건너뜀')
        return None
    x = t[m] - t_on
    ratios = [2] * n_sig + [1.2]
    pad_top, pad_bot = 0.80, 0.50
    fig_h = PICK_UNIT_IN * sum(ratios) + pad_top + pad_bot
    fig = plt.figure(figsize=(PICK_W_IN, fig_h))
    gs = gridspec.GridSpec(n_sig + 1, 1, figure=fig, height_ratios=ratios, top=1.0 - pad_top / fig_h,
                           bottom=pad_bot / fig_h, left=0.17, right=0.97, hspace=0.10)
    axes = [fig.add_subplot(gs[0])]
    axes += [fig.add_subplot(gs[i], sharex=axes[0]) for i in range(1, n_sig + 1)]
    fig.suptitle(f"{sess['session_id']}   {ev_label} #{num} ({entry_kind(sess, t_on)})\n"
                 f"t={t_on:.0f} s   stay={stay:.1f} s   window −{pre_s:g} ~ {post_s:g} s",
                 fontsize=10, y=1.0 - 0.08 / fig_h, va='top')
    seen = set()
    for ax in axes:
        shade_window(ax, sess, t0, t1, origin=t_on, seen=seen)
        ax.axvline(0, color='k', lw=1.0, ls='--')
        ax.set_xlim(-pre_s, post_s)
        ax.xaxis.set_major_locator(plt.MultipleLocator(pick_x_step(pre_s + post_s)))
        ax.tick_params(labelsize=9)
    for si, (k, c) in enumerate(chans.items()):
        axes[si].plot(x, window_zscore(sig_of(sess, k, mode)[m], mode), color=c['color'], lw=0.9)
        axes[si].axhline(0, color='#aaa', lw=0.4, ls=':')
        axes[si].set_ylabel(f"{c['label']}\n({SIG_UNIT[mode]})", fontsize=10)
        axes[si].tick_params(labelbottom=False)
    ad = axes[n_sig]
    ad.plot(x, b['dist_fip'][m], color='#333', lw=0.9)
    ad.set_ylim(bottom=0)
    ad.set_ylabel('Dist.\n(cm)', fontsize=10)
    ad.set_xlabel(f'Time from {ev_label.lower()} (s)', fontsize=10)
    h = event_handles(sess, seen=seen, opto_label='Opto') + [Line2D([0], [0], color='k', ls='--', lw=1, label='Entry')]
    fig.legend(handles=h, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.57, 1.0 - 0.50 / fig_h),
               ncol=len(h), handlelength=1.6, handletextpad=0.4, columnspacing=1.0)
    fig.align_ylabels(axes)
    return fig

