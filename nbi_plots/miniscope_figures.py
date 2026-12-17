"""Miniscope 그림. 읽는 파일은 <세션 폴더>/Analysis/miniscope_analysis/<sid>_mini_* 뿐이다."""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pipeline_utils as U
from pipeline_utils import MINI_SUBDIR, save_pdf, session_id_of
from scipy.stats import ttest_1samp

from .settings import *

MINI_TIERS          = ('accepted', 'review')   # 쓸 등급. 엄격하게 보려면 ('accepted',)
MINI_EXCLUDE_CELLS  = {                        # 뺄 세포 번호 (cell_map 의 번호). {'세션 ID 또는 앞부분': [번호, ...]}
    # '10371_2026-11-10': [114],
}
MINI_EXCLUDE_MOTION_SUSPECT = False            # True = 전처리가 움직임 의심으로 표시한 세포를 모두 뺌

# ── 이벤트 정렬 ───────────────────────────────────────────────────────────
MINI_EVENTS          = ('Threat',)             # timeline_events 의 이벤트 이름
MINI_PRE_S, MINI_POST_S   = 10.0, 20.0              # 그림 구간 (이벤트 시작 기준 s)
MINI_BASE_WIN        = (-10.0, -2.0)           # trial 마다 빼는 기준 구간
MINI_RESP_WIN        = (0.0, 10.0)             # 반응 크기 = 이 구간 평균
MINI_MOTION_FRAC_MAX = 0.05                    # 그림 구간에서 움직임 프레임이 이보다 많으면 '움직임 trial'
MINI_MIN_TRIALS_STAT = 5                       # trial 이 이보다 적으면 검정하지 않음
MINI_SPLIT_EVENT     = 'Shelter Remove'        # 이 이벤트 전후로 trial 을 나눠 비교

# ── 그림 ─────────────────────────────────────────────────────────────────
MINI_Z_LIM          = 3.0                      # 히트맵 색 범위 (±z)
MINI_OVERVIEW_BIN_S = 1.0                      # 세션 히트맵의 시간 칸
MINI_TRACE_N        = 30                       # mini_traces 에 그릴 세포 수
MINI_TRACE_RANGE_S  = None                     # mini_traces 의 시간 범위 (시작, 끝) s. None = 세션 전체
MINI_TOP_N          = 4                        # mini_top_cells: 증가 · 감소 세포를 각각 몇 개씩
UP, DOWN, EVENT_COLOR, MOTION_COLOR = '#c0392b', '#2c6fad', '#e08a00', '#e58fa3'


def load_mini_session(path):
    sid, folder = session_id_of(path), os.path.join(path, MINI_SUBDIR)
    def f(suffix):
        p = os.path.join(folder, f'{sid}{suffix}')
        return p if os.path.isfile(p) else sorted(glob.glob(os.path.join(glob.escape(folder), f'*{suffix}')))[0]
    d = np.load(f('_mini_preprocessed.npz')); cells = pd.read_csv(f('_mini_cells.csv'), encoding='utf-8-sig')
    with open(f('_mini_params.json'), encoding='utf-8') as fh:
        info = json.load(fh)
    assert (d['cell_id'] == cells['cell_id']).all(), 'npz 와 cells.csv 의 세포가 다름 → 5_Miniscope_preprocessing Cell 9 를 다시 실행하세요'
    drop = {c for k, v in MINI_EXCLUDE_CELLS.items() if sid.startswith(k) for c in v}
    keep = cells['tier'].isin(MINI_TIERS) & ~cells['cell_id'].isin(drop)
    if MINI_EXCLUDE_MOTION_SUSPECT:
        keep &= ~cells['motion_suspect']
    if not keep.any():
        raise ValueError(f'{sid}: 남은 세포가 없습니다 (MINI_TIERS · MINI_EXCLUDE_CELLS 확인)')
    k = keep.to_numpy(); cells = cells[k].reset_index(drop=True)
    S = dict(sid=sid, path=path, info=info, cells=cells, events=pd.read_csv(f('_mini_events.csv'), encoding='utf-8-sig'), t=d['time_s'], z=d['z'][k], A=d['A'][k],
             motion=d['motion'], shifts=d['shifts'], bg=d['cn_pnr'], ds=int(d['ds']), out=U.out_dir_of(path, os.path.join('Analysis', PLOT_SUBDIR)))
    # 세포 위치 (자른 화면 안의 센서 px)
    S['xy'] = np.c_[cells['x_px_sensor'] - d['crop'][2], cells['y_px_sensor'] - d['crop'][0]]
    S['r'] = 0.8 * np.sqrt(cells['area_px_fullres'].to_numpy() / np.pi) + 2
    print(f"{sid}: 세포 {len(cells)}/{len(k)}개 (accepted {(cells.tier == 'accepted').sum()} + review {(cells.tier == 'review').sum()}), 설정 {info['tag']}, "
          f"{(S['t'][-1] - S['t'][0]) / 60:.1f} 분, 움직임 {S['motion'].mean():.1%}, 이벤트 {S['events']['event'].value_counts().to_dict()}")
    qf = os.path.join(folder, f'{sid}_mini_qc.json')
    if os.path.isfile(qf):
        with open(qf, encoding='utf-8') as fh:
            q = json.load(fh)
        bad = [f"{r['item']} {r['value']} ({r['status']})" for r in q['rows'] if r['status'] in ('주의', '중단')]
        print(f"   QC 【{q['decision']}】 " + (' · '.join(bad) or '모두 통과'))
    else:
        print('   QC 결과 없음 → 5_Miniscope_preprocessing Cell 10')
    if not info['clock'].get('aligned'):
        print('   ⚠ 행동 시간에 맞추지 못한 세션 — 이벤트 정렬 그림은 건너뜀')
    return S

def save_fig(fig, S, name):
    p = os.path.join(S['out'], f"{S['sid']}_mini_{name}.png")
    fig.savefig(p, dpi=200, bbox_inches='tight'); SAVE_PDF and save_pdf(fig, p)
    print(f'  saved: {p}')
    plt.show() if SHOW_FIGS else plt.close(fig)

def runs(mask):
    """True 구간의 (시작, 끝) 번호."""
    e = np.diff(np.r_[0, np.asarray(mask, int), 0]); return list(zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0] - 1))

def mark_events(ax, S, label=False):
    """이벤트 표시: 길이가 있으면 띠, 한 시점이면 점선."""
    for r in S['events'].itertuples():
        if not r.in_recording:
            continue
        if pd.notna(r.end_s):
            ax.axvspan(r.start_s, r.end_s, color=EVENT_COLOR, alpha=.3, lw=0)
        else:
            ax.axvline(r.start_s, color='k', ls='--', lw=.9)
        if label:
            ax.text(r.start_s, 1.02, r.event, transform=ax.get_xaxis_transform(), fontsize=6, rotation=35, ha='left', va='bottom')

def draw_map(ax, S, colors, numbers=False):
    h, w = S['bg'].shape; ds = S['ds']
    ax.imshow(S['bg'], cmap='gray', vmax=np.percentile(S['bg'], 99.8), extent=(-.5, w * ds - .5, h * ds - .5, -.5))
    for (x, y), r, c, tier, cid in zip(S['xy'], S['r'], colors, S['cells']['tier'], S['cells']['cell_id']):
        ax.add_patch(plt.Circle((x, y), r, fill=False, ec=c, lw=1.1, ls='-' if tier == 'accepted' else (0, (2, 1.2))))
        if numbers:
            ax.text(x + r * .7, y - r * .7, str(cid), color='w', fontsize=4.5)
    ax.set_xticks([]); ax.set_yticks([])


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.clip(np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1], 0, 1)
    return q

def peri_event(S, name):
    """이벤트 하나의 정렬 결과. 쓸 trial 이 없으면 None."""
    ev = S['events']; ev = ev[ev['event'] == name]
    if not S['info']['clock'].get('aligned') or ev.empty:
        print(f"{S['sid']}: '{name}' 없음 또는 시간 정렬 안 됨 — 건너뜀"); return None
    t, dt = S['t'], float(np.median(np.diff(S['t'])))
    ok = (ev['start_s'] - MINI_PRE_S >= t[0]) & (ev['start_s'] + MINI_POST_S <= t[-1])
    if (~ok).any():
        print(f"{S['sid']}: 녹화 구간을 벗어난 {name} {(~ok).sum()}개 제외 ({ev.loc[~ok, 'start_s'].round(1).tolist()} s)")
    ev = ev[ok].reset_index(drop=True)
    if ev.empty:
        return None
    on = ev['start_s'].to_numpy(); close = np.nonzero(np.diff(on) < MINI_PRE_S + MINI_POST_S)[0] + 2
    if len(close):
        print(f"{S['sid']}: 앞 {name} 의 그림 구간과 겹치는 trial {close.tolist()} — 기준 구간에 앞 반응이 남아 있을 수 있음")
    rel = np.arange(-round(MINI_PRE_S / dt), round(MINI_POST_S / dt) + 1) * dt
    z = np.stack([[np.interp(o + rel, t, x) for o in on] for x in S['z']])                   # 세포 × trial × 시간
    win = lambda w: (rel >= w[0]) & (rel < w[1])
    z -= z[:, :, win(MINI_BASE_WIN)].mean(2, keepdims=True); resp = z[:, :, win(MINI_RESP_WIN)].mean(2)
    frac = np.array([S['motion'][slice(*np.searchsorted(t, [o - MINI_PRE_S, o + MINI_POST_S]))].mean() for o in on]); clean = frac <= MINI_MOTION_FRAC_MAX
    n = len(on); c = S['cells'][['cell_id', 'tier', 'motion_suspect']].copy()
    c['mean_response'] = resp.mean(1); c['sem'] = resp.std(1, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    c['same_sign_fraction'] = (np.sign(resp) == np.sign(resp.mean(1, keepdims=True))).mean(1)
    c['mean_clean'] = resp[:, clean].mean(1) if clean.any() else np.nan
    c['p'] = ttest_1samp(resp, 0, axis=1).pvalue if n >= MINI_MIN_TRIALS_STAT else np.nan
    c['q'] = bh_fdr(c['p']) if n >= MINI_MIN_TRIALS_STAT else np.nan
    dur = float((ev['end_s'] - ev['start_s']).median())
    tr = pd.DataFrame(dict(trial=np.arange(1, n + 1), start_s=on, end_s=ev['end_s'], motion_fraction=frac, motion_trial=~clean, population_mean=resp.mean(0)))
    base = os.path.join(S['out'], f"{S['sid']}_mini_{name.replace(' ', '_')}")
    c.round(5).to_csv(base + '_cells.csv', index=False, encoding='utf-8-sig'); tr.round(4).to_csv(base + '_trials.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(base + '_peri_event.npz', rel_s=rel, z=z.astype(np.float32), response=resp, cell_id=c['cell_id'], onset_s=on, motion_trial=~clean)
    stat = f"q<0.05 세포 {(c['q'] < .05).sum()}개" if n >= MINI_MIN_TRIALS_STAT else f'trial {n}개라 검정 안 함'
    print(f"{S['sid']} {name}: trial {n}개 (움직임 trial {(~clean).sum()}개), 세포 {len(c)}개, {stat}")
    return dict(name=name, rel=rel, z=z, resp=resp, cells=c, trials=tr, clean=clean, dur=dur, n=n, stat=stat)

def event_span(ax, P):
    if np.isfinite(P['dur']):
        ax.axvspan(0, P['dur'], color=EVENT_COLOR, alpha=.15, lw=0)
    ax.axvline(0, color='k', lw=.8)


def load_miniscope(paths=()):
    """Miniscope 세션 폴더 목록 → 세션 목록. [] = 선택 창, 'last' = 앞 노트북에서 쓴 세션."""
    if not (-MINI_PRE_S <= MINI_BASE_WIN[0] < MINI_BASE_WIN[1] <= MINI_POST_S and -MINI_PRE_S <= MINI_RESP_WIN[0] < MINI_RESP_WIN[1] <= MINI_POST_S):
        raise ValueError('MINI_BASE_WIN · MINI_RESP_WIN 은 MINI_PRE_S ~ MINI_POST_S 안이어야 합니다')
    return [load_mini_session(p) for p in U.select_sessions(paths, lambda d: U.has_files(d, MINI_SUBDIR, '*_mini_preprocessed.npz'),
                                                            '전처리 결과가 없음 → 5_Miniscope_preprocessing 을 먼저 실행하세요')]


def each_peri(S):
    """세션의 이벤트 정렬 결과 (한 번만 계산)."""
    key = (MINI_EVENTS, MINI_PRE_S, MINI_POST_S, MINI_BASE_WIN, MINI_RESP_WIN)
    if S.get('peri_key') != key:
        S['peri'] = [p for p in (peri_event(S, e) for e in MINI_EVENTS) if p]
        S['peri_key'] = key
    return S['peri']


def mini_overview(S):
    """세포 지도, 전체 세포 히트맵, 평균 활동, 화면 이동량."""
    n, t = len(S['z']), S['t']
    edges = np.arange(t[0], t[-1], MINI_OVERVIEW_BIN_S); ix = np.unique(np.searchsorted(t, edges))
    zb = np.add.reduceat(S['z'], ix, axis=1) / np.diff(np.r_[ix, len(t)])
    order = np.argsort(zb.argmax(1))
    fig = plt.figure(figsize=(14, 6.2)); gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.9], height_ratios=[4, 1.1, 1.1], hspace=.12, wspace=.1)
    ax = fig.add_subplot(gs[:, 0]); draw_map(ax, S, ['#ffd92f' if x == 'accepted' else '#5fd3e0' for x in S['cells']['tier']], numbers=True)
    ax.set_title(f"{n} cells — accepted {(S['cells'].tier == 'accepted').sum()} (실선), review {(S['cells'].tier == 'review').sum()} (점선)", loc='left')
    a1 = fig.add_subplot(gs[0, 1]); im = a1.imshow(zb[order], aspect='auto', cmap='RdBu_r', vmin=-MINI_Z_LIM, vmax=MINI_Z_LIM, extent=(t[0], t[-1], n, 0), interpolation='nearest')
    a1.set_ylabel('세포 (최대 활동 시각 순)'); fig.colorbar(im, cax=a1.inset_axes([1.01, 0, .012, 1]), label='z')
    a2 = fig.add_subplot(gs[1, 1], sharex=a1); a2.plot(t[ix], zb.mean(0), color='.2', lw=.8); a2.set_ylabel('평균 z')
    a3 = fig.add_subplot(gs[2, 1], sharex=a1); a3.plot(t, np.hypot(*(S['shifts'] - np.median(S['shifts'], 0)).T), color='.45', lw=.3); a3.set_ylabel('이동 (px)')
    a3.set_xlabel('시간 (s, 0 = 행동 세션 시작)' if S['info']['clock'].get('aligned') else '시간 (s, 0 = 첫 프레임)')
    for a in (a2, a3):
        for i, j in runs(S['motion']):
            a.axvspan(t[i], t[j], color=MOTION_COLOR, alpha=.35, lw=0)
        mark_events(a, S)
    for r in S['events'].itertuples():                       # 히트맵 위에는 선으로만
        if r.in_recording:
            a1.axvline(r.start_s, color='k', lw=.8, ls='-' if pd.notna(r.end_s) else '--')
            a1.text(r.start_s, 1.01, r.event, transform=a1.get_xaxis_transform(), fontsize=6, rotation=35, va='bottom')
    a1.tick_params(labelbottom=False); a2.tick_params(labelbottom=False); a1.set_xlim(t[0], t[-1])
    fig.suptitle(f"{S['sid']}  ({S['info']['tag']})", x=.125, ha='left', y=1.0)
    save_fig(fig, S, 'overview')


def mini_traces(S):
    """세포별 신호 (활동이 많은 세포부터)."""
    t = S['t']; lo, hi = MINI_TRACE_RANGE_S or (t[0], t[-1]); m = (t >= lo) & (t <= hi)
    if not m.any():
        print(f"{S['sid']}: MINI_TRACE_RANGE_S 가 녹화 밖"); return
    top = np.argsort(-S['cells']['n_transients'].to_numpy(), kind='stable')[:MINI_TRACE_N]
    stepn = max(1, int(m.sum() // 12000))                    # 긴 세션은 화면에 보이는 만큼만 (묶음 평균)
    nt = m.sum() // stepn * stepn; tt = t[m][:nt].reshape(-1, stepn).mean(1)
    fig, ax = plt.subplots(figsize=(13, .22 * len(top) + 1.2))
    for row, i in enumerate(top):
        ax.plot(tt, S['z'][i, m][:nt].reshape(-1, stepn).mean(1) / 10 + (len(top) - 1 - row), lw=.4, color='.15' if S['cells'].tier[i] == 'accepted' else '#2a8c99')
    for i, j in runs(S['motion'] & m):
        ax.axvspan(t[i], t[j], color=MOTION_COLOR, alpha=.3, lw=0)
    mark_events(ax, S, label=False); ax.set_xlim(lo, hi); ax.set_ylim(-1, len(top) + .8)
    ax.set_yticks(range(len(top)), [str(S['cells'].cell_id[i]) for i in top[::-1]], fontsize=5)
    ax.set_ylabel('cell_id (한 칸 = 10 z)'); ax.set_xlabel('시간 (s)')
    ax.set_title(f"{S['sid']} — 검정 = accepted, 청록 = review, 주황 = 이벤트, 분홍 = 움직임", loc='left')
    save_fig(fig, S, 'traces')


def mini_population(S, P):
    """이벤트 정렬 집단 반응: 세포별 히트맵, 세포 평균, trial × 세포."""
    rel, o = P['rel'], np.argsort(-P['cells']['mean_response'].to_numpy()); mz = P['z'].mean(1); n = len(o)
    fig = plt.figure(figsize=(14, 5.2)); gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.1, .7], wspace=.3, hspace=.12)
    a = fig.add_subplot(gs[:, 0]); im = a.imshow(mz[o], aspect='auto', cmap='RdBu_r', vmin=-MINI_Z_LIM, vmax=MINI_Z_LIM, extent=(rel[0], rel[-1], n, 0), interpolation='nearest')
    a.axvline(0, color='k', lw=.8)
    if np.isfinite(P['dur']):
        a.axvline(P['dur'], color='k', lw=.8, ls='--')
    a.set_xlabel(f"{P['name']} 시작 기준 (s)"); a.set_ylabel('세포 (반응 큰 순)'); a.set_title(f"trial 평균 ({P['n']}회), {P['stat']}", loc='left')
    fig.colorbar(im, ax=a, label='z (기준 구간을 뺀 값)', shrink=.7, pad=.02)
    b = fig.add_subplot(gs[0, 1]); m, e = mz.mean(0), mz.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(len(rel))
    b.fill_between(rel, m - e, m + e, color='.3', alpha=.25, lw=0); b.plot(rel, m, color='.2', lw=1.2); b.set_title(f'세포 {n}개 평균', loc='left'); b.tick_params(labelbottom=False)
    c = fig.add_subplot(gs[1, 1], sharex=b)
    for k in range(P['n']):
        y = P['z'][:, k].mean(0); c.plot(rel, y, lw=.7, color='.5' if P['clean'][k] else MOTION_COLOR)
        c.text(rel[-1], y[-30:].mean(), f' {k + 1}', fontsize=6, va='center')
    c.set_title('trial 별 세포 평균 (분홍 = 움직임 trial)', loc='left'); c.set_xlabel(f"{P['name']} 시작 기준 (s)"); c.set_xlim(rel[0], rel[-1])
    for x in (b, c):
        event_span(x, P); x.axhline(0, color='k', lw=.4); x.set_ylabel('z')
    d = fig.add_subplot(gs[:, 2]); d.imshow(P['resp'][o], aspect='auto', cmap='RdBu_r', vmin=-MINI_Z_LIM, vmax=MINI_Z_LIM, extent=(.5, P['n'] + .5, n, 0), interpolation='nearest')
    d.set_xticks(range(1, P['n'] + 1)); d.set_xlabel('trial'); d.set_yticks([]); d.set_title(f'반응 ({MINI_RESP_WIN[0]:g}–{MINI_RESP_WIN[1]:g} s 평균)', loc='left')
    for lab, ok in zip(d.get_xticklabels(), P['clean']):
        lab.set_color('k' if ok else '#c2405f')
    fig.suptitle(f"{S['sid']} — {P['name']}", x=.125, ha='left', y=.99)
    save_fig(fig, S, f"{P['name'].replace(' ', '_')}_population")


def mini_top_cells(S, P):
    """반응이 가장 큰 증가 · 감소 세포의 trial 별 선."""
    o = np.argsort(-P['cells']['mean_response'].to_numpy()); k = min(MINI_TOP_N, len(o) // 2)
    if not k:
        return
    fig, axes = plt.subplots(2, k, figsize=(3.2 * k, 4.6), sharex=True, squeeze=False)
    for ax, i, col in zip(axes.flat, [*o[:k], *o[::-1][:k]], [UP] * k + [DOWN] * k):
        for j in range(P['n']):
            ax.plot(P['rel'], P['z'][i, j], lw=.4, color='.65' if P['clean'][j] else MOTION_COLOR)
        ax.plot(P['rel'], P['z'][i].mean(0), lw=1.5, color=col); event_span(ax, P); ax.axhline(0, color='k', lw=.4)
        r = P['cells'].iloc[i]; q = f", q={r.q:.3f}" if np.isfinite(r.q) else ''
        ax.set_title(f"#{r.cell_id} ({r.tier}) {r.mean_response:+.2f}{q}", loc='left', fontsize=7)
        ax.set_xlim(P['rel'][0], P['rel'][-1])
    for ax in axes[-1]:
        ax.set_xlabel(f"{P['name']} 시작 기준 (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel('z')
    fig.suptitle(f"{S['sid']} — {P['name']}: 위 = 증가, 아래 = 감소가 가장 큰 세포", x=.02, ha='left'); fig.tight_layout()
    save_fig(fig, S, f"{P['name'].replace(' ', '_')}_top_cells")


def mini_response_map(S, P):
    """세포 위치에 반응 크기를 색으로."""
    norm = plt.Normalize(-MINI_Z_LIM / 2, MINI_Z_LIM / 2); cmap = plt.get_cmap('RdBu_r'); v = P['cells']['mean_response'].to_numpy()
    h, w = S['bg'].shape; fig, ax = plt.subplots(figsize=(6.4, 6.4 * h / w + .3))
    ax.imshow(S['bg'], cmap='gray', vmax=np.percentile(S['bg'], 99.8) * 1.8, extent=(-.5, w * S['ds'] - .5, h * S['ds'] - .5, -.5))
    for (x, y), r, a in zip(S['xy'], S['r'], v):
        ax.add_patch(plt.Circle((x, y), r, fc=cmap(norm(a)), ec='w', lw=.4))
    ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, label='평균 반응 (z)', shrink=.7)
    ax.set_title(f"{S['sid']} — {P['name']} 반응", loc='left'); save_fig(fig, S, f"{P['name'].replace(' ', '_')}_response_map")


def mini_before_after(S, P):
    """Shelter Remove 전후의 반응 비교."""
    sp = S['events'].loc[S['events']['event'] == MINI_SPLIT_EVENT, 'start_s']
    if sp.empty:
        print(f"{S['sid']}: '{MINI_SPLIT_EVENT}' 없음 — 건너뜀"); return
    after = P['trials']['start_s'].to_numpy() > sp.iloc[0]
    if after.all() or not after.any():
        print(f"{S['sid']}: {MINI_SPLIT_EVENT} 앞뒤 중 한쪽에 {P['name']} 이 없음 — 건너뜀"); return
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.7, 1]))
    for m, col, lab in ((~after, DOWN, '전'), (after, EVENT_COLOR, '후')):
        x = P['z'][:, m].mean(1); mu, e = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
        a.fill_between(P['rel'], mu - e, mu + e, color=col, alpha=.2, lw=0)
        a.plot(P['rel'], mu, color=col, lw=1.3, label=f"{lab} (trial {m.sum()}개, 움직임 {(m & ~P['clean']).sum()}개)")
    event_span(a, P); a.axhline(0, color='k', lw=.4); a.legend(frameon=False); a.set_xlim(P['rel'][0], P['rel'][-1])
    a.set_xlabel(f"{P['name']} 시작 기준 (s)"); a.set_ylabel('세포 평균 z (띠 = 세포 간 SEM)')
    x, y = P['resp'][:, ~after].mean(1), P['resp'][:, after].mean(1); L = 1.08 * max(np.abs(x).max(), np.abs(y).max())
    b.plot([-L, L], [-L, L], 'k--', lw=.6); b.axhline(0, color='.6', lw=.4); b.axvline(0, color='.6', lw=.4); b.scatter(x, y, s=10, color='.3', alpha=.6, lw=0)
    b.set_aspect('equal'); b.set_xlim(-L, L); b.set_ylim(-L, L); b.set_xlabel('전 반응 (z)'); b.set_ylabel('후 반응 (z)'); b.set_title(f'후 > 전: 세포 {(y > x).sum()}/{len(x)}개', loc='left')
    fig.suptitle(f"{S['sid']} — {P['name']}, {MINI_SPLIT_EVENT} 전후", x=.02, ha='left'); fig.tight_layout()
    save_fig(fig, S, f"{P['name'].replace(' ', '_')}_before_after")
