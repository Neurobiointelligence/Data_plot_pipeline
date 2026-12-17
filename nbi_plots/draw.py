"""그림들이 같이 쓰는 함수: 저장, 음영, 범례, 이벤트 정렬, 평균 ± s.e.m."""
import os

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from pipeline_utils import save_pdf

from .settings import *

try:
    import seaborn as sns
    CMAP_BEH = sns.color_palette('mako', as_cmap=True)
except Exception:
    CMAP_BEH = 'viridis'
RC_GROUP = {'font.size': 10}   # 그룹 그림 (여러 마리) 은 글씨 크기를 그림마다 따로 정한다 → matplotlib 기본값
RC = {'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110, 'pdf.fonttype': 42,
      'ps.fonttype': 42, 'svg.fonttype': 'none', 'font.family': ['Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False}


def _save_fig(fig, path):
    """png (+ 편집용 pdf · svg)."""
    fig.savefig(path, dpi=200, bbox_inches='tight')
    if SAVE_PDF:
        save_pdf(fig, path)
    if SAVE_SVG:
        fig.savefig(os.path.splitext(path)[0] + '.svg', bbox_inches='tight')


def _sd(mat):
    """열마다 표본 표준편차 (ddof = 1). 모든 그림의 s.e.m. 이 이 값을 쓴다. trial 이 하나면 0."""
    n = np.sum(np.isfinite(mat), axis=0)
    with np.errstate(all='ignore'):
        sd = np.nanstd(mat, axis=0) * np.sqrt(n / np.maximum(n - 1, 1))
    return np.where(n > 1, sd, 0.0)


SIG_UNIT  = {'dff': 'dF/F (%)', 'zscore': 'z-score'}
SIG_DELTA = {'dff': 'dF/F (%)', 'zscore': 'z-score (trial window)'}
SIG_TAG   = {'dff': 'dff', 'zscore': 'z'}
ENTRY_SETS = [('all',    'Shelter entry',     'entry'),          # (종류, 그림 이름, 파일 이름)
              ('threat', 'Threat entry',      'entry_threat'),
              ('spont',  'Spontaneous entry', 'entry_spont')]


def sig_of(sess, k, mode):
    """채널 k 의 세션 전체 신호. mode = 'dff' → dF/F (%), 'zscore' → 세션 z."""
    return sess['dff'][k] if mode == 'dff' else sess['z'][k]


def window_zscore(v, mode):
    """mode = 'zscore' 면 v (그림에 보이는 구간) 의 평균 · SD 로 다시 z-score, 'dff' 면 그대로."""
    v = np.asarray(v, float)
    if mode != 'zscore':
        return v
    f = v[np.isfinite(v)]
    if f.size < 2:
        return np.full_like(v, np.nan)
    sd = f.std()
    return (v - f.mean()) / sd if sd > 0 else np.full_like(v, np.nan)


def beh_setting(sess, key, default):
    """4_Behavior_preprocessing 의 BEHAV 값 (rest_thr · move_thr · shelter_r ...). 없으면 default."""
    v = (((sess.get('beh_params') or {}).get('settings') or {}).get('BEHAV') or {}).get(key)
    return float(v) if isinstance(v, (int, float)) else default


def stim_events(sess):
    """threat (없으면 opto) → (onset, offset, 이름, 색). 둘 다 없으면 None (4_additional_graph 와 같은 규칙)."""
    e = sess['evts']
    for on, off, name, c in ((e['threat_on'], e['threat_off'], 'Threat', THREAT_C),
                             (e['opto_on'], e['opto_off'], 'Opto', OPTO_C)):
        if len(on):
            return np.asarray(on, float), np.asarray(off, float), name, c
    return None


def shade_window(ax, sess, t0, t1, origin=0.0, rm_lw=1.0, seen=None):
    """[t0, t1] 안의 shelter stay · threat · opto 음영과 shelter 제거 선 (x = 시각 − origin). seen 에 그린 종류를 모은다."""
    b, e = sess['beh'], sess['evts']
    for spans, c, a, key in ((zip(b['shelter_on'], b['shelter_off']), SHELTER_C, 0.30, 'shelter'),
                             (zip(e['threat_on'], e['threat_off']), THREAT_C, 0.35, 'threat'),
                             (zip(e['opto_on'], e['opto_off']), OPTO_C, 0.45, 'opto')):
        for on, off in spans:
            if off >= t0 and on <= t1:
                ax.axvspan(max(on, t0) - origin, min(off, t1) - origin, color=c, alpha=a, lw=0)
                if seen is not None:
                    seen.add(key)
    for t in e['shelter_rm']:
        if t0 <= t <= t1:
            ax.axvline(t - origin, color=REMOVE_C, lw=rm_lw, ls='--', zorder=5)
            if seen is not None:
                seen.add('rm')


def event_handles(sess, seen=None, rm_lw=1.0, opto_label='Optogenetics'):
    """범례 handle: Shelter (항상) · Threat · Opto · Shelter removed (seen 이 있으면 그린 것만, 없으면 세션에 있는 것)."""
    e = sess['evts']
    has = lambda key, n: (key in seen) if seen is not None else n > 0
    h = [mpatches.Patch(color=SHELTER_C, alpha=0.6, label='Shelter')]
    if has('threat', len(e['threat_on'])):
        h.append(mpatches.Patch(color=THREAT_C, alpha=0.6, label='Threat'))
    if has('opto', len(e['opto_on'])):
        h.append(mpatches.Patch(color=OPTO_C, alpha=0.7, label=opto_label))
    if has('rm', len(e['shelter_rm'])):
        h.append(Line2D([0], [0], color=REMOVE_C, ls='--', lw=rm_lw, label='Shelter removed'))
    return h


def entry_times(sess, kind='all'):
    """'all' = spont_entry_all + threat_entry, 'threat' = threat_entry, 'spont' = spont_entry_all."""
    st = sess['states2']
    v = {'threat': st['threat_entry'], 'spont': st['spont_entry_all']}.get(
        kind, np.r_[st['spont_entry_all'], st['threat_entry']])
    return np.unique(np.asarray(v, float))


def entry_stays(sess, entries):
    """entry 시각 → [(entry, stay 끝, stay 길이)]. stay = 그 entry 로 시작한 ENTRY_TYPE stay."""
    on = np.asarray(sess['beh']['shelter_on'], float)
    off = np.asarray(sess['beh']['shelter_off'], float)
    out = []
    for e in np.asarray(entries, float):
        i = int(np.argmin(np.abs(on - e))) if len(on) else -1
        b = float(off[i]) if i >= 0 and abs(on[i] - e) < 1e-6 else np.nan
        out.append((float(e), b, b - float(e)))
    return out


def entry_kind(sess, t):
    """entry 의 state 이름 (선택 창 표시용)."""
    st = sess['states2']
    for k, lab in (('threat_entry', 'Threat'), ('learning_entry', 'Spont (pre)'), ('spont_entry', 'Spont (post)')):
        if np.any(np.isclose(np.asarray(st[k], float), t)):
            return lab
    return '-'


def event_aligned(y, t, events_s, pre_s, post_s, fs=None, zscore=False):
    """이벤트 시각 → (trial × time) 행렬 + 시간축. 기록 밖은 NaN (trial 을 버리지 않음).
    zscore=True 면 trial 마다 그 창 안의 평균 · SD 로 z-score (4_additional_graph event_aligned 와 같음)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    if fs is None:
        fs = 1.0 / float(np.median(np.diff(t)))
    # 정수 샘플 번호 k 로 격자. np.arange(-pre_s, post_s, 1/fs) 는 창 길이에 따라
    # 부동소수점 오차로 끝 (+post_s) 에 샘플이 하나 더 붙음 (예: −0.1 ~ +1.1 s → 24 개가 아니라 25 개)
    grid = np.arange(-int(round(pre_s * fs)), int(round(post_s * fs))) / fs
    rows = []
    for et in np.asarray(events_s, float):
        v = np.interp(et + grid, t, y, left=np.nan, right=np.nan)
        rows.append(window_zscore(v, 'zscore') if zscore else v)
    return (np.vstack(rows) if rows else np.zeros((0, grid.size))), grid


def mean_sem(mat):
    """행 방향 nan-safe mean ± SEM."""
    if mat.shape[0] == 0:
        z = np.zeros(mat.shape[1])
        return z, z
    with np.errstate(all='ignore'):
        mu = np.nanmean(mat, axis=0)
        n = np.maximum(np.sum(np.isfinite(mat), axis=0), 1)
        return mu, _sd(mat) / np.sqrt(n)
