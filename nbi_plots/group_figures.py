"""여러 세션 (동물) 을 모은 그림 · 통계. 코호트마다 따로, 동물을 반복 단위로 계산한다.

세션 dict (sessions.load_sessions) 를 바로 받으므로 세션별 결과 파일을 먼저 만들 필요가 없다.
"""
import os
import re
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from IPython.display import display
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from pipeline_utils import save_pdf as _pdf
from scipy import stats
from scipy.stats import chi2

from .sessions import NO_FIP, set_entry, ztrial_window
from .settings import *

try:
    import pingouin as pg
    STATS_ENGINE = f'pingouin {pg.__version__}'
except ImportError:
    pg = None
    STATS_ENGINE = 'built-in (pingouin 없음 → 같은 식으로 직접 계산)'

# ── 그룹 · 분석 버전 ─────────────────────────────────────────────────────
COHORTS_TO_RUN = None             # None = 찾은 코호트 전부 (코호트마다 따로). 예: ('FIP_wt_dLight+jRGECO',)
VERSIONS = {'all': []}            # {버전 이름: 제외할 세션 문자열 목록}. 코호트마다 각각 적용
USE_CHANNELS = ('green', 'red')   # 코호트에 있는 채널 중 쓸 것. 두 채널이면 channel × time · bin 별 비교 · IUT 포함

# ── 통계 단위 (동물) ──────────────────────────────────────────────────────
STAT_UNIT = 'animal'
#   'animal': trial 마다 정규화 (NORMALIZE, 기본 trial z-score) → 동물마다 trial 평균 = 그 동물의 대표값 → 동물이 반복 단위 (subject).
#             같은 동물의 세션이 여러 개면 모든 세션의 trial 을 한꺼번에 평균. 그림의 평균 ± s.e.m. 도 동물 대표값들의 평균 ± s.e.m.
#   'trial' : 예전 방식. 모든 동물의 trial 을 그대로 모아 trial 이 반복 단위 → 같은 동물의 trial 끼리 독립이 아니어서 참고용
ANIMAL_BY_SESSION = {}      # {세션 이름 (앞부분): 동물 ID}. 비우면 세션 이름의 첫 '_' 앞, 예: 10171
MIN_TRIALS_PER_ANIMAL = 1   # 동물이 state 의 대표값을 가지려면 필요한 trial 수. 적으면 그 state 에서 그 동물을 뺀다
MIN_ANIMALS = 3             # state 의 통계에 필요한 동물 수 (2 이상). 적으면 그림 (평균 trace · bin 평균) 만 그리고 통계 값은 n/a

# ── 정규화 · 창 · bin ───────────────────────────────
PRE_S, POST_S = 5.0, 5.0           # 그림 trace · 통계에 쓰는 창 (s). settings 의 trial 추출 창 (SAVE_PRE_S · SAVE_POST_S, 기본 −5 ~ +10 s) 안이어야 함
X_TICK_S = 1.0                     # trace 그림 x 축 (시간) 눈금 간격 (s)
NORMALIZES = ('trial_z', 'dff')
#   정규화마다 통계 · 그림 · 엑셀을 한 벌씩 (파일 이름에 정규화 이름). 첫 번째 = 주 정규화 (timeline · 도피 그림은 이것만)
#   'trial_z'  : trial z — trial 마다 z 창 (settings 의 ZTRIAL_*: 기본 −5 ~ 0 s = 이벤트 전 baseline, 모든 state)
#                안 dF/F 의 평균 · 표준편차로 계산한 값 (ztrial_<채널>). 여기서는 창을 자르기만 함 → PRE_S · POST_S 를 바꿔도
#                같은 trial 의 z 값은 그대로
#   'session_z': 세션 전체 z-score (3_FIP_preprocessing 의 <채널>_z) 그대로
#   'dff'      : dF/F (%) 그대로
NORM_INFO = {'trial_z':   ('z-score (trial window)', 'trialz',   'trial-window z'),    # (y 축 이름, 파일 이름, 그림 제목)
             'session_z': ('Normalized ΔF/F (z)',    'sessionz', 'session z'),
             'dff':       ('ΔF/F (%)',               'dff',      'dF/F (%)')}


def set_norm(n):
    """정규화 n 을 지금 쓰는 정규화로 (전역 NORMALIZE · Y_LABEL · NORM_TAG · NORM_DESC)."""
    global NORMALIZE, Y_LABEL, NORM_TAG, NORM_DESC
    NORMALIZE = n
    Y_LABEL, NORM_TAG, NORM_DESC = NORM_INFO[n]
TRIAL_PRE_S = {s: PRE_S for s in STATES}   # state 별 trace 표시 · 통계 창 시작 (s 전). z 기준은 settings 의 ZTRIAL 창
WINDOW = {s: ((-1.0, 3.0) if s.endswith('exit') else (-2.0, 2.0)) for s in STATES}
#   통계 윈도우 (s) = bin 들이 덮는 전체 범위. entry/onset/end = -2 ~ +2 s / exit = -1 ~ +3 s (참고 논문 Fig. 2h,j)
BIN_WIDTHS = (1.0, 0.5)
#   bin 길이 (s). 길이마다 통계 · 그림 · 엑셀을 따로 만든다. 첫 번째 (가장 긴 bin) 가 주 분석. 통계 윈도우를 나누어떨어지게 하는 길이만.


def make_bins(bw):
    """bin 길이 bw 로 state 별 bin 시작 시각 목록을 만든다. 예) bw=0.5, 윈도우 -2~2 → -2, -1.5, …, 1.5"""
    out = {}
    for s, (a, b) in WINDOW.items():
        n = (b - a) / bw
        assert abs(n - round(n)) < 1e-9, f'윈도우 {a}~{b} s 가 bin 길이 {bw} s 로 나누어떨어지지 않음'
        out[s] = [round(a + k * bw, 3) for k in range(int(round(n)))]
    return out


BIN_WIDTHS = tuple(sorted({round(float(w), 3) for w in BIN_WIDTHS}, reverse=True))

# Δ (IUT · 마지막 행 그림) 를 계산하는 구간 (s). Δ = post 평균 − pre 평균. bin 길이와 무관하게 trace 에서 직접 계산.
#   기본: pre = 윈도우 시작 ~ 0 s, post = 0 s ~ 윈도우 끝
#   spontaneous / threat entry: 상승이 entry 이전부터 시작 → baseline 을 상승 전(-3 ~ -2 s)으로, post 는 entry 주변(-1 ~ +1 s)
DELTA_WIN = {s: dict(pre=(WINDOW[s][0], 0.0), post=(0.0, WINDOW[s][1])) for s in STATES}
for _s in ('spont_entry', 'spont_entry_all', 'threat_entry'):
    DELTA_WIN[_s] = dict(pre=(-3.0, -2.0), post=(-1.0, 1.0))   # 상승이 entry 전에 시작 → baseline 을 상승 전으로, post 는 entry 주변


def delta_desc(st):
    w = DELTA_WIN[st]
    return f"[{w['post'][0]:g}, {w['post'][1]:g}] − [{w['pre'][0]:g}, {w['pre'][1]:g}] s"


# ── 통계 ─────────────────────────────────────────────────────────────────
ALPHA = 0.05
MIN_TRIALS = 3   # STAT_UNIT = 'trial' 일 때: trial 이 이보다 적은 state 는 통계 값 n/a (그림만). 'animal' 이면 MIN_ANIMALS 를 쓴다
HYPOTHESIS = {             # IUT 가설 방향. None = 검정 안 함
    #   +1 = green↑ red↓ / -1 = green↓ red↑   (반대 방향)
    #   +2 = green↑ red↑ / -2 = green↓ red↓   (같은 방향)
    'learning_entry': +1, 'spont_entry': +2, 'threat_onset': -1, 'threat_entry': +2,
    'learning_exit': None, 'spont_exit': None, 'threat_end': None, 'threat_exit': None,
    'spont_entry_all': None, 'spont_exit_all': None,      # merge: before / after 가설 방향이 달라 기본은 검정 안 함
}
IUT_MODE = 'one'
#   'one' (단방향): 채널별 one-sided t (정한 방향으로만) / 'two' (양방향): 채널별 two-sided t, 평균 부호가 정한 방향과 다르면 P = 1
#   IUT P = 두 채널 P 중 큰 값. 두 채널이 있는 코호트에서만 계산
IUT_MODES = {'none': '검정 안 함', 'two': '양방향 (two-sided)', 'one': '단방향 (one-sided)'}
IUT_DIRS  = {+1: 'green↑  red↓', -1: 'green↓  red↑', +2: 'green↑  red↑', -2: 'green↓  red↓'}
DIR_SIGNS = {+1: (+1, -1), -1: (-1, +1), +2: (+1, +1), -2: (-1, -1)}   # 방향 → (green 부호, red 부호)

# ── 그림 ─────────────────────────────────────────────────────────────────
MARK_MODES = ('anova', 'posthoc', 'both')

SHOW_MARK = 'anova'   # 화면에 보여줄 것 (나머지는 저장만)


def save_pdf(fig, path):
    if SAVE_PDF:
        _pdf(fig, path)


def _show():
    plt.show() if SHOW_FIGS else plt.close('all')


def _derive():
    """다른 설정에서 정해지는 값. set_options 뒤에 다시 계산한다."""
    global MIN_N, SUBJ_DESC, MEAN_DESC, UNIT_COL, BIN_WIDTHS, BINS, TRIAL_PRE_S, TB_XLIM
    global TRIAL_ZSCORE, TL_ZSCORE, EXTRA_SIG, SESSION_SIG_TAG, SESSION_SIG_DESC
    if STAT_UNIT not in ('animal', 'trial') or MIN_ANIMALS < 2 or MIN_TRIALS_PER_ANIMAL < 1:
        raise ValueError("STAT_UNIT 은 'animal' | 'trial', MIN_ANIMALS ≥ 2, MIN_TRIALS_PER_ANIMAL ≥ 1")
    if not NORMALIZES or any(n not in NORM_INFO for n in NORMALIZES):
        raise ValueError(f'NORMALIZES 는 {tuple(NORM_INFO)} 중에서')
    MIN_N = MIN_ANIMALS if STAT_UNIT == 'animal' else MIN_TRIALS     # 통계에 필요한 반복 단위 수
    SUBJ_DESC = {'animal': 'subject = mouse (trial-wise normalization → mean per mouse)', 'trial': 'subject = trial (all trials pooled)'}[STAT_UNIT]
    MEAN_DESC = {'animal': 'mean ± s.e.m. across mice', 'trial': 'mean ± s.e.m. (all trials pooled)'}[STAT_UNIT]
    UNIT_COL = {'animal': 'n_mice', 'trial': 'n_trials'}[STAT_UNIT]
    BIN_WIDTHS = tuple(sorted({round(float(x), 3) for x in BIN_WIDTHS}, reverse=True))
    BINS = [make_bins(x) for x in BIN_WIDTHS][0]
    TRIAL_PRE_S = {s: PRE_S for s in STATES}
    TB_XLIM = (-PRE_S, POST_S)
    for s in STATES:
        for a, b in (*DELTA_WIN[s].values(), WINDOW[s]):
            if not -PRE_S <= a < b <= POST_S:
                raise ValueError(f'{s}: 구간 {a} ~ {b} s 가 PRE_S · POST_S 밖')
    set_norm(NORMALIZES[0])
    TRIAL_ZSCORE = TL_ZSCORE = NORMALIZE == 'trial_z'
    EXTRA_SIG = 'dff' if NORMALIZE == 'dff' else 'z'
    SESSION_SIG_TAG = 'dff' if EXTRA_SIG == 'dff' else 'sessionz'
    SESSION_SIG_DESC = 'dF/F (%)' if EXTRA_SIG == 'dff' else 'session z-score'


SIG_SOURCE = {'trial_z': 'ztrial', 'session_z': 'z', 'dff': 'dff'}   # 정규화별로 쓰는 trial 배열 (ztrial_<채널> / z_<채널> / dff_<채널>)

# 코호트마다 set_group 이 채우는 전역 변수
GROUP, SENSORS, CHANNELS, CH_SHORT, SHORTS, DUAL, G, R, COL, IUT_TEST = None, {}, (), {}, [], False, None, None, {}, {}


def set_group(cohort, sessions):
    """코호트 안 모든 세션에 있는 채널 중 USE_CHANNELS 를 쓴다. 전역 변수를 정하고 그 값을 dict 로 반환."""
    common = set.intersection(*[set(s_['channels']) for s_ in sessions])
    chans = tuple(k for k in ('green', 'red') if k in common and k in USE_CHANNELS)
    if not chans:
        raise ValueError(f'{cohort}: 쓸 수 있는 채널 없음 (세션 공통 채널 {sorted(common)}, USE_CHANNELS {USE_CHANNELS})')
    sensors = {k: dict(sessions[0]['channels'][k]) for k in chans}
    ctx = dict(GROUP=cohort, SENSORS=sensors, CHANNELS=chans,
               CH_SHORT={k: sensors[k]['short'] for k in chans},                     # 통계 표에 쓰는 이름
               SHORTS=[sensors[k]['short'] for k in ('red', 'green') if k in chans],   # 그림 행 순서 (red 가 위)
               DUAL=len(chans) == 2,
               G=sensors.get('green', {}).get('short'), R=sensors.get('red', {}).get('short'),
               COL={sc['short']: sc['color'] for sc in sensors.values()})
    if ctx['DUAL'] and ctx['G'] == ctx['R']:
        raise ValueError(f"{cohort}: 두 채널의 짧은 이름이 같음 ({ctx['G']}) → settings 의 COHORTS 에서 short 를 다르게")
    ctx['IUT_TEST'] = ({st: ((IUT_MODE, HYPOTHESIS[st]) if HYPOTHESIS.get(st) in DIR_SIGNS else ('none', +1)) for st in STATES}
                       if ctx['DUAL'] else {st: ('none', +1) for st in STATES})       # 단일 채널이면 IUT 생략
    use_ctx(ctx)
    return ctx


def use_ctx(ctx):
    globals().update(ctx)


def iut_desc(st):
    mode, h = IUT_TEST.get(st, ('none', +1))
    if mode == 'none':
        return '검정 안 함'
    sG, sR = DIR_SIGNS[h]
    arw = lambda s_: '↑' if s_ > 0 else '↓'
    return ('단방향 ' if mode == 'one' else '양방향 ') + f'{G}{arw(sG)} {R}{arw(sR)}'


def stars(p):
    return 'n/a' if not np.isfinite(p) else '***' if p < .001 else '**' if p < .01 else '*' if p < ALPHA else 'NS'


def _get(row, *names):
    """pingouin 버전마다 열 이름이 달라서 (p-unc / p_unc 등) 있는 것을 꺼낸다."""
    for n in names:
        if n in row.index and pd.notna(row[n]):
            return row[n]
    return np.nan


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); m = np.isfinite(p)
    if not m.any(): return out
    pv = p[m]; o = np.argsort(pv); n = len(pv)
    adj = np.maximum.accumulate((n - np.arange(n)) * pv[o]).clip(max=1)
    r = np.empty(n); r[o] = adj; out[m] = r
    return out


# ── 시간 격자 · 구간 ─────────────────────────────────────────────────────────
#   np.arange(-3, 3, 1/fs) 는 오차가 쌓여 −2.0 이 −2.0000000000000036 이 되는 등, 경계 샘플이 구간에서 빠지거나
#   옆 구간으로 한 샘플씩 밀림 (예: 0 ~ 1 s bin 이 실제로 0.05 ~ 1.00 s). → 정수 k 로 격자를 만들고, 구간 판정은 반 샘플 여유.
def tgrid(a, b, fs):
    """a ≤ t < b 인 샘플 시각 k / fs (k = 정수)."""
    return np.arange(int(np.ceil(a * fs - 1e-6)), int(np.ceil(b * fs - 1e-6))) / fs


def tmask(g, a, b, fs):
    """a ≤ g < b (반 샘플 여유 → 경계 샘플 판정이 부동소수점 오차에 흔들리지 않음)."""
    h = 0.5 / fs
    return (g >= a - h) & (g < b - h)


def dgrid(a, b, dt):
    """a ~ b (끝 포함) 를 dt 간격으로 (그림용 보간 격자). 값 = 정수 k × dt 를 소수 9 자리로 반올림 → 경계 비교가 정확."""
    return np.round(np.arange(int(np.ceil(a / dt - 1e-6)), int(np.floor(b / dt + 1e-6)) + 1) * dt, 9)


def _grid_idx(s_):
    """trial 격자 (−PRE_S ≤ t < POST_S 인 FIP 샘플 k / fs) 가 저장된 격자의 몇 번째 열인지."""
    g0, fs = s_['grid'], s_['fs']
    grid = tgrid(-PRE_S, POST_S, fs)
    idx = np.round((grid - g0[0]) * fs).astype(int)
    if idx.min() < 0 or idx.max() >= len(g0) or not np.allclose(g0[idx], grid, atol=1e-6):
        raise ValueError(f"{s_['session_id']}: 저장된 trial 창 ({g0[0]:g} ~ {g0[-1]:g} s) 이 PRE_S / POST_S 를 덮지 못함 "
                         f"→ SAVE_PRE_S / SAVE_POST_S 를 늘리세요")
    return grid, idx


def collect_bins(sessions, bins=None, bw=1.0):
    """bins = {state: bin 시작 시각 목록}, bw = bin 길이 (s). 모두 trial 단위 값 (정규화는 trial 마다).
    반환: bin 표, trace {state: {채널: [trial 배열]}}, 격자, Δ 표, trace 의 동물 {state: [trial 마다 동물 ID]}"""
    bins = bins or BINS
    src = SIG_SOURCE[NORMALIZE]
    drows = []                                        # Δ 용 trial × 채널 pre / post 평균
    rows, traces, grid = [], {s: {c: [] for c in SHORTS} for s in STATES}, None
    tr_an = {s: [] for s in STATES}                   # traces 와 같은 순서의 동물 ID (동물 평균 trace 용)
    for s_ in sessions:
        sn, an = s_['session_id'], s_['animal']
        missing = [k for k in CHANNELS if f'{src}_{k}' not in s_['arr']]
        if missing:
            print(f"  스킵: {sn} — 고른 채널의 trial 배열이 없음: {missing}")
            continue
        grid, idx = _grid_idx(s_)
        T = s_['trials']
        for st in STATES:
            for q in T[T.state == st].itertuples():
                ys = {CH_SHORT[k]: s_['arr'][f'{src}_{k}'][q.row, idx].astype(float) for k in CHANNELS}
                if any(np.isnan(y).any() for y in ys.values()):
                    continue                                  # 창이 세션 밖으로 나가는 trial 제외
                zm = tmask(grid, -TRIAL_PRE_S[st], POST_S, s_['fs'])   # state 별 표시 · 통계 창 (-TRIAL_PRE_S ~ +POST_S)
                # trial_z: individual 이 trial 마다 ZTRIAL 창으로 계산해 둔 z 를 그대로 씀 (여기서는 자르기만)
                ys = {ch: np.where(zm, y, np.nan) for ch, y in ys.items()}   # 윈도우 밖은 표시 안 함
                tid = f'{sn}#{q.trial}'
                tr_an[st].append(an)
                for ch, y in ys.items():
                    traces[st][ch].append(y)
                    dw = DELTA_WIN[st]
                    drows.append(dict(state=st, animal=an, session=sn, trial=tid, channel=ch,
                                      pre=float(np.mean(y[tmask(grid, *dw['pre'], s_['fs'])])),
                                      post=float(np.mean(y[tmask(grid, *dw['post'], s_['fs'])]))))
                    for b in bins[st]:
                        m = tmask(grid, b, b + bw, s_['fs'])
                        rows.append(dict(state=st, animal=an, session=sn, trial=tid, channel=ch,
                                         bin=b, value=float(np.mean(y[m]))))
    return pd.DataFrame(rows), traces, grid, pd.DataFrame(drows), tr_an


def to_units(df, dd):
    """trial 값 (collect_bins 의 bin 표 · Δ 표) → 통계 단위 값. 두 표 모두 'unit' 열 = 반복 단위 (subject), 'n_trials' = 평균한 trial 수.
    STAT_UNIT = 'animal': state × 동물마다 그 동물 trial 들의 평균 (정규화는 이미 trial 마다 했음) → 동물 하나 = 값 하나.
                          trial 이 MIN_TRIALS_PER_ANIMAL 보다 적은 동물은 그 state 에서 뺀다.
    STAT_UNIT = 'trial' : trial 그대로 (unit = trial)."""
    if STAT_UNIT == 'trial':
        return df.assign(unit=df.trial, n_trials=1), dd.assign(unit=dd.trial, n_trials=1)
    key = ['state', 'animal']
    nt = (df.groupby(key, sort=False).agg(n_trials=('trial', 'nunique'),
                                          sessions=('session', lambda s: ', '.join(sorted(set(s)))))
            .reset_index())
    nt = nt[nt.n_trials >= MIN_TRIALS_PER_ANIMAL]
    b = df.groupby(key + ['channel', 'bin'], sort=False).value.mean().reset_index().merge(nt, on=key)
    d = dd.groupby(key + ['channel'], sort=False)[['pre', 'post']].mean().reset_index().merge(nt, on=key)
    return b.assign(unit=b.animal), d.assign(unit=d.animal)


def unit_rows(M, animals):
    """trial × 시간 배열 → 반복 단위 × 시간 배열. STAT_UNIT = 'animal': 동물마다 trial 평균 (동물 순서 = 처음 나온 순서),
    trial 이 MIN_TRIALS_PER_ANIMAL 보다 적은 동물은 뺀다 (to_units 와 같은 기준). 'trial': 그대로.
    그림의 평균 ± s.e.m. 은 이 행들로 계산 → 'animal' 이면 동물 대표값들의 평균 ± s.e.m."""
    M = np.asarray(M, float)
    if STAT_UNIT == 'trial' or M.ndim < 2 or len(M) == 0:
        return M
    an = np.asarray(animals)
    assert len(an) == len(M), f'trial {len(M)} 개, 동물 ID {len(an)} 개'
    out = [np.nanmean(M[an == a], 0) for a in pd.unique(an) if (an == a).sum() >= MIN_TRIALS_PER_ANIMAL]
    return np.vstack(out) if out else np.empty((0,) + M.shape[1:])


def p_txt(p, sig=None):
    """그림 글씨: 'P = 0.012 *' 또는 반복 단위가 부족해 통계를 안 낸 경우 'n/a (n < MIN_N)'."""
    return f'P = {p:.2g} {stars(p) if sig is None else sig}' if np.isfinite(p) else f'n/a (n < {MIN_N})'


def _mice(n):
    return f"{n} {'mouse' if n == 1 else 'mice'}"


def n_desc(d):
    """그림 제목의 n. d = 한 state 의 통계 단위 표 (to_units 결과)."""
    n_an, n_u = d.animal.nunique(), d.unit.nunique()
    n_tr = int(d.groupby('unit').n_trials.first().sum())
    s = f'n = {_mice(n_an)}, {n_tr} trials' if STAT_UNIT == 'animal' else f'n = {n_tr} trials, {_mice(n_an)}'
    return s + (f' → stats n/a (< {MIN_N})' if n_u < MIN_N else '')


# ── RM ANOVA · 사후검정: pingouin 이 있으면 그대로 호출, 없으면 같은 식으로 직접 계산 ──
def _gg_epsilon(Y):
    """Y = subject × 조건. Greenhouse–Geisser ε (pingouin.epsilon 과 같은 식). 조건 2개 이하면 1."""
    n, k = Y.shape
    if k <= 2:
        return 1.0
    S = np.cov(Y, rowvar=False, ddof=1)
    mean_var, S_mean = np.diag(S).mean(), S.mean()
    ss_mat, ss_rows = (S ** 2).sum(), (S.mean(1) ** 2).sum()
    num = (k * (mean_var - S_mean)) ** 2
    den = (k - 1) * (ss_mat - 2 * k * ss_rows + k ** 2 * S_mean ** 2)
    return float(min(num / den, 1.0)) if den > 0 else 1.0


def _wide(d, subject, cols):
    return d.pivot_table(index=subject, columns=cols, values='value', aggfunc='mean').dropna()


def _rm_oneway(d, subject):
    if pg is not None:
        a = pg.rm_anova(d, dv='value', within='bin', subject=subject, correction=True, detailed=True)
        r = a[a['Source'] == 'bin'].iloc[0]
        eps = _get(r, 'eps'); eps = 1.0 if not np.isfinite(eps) else eps
        p = _get(r, 'p_GG_corr', 'p-GG-corr', 'p_unc', 'p-unc')
        df1 = r['DF']; df2 = a[a['Source'] == 'Error']['DF'].iloc[0]
        return r['F'], df1 * eps, df2 * eps, eps, p
    Y = _wide(d, subject, 'bin').to_numpy(float)
    n, k = Y.shape
    gm = Y.mean()
    ss_b = n * ((Y.mean(0) - gm) ** 2).sum()
    ss_s = k * ((Y.mean(1) - gm) ** 2).sum()
    ss_e = ((Y - gm) ** 2).sum() - ss_b - ss_s
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F = (ss_b / df1) / (ss_e / df2)
    eps = _gg_epsilon(Y)
    p = stats.f.sf(F, max(df1 * eps, 1.0), max(df2 * eps, 1.0))
    return F, df1 * eps, df2 * eps, eps, p


def _pairwise(dc):
    """bin 쌍마다 paired t, Bonferroni (pingouin.pairwise_tests 와 같은 열 이름). 반복 단위 = unit 열."""
    if pg is not None:
        return pg.pairwise_tests(dc, dv='value', within='bin', subject='unit', padjust='bonf')
    W = _wide(dc, 'unit', 'bin')
    cols = list(W.columns)
    pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
    out = []
    for a, b in pairs:
        r = stats.ttest_rel(W[a], W[b])
        out.append({'A': a, 'B': b, 'T': r.statistic, 'dof': len(W) - 1, 'p-unc': r.pvalue,
                    'p-corr': min(1.0, r.pvalue * len(pairs))})
    return pd.DataFrame(out)


def _rm_twoway(d):
    """channel × bin two-way RM ANOVA, subject = unit 열 (pingouin.rm_anova 와 같은 열 이름)."""
    if pg is not None:
        return pg.rm_anova(d, dv='value', within=['channel', 'bin'], subject='unit', correction=True)
    chs, bns = sorted(d['channel'].unique()), sorted(d['bin'].unique())
    W = _wide(d, 'unit', ['channel', 'bin']).reindex(columns=pd.MultiIndex.from_product([chs, bns])).dropna()
    n, A, B = len(W), len(chs), len(bns)
    Y = W.to_numpy(float).reshape(n, A, B)
    gm = Y.mean()
    m_s, m_a, m_b = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean((0, 1))
    m_as, m_bs, m_ab = Y.mean(2), Y.mean(1), Y.mean(0)
    ss_a = n * B * ((m_a - gm) ** 2).sum()
    ss_b = n * A * ((m_b - gm) ** 2).sum()
    ss_s = A * B * ((m_s - gm) ** 2).sum()
    ss_ab = n * ((m_ab - m_a[:, None] - m_b[None, :] + gm) ** 2).sum()
    ss_as = B * ((m_as - m_s[:, None] - m_a[None, :] + gm) ** 2).sum()
    ss_bs = A * ((m_bs - m_s[:, None] - m_b[None, :] + gm) ** 2).sum()
    ss_abs = ((Y - gm) ** 2).sum() - ss_a - ss_b - ss_s - ss_ab - ss_as - ss_bs
    df_a, df_b = A - 1, B - 1
    eps = dict(a=_gg_epsilon(m_as), b=_gg_epsilon(m_bs), ab=_gg_epsilon(Y.reshape(n, A * B)))
    out = []
    for src, ss, df1, sse, e in (('channel', ss_a, df_a, ss_as, eps['a']), ('bin', ss_b, df_b, ss_bs, eps['b']),
                                 ('channel * bin', ss_ab, df_a * df_b, ss_abs, eps['ab'])):
        df2 = df1 * (n - 1)
        F = (ss / df1) / (sse / df2)
        out.append({'Source': src, 'SS': ss, 'ddof1': df1, 'ddof2': df2, 'MS': ss / df1, 'F': F,
                    'p-unc': stats.f.sf(F, df1, df2),
                    'p-GG-corr': stats.f.sf(F, max(df1 * e, 1.0), max(df2 * e, 1.0)), 'eps': e})
    return pd.DataFrame(out)


def run_stats(df, bins=None, dd=None):
    """df · dd = to_units 의 bin 표 · Δ 표 (unit 열 = 반복 단위: STAT_UNIT = 'animal' 이면 동물, 'trial' 이면 trial).
    반복 단위가 MIN_N 보다 적은 state 는 평균 · s.e.m. 만 내고 통계 값은 NaN (그림에 n/a)."""
    bins = bins or BINS
    oneway, post, twoway, perbin, iut = [], [], [], [], []
    for st in STATES:
        d = df[df.state == st]
        if d.empty: continue
        n_u, n_an = d.unit.nunique(), d.animal.nunique()
        n_tr = int(d.groupby('unit').n_trials.first().sum())
        cnt = dict(n_units=n_u, n_mice=n_an, n_trials=n_tr)
        ok = n_u >= MIN_N                  # 통계를 낼 만큼 반복 단위가 있는가
        na = f'n/a (n = {n_u} < {MIN_N})'

        # ① 채널별 one-way RM ANOVA (time bin) + Greenhouse–Geisser
        for ch in SHORTS:
            dc = d[d.channel == ch]
            F, d1, d2, eps, p = _rm_oneway(dc, 'unit') if ok else (np.nan,) * 5
            oneway.append(dict(state=st, channel=ch, **cnt, F=F, df1_GG=d1, df2_GG=d2,
                               eps_GG=eps, p_GG=p, sig=stars(p),
                               report=f'F{d1:.2f},{d2:.2f} = {F:.3g}, P = {p:.3g}' if ok else na,
                               **{f'mean_bin{b:+g}': dc[dc.bin == b].value.mean() for b in bins[st]},
                               **{f'sem_bin{b:+g}': dc[dc.bin == b].value.sem() for b in bins[st]}))
            # ② 사후검정 (Bonferroni paired t)
            if not ok:
                continue
            ph = _pairwise(dc)
            for _, q in ph.iterrows():
                pb = _get(q, 'p_corr', 'p-corr')
                post.append(dict(state=st, channel=ch, bin_A=q['A'], bin_B=q['B'], T=q['T'], dof=q['dof'],
                                 p_unc=_get(q, 'p_unc', 'p-unc'), p_bonf=pb, sig=stars(pb)))

        if not DUAL:                       # 단일 채널: 두 채널 비교(③④⑤) 생략
            continue

        # ③ channel × time two-way RM ANOVA
        if ok:
            a2 = _rm_twoway(d)
            for _, r in a2.iterrows():
                eps = _get(r, 'eps'); eps = 1.0 if not np.isfinite(eps) else eps
                p = _get(r, 'p_GG_corr', 'p-GG-corr', 'p_unc', 'p-unc')
                twoway.append(dict(state=st, effect=r['Source'].replace(' * ', ' × '), **cnt,
                                   F=r['F'], df1_GG=r['ddof1'] * eps, df2_GG=r['ddof2'] * eps, eps_GG=eps,
                                   p_GG=p, sig=stars(p),
                                   report=f"F{r['ddof1'] * eps:.2f},{r['ddof2'] * eps:.2f} = {r['F']:.3g}, P = {p:.3g}"))
        else:
            for eff in ('channel', 'bin', 'channel × bin'):
                twoway.append(dict(state=st, effect=eff, **cnt, F=np.nan, df1_GG=np.nan, df2_GG=np.nan, eps_GG=np.nan,
                                   p_GG=np.nan, sig=stars(np.nan), report=na))

        # ④ bin 별 G vs R (paired t, Bonferroni × bin 수)
        for b in bins[st]:
            w = d[d.bin == b].pivot(index='unit', columns='channel', values='value')
            t_, p_ = (stats.ttest_rel(w[G], w[R])) if ok else (np.nan, np.nan)
            pb = min(1.0, p_ * len(bins[st])) if ok else np.nan
            perbin.append({'state': st, 'bin': b, **cnt, G: w[G].mean(), R: w[R].mean(), 'T': t_,
                           'p_unc': p_, 'p_bonf': pb, 'sig': stars(pb)})

        # ⑤ 두 채널 직접 비교: Δ = (post 구간 평균) − (pre 구간 평균), 구간 = DELTA_WIN[st]. 반복 단위마다 Δ
        w = dd[dd.state == st].set_index(['unit', 'channel'])[['pre', 'post']].unstack('channel')
        dG = w[('post', G)] - w[('pre', G)]
        dR = w[('post', R)] - w[('pre', R)]
        mode, h = IUT_TEST.get(st, ('none', +1))
        p1G = p1R = p_iut = tIs = tIp = tGp = tRp = np.nan
        sG, sR = DIR_SIGNS[h]                                        # 정한 방향의 채널별 부호
        hyp = iut_desc(st) if mode != 'none' else '(검정 안 함)'
        if ok:
            tI = stats.ttest_rel(dG, dR)                             # interaction (양방향)
            tIs, tIp = tI.statistic, tI.pvalue
            tGp, tRp = stats.ttest_1samp(dG, 0).pvalue, stats.ttest_1samp(dR, 0).pvalue
            if mode == 'one':                                        # 단방향: 정한 방향
                p1G = stats.ttest_1samp(dG, 0, alternative='greater' if sG > 0 else 'less').pvalue
                p1R = stats.ttest_1samp(dR, 0, alternative='greater' if sR > 0 else 'less').pvalue
                p_iut = max(p1G, p1R)
            elif mode == 'two':                                      # 양방향: two-sided t + 방향 확인
                ok_dir = np.sign(dG.mean()) == sG and np.sign(dR.mean()) == sR
                p_iut = max(tGp, tRp) if ok_dir else 1.0             # 정한 방향과 다르면 P = 1
        iut.append({'state': st, 'IUT_test': mode, 'hypothesis': hyp, 'delta_window': delta_desc(st), **cnt,
                    f'd{G}_mean': dG.mean(), f'd{G}_sem': dG.sem(), f'd{R}_mean': dR.mean(), f'd{R}_sem': dR.sem(),
                    'interaction_t': tIs, 'interaction_p': tIp, 'interaction_sig': stars(tIp),
                    f'{G}_p_2sided': tGp, f'{R}_p_2sided': tRp,
                    f'{G}_p_1sided': p1G, f'{R}_p_1sided': p1R,
                    'IUT_p': p_iut, 'IUT_sig': stars(p_iut) if mode != 'none' else '',
                    'opposite_sign_frac': float(np.mean(np.sign(dG) != np.sign(dR))),           # 반복 단위 중 비율
                    'hypothesis_direction_frac': float(np.mean((np.sign(dG) == sG) & (np.sign(dR) == sR)))})
    iut = pd.DataFrame(iut)
    if not iut.empty:
        m = iut.IUT_test != 'none'
        iut.loc[m, 'IUT_p_Holm'] = holm(iut.loc[m, 'IUT_p'])
    return dict(IUT=iut, oneway=pd.DataFrame(oneway), posthoc=pd.DataFrame(post),
                twoway=pd.DataFrame(twoway), perbin=pd.DataFrame(perbin))


# ── 세션 모으기 ──────────────────────────────────────────────────────────
OUT_DIR = None
COHORT_SESSIONS, RESULTS, GROUP_CTX, ESC_TRIALS = {}, {}, {}, {}
session_table = animal_table = trial_counts = pd.DataFrame()


def ztrial_win(s_, st):
    """trial z 창 (시작, 끝) s = settings 의 ZTRIAL_*. 모든 그림 · 통계가 같은 창을 쓴다."""
    return ztrial_window(st)


def animal_of(sess):
    for k, v in ANIMAL_BY_SESSION.items():
        if sess['session_id'].startswith(str(k)):
            return str(v)
    return sess['animal']


def signal_session(s_):
    """세션 전체 신호를 쓰는 그림용 dict. 신호 = 주 정규화에 따라 세션 z 또는 dF/F."""
    q = s_['sess']
    return dict(animal_id=q['session_id'], animal=s_['animal'], fip_t=q['fip_t'], fps_fip=q['fps_fip'],
                sigs={k: q['dff' if EXTRA_SIG == 'dff' else 'z'][k] for k in CHANNELS}, beh=q['beh'], evts=q['evts'],
                states=q['states'], states2=q['states2'], threat_table=q['threat_table'])


def _has_cont(sess_v, label):
    return bool(sess_v)


def prepare(sessions, out_dir=None, entry=None):
    """코호트로 묶고 표를 만든다. 다른 fig_ 함수들이 이 결과를 쓴다."""
    global OUT_DIR, session_table, animal_table, trial_counts
    _derive()
    OUT_DIR = out_dir
    for d in (COHORT_SESSIONS, RESULTS, GROUP_CTX, ESC_TRIALS):
        d.clear()
    for q in (set_entry(s, entry) for s in sessions):
        if q['cohort'] == NO_FIP:
            print(f"  [{q['session_id']}] FIP 없음 — 그룹 그림에서 제외")
            continue
        if COHORTS_TO_RUN and q['cohort'] not in COHORTS_TO_RUN:
            continue
        COHORT_SESSIONS.setdefault(q['cohort'], []).append(dict(
            session_id=q['session_id'], animal=animal_of(q), cohort=q['cohort'], channels=q['channels'], fs=q['fps_fip'],
            grid=q['grid'], trials=q['trials'], arr=q['arr'], path=q['path'], sess=q, threat_table=q['threat_table']))
    every = [s_ for ss in COHORT_SESSIONS.values() for s_ in ss]
    if not every:
        raise ValueError('그룹으로 묶을 FIP 세션이 없습니다')
    trial_counts = pd.DataFrame([dict(s_['sess']['trial_counts'], cohort=s_['cohort'], entry=s_['sess']['entry']) for s_ in every])
    session_table = pd.DataFrame([dict(session=s_['session_id'], animal=s_['animal'], cohort=s_['cohort'], entry=s_['sess']['entry'],
                                       channels=', '.join(f"{k}={c['short']} ({c['wavelength']})" for k, c in s_['channels'].items()),
                                       trials=len(s_['trials']), folder=s_['path']) for s_ in every])
    a = pd.DataFrame([dict(cohort=s_['cohort'], animal=s_['animal'], session=s_['session_id'],
                           **s_['trials'].state.value_counts().to_dict()) for s_ in every])
    cols = [st for st in STATES if st in a.columns]
    animal_table = (a.groupby(['cohort', 'animal'], sort=False)
                    .agg(n_sessions=('session', 'nunique'), sessions=('session', ', '.join), **{st: (st, 'sum') for st in cols}).reset_index())
    animal_table[cols] = animal_table[cols].fillna(0).astype(int)
    for coh, ss in COHORT_SESSIONS.items():
        GROUP_CTX[coh] = set_group(coh, ss)
        n = len({s_['animal'] for s_ in ss})
        print(f'{coh}: 세션 {len(ss)}개 · 동물 {n}마리' + (f' < {MIN_ANIMALS} → 평균만 그리고 통계 값은 n/a' if STAT_UNIT == 'animal' and n < MIN_ANIMALS else ''))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for name, tb in (('sessions_used', session_table), ('animals_used', animal_table), ('trial_counts', trial_counts)):
            tb.to_csv(os.path.join(out_dir, name + '.csv'), index=False, encoding='utf-8-sig')
        write_params(out_dir, every)


def write_params(out_dir, every):
    """이 실행에 쓴 기준을 한 파일에 적어 둔다 (group_analysis_parameters.txt)."""
    b = ((every[0]['sess'].get('beh_params') or {}).get('settings') or {}) if every else {}
    bh = b.get('BEHAV') or {}
    P = {
        '실행': dict(entry_기준=f"{ENTRY_TYPE} " + ('(shelter 에 머문 방문 전부)' if ENTRY_TYPE == 'general' else
                                                 f"(직전 genuine stay 뒤 {bh.get('genuine_departure_cm', 25)} cm 이상 나갔다 온 방문만)"),
                   저장_폴더=out_dir, 세션_수=len(every), 버전=str(VERSIONS), 통계_엔진=STATS_ENGINE),
        '코호트': {coh: f'{len(ss)} 세션: ' + ', '.join(s_['session_id'] for s_ in ss) for coh, ss in COHORT_SESSIONS.items()},
        '채널': {coh: ', '.join(f"{c['short']} = {c['label']} ({c['wavelength']})" for c in ss[0]['channels'].values())
               for coh, ss in COHORT_SESSIONS.items()},
        'shelter · entry 기준 (behavior 전처리에서 정해져 전처리 결과에 들어 있음)': dict(
            머문_시간=f"{bh.get('shelter_dur', '?')} s 이상 (이보다 짧은 방문은 entry 가 아님)",
            재진입_합치기=f"{bh.get('shelter_revisit_gap', '?')} s 안에 다시 들어오면 한 번의 방문으로 합침",
            경계_여유=f"{bh.get('shelter_boundary_cm', '?')} cm (한 번 들어온 뒤 이만큼 밖은 아직 안으로 봄)",
            genuine_기준=f"{bh.get('genuine_departure_cm', '?')} cm 이상 멀어졌다 돌아온 방문",
            몸_기준점=b.get('BODYPART', '?'), likelihood=b.get('DLC_LIKELI_THR', '?'), 점프_제거=f"{b.get('SPD_JUMP_THR', '?')} cm/s 초과"),
        'plot 쪽 기준 (이 패키지 settings.py)': dict(
            exit=f'exit 뒤 다음 방문 전까지 shelter 에서 {EXIT_DEPARTURE_CM:g} cm 이상 멀어진 경우만 exit',
            threat_entry=f'threat onset 뒤 {THREAT_ENTRY_MAX_LAT:g} s 안의 첫 entry (넘으면 late trial, 분석 제외)'
            if THREAT_ENTRY_MAX_LAT else 'threat onset 뒤 첫 entry 전부',
            시작_거리_필터='없음 (genuine 기준과 겹쳐 쓰지 않음)',
            shelter_remove_이후='제외' if EXCLUDE_AFTER_SHELTER_REMOVE else '포함'),
        '신호 · 정량': dict(
            정규화=str(NORMALIZES) + ' — ' + ' / '.join(
                {'trial_z': f'trial z: 이벤트 전 {ZTRIAL_PRE_S:g} ~ {ZTRIAL_POST_S:g} s 의 dF/F 평균 · 표준편차로 trial 마다 z',
                 'session_z': '세션 전체 z-score (FIP 전처리의 <채널>_z)', 'dff': 'dF/F (%) 그대로'}[n] for n in NORMALIZES),
            trace_창=f'-{PRE_S:g} ~ +{POST_S:g} s', 통계_윈도우=str(WINDOW),
            bin=f'{BIN_WIDTHS} s (첫 번째가 주 분석)',
            delta='(post 평균) - (pre 평균), ' + str({st: delta_desc(st) for st in STATES}),
            sem='s.e.m. = 표준편차 (ddof = 1) / sqrt(n)'),
        '통계': dict(
            반복_단위={'animal': '동물 (trial → 동물 대표값 → 통계)', 'trial': 'trial pooled (참고용)'}[STAT_UNIT],
            ALPHA=ALPHA, MIN_TRIALS_PER_ANIMAL=MIN_TRIALS_PER_ANIMAL, MIN_ANIMALS=MIN_ANIMALS, MIN_TRIALS=MIN_TRIALS,
            oneway='one-way repeated-measures ANOVA (time bin), Greenhouse-Geisser',
            posthoc='paired t, Bonferroni (ANOVA 가 유의할 때만 그림에 표시)',
            twoway='channel × time two-way RM ANOVA (두 채널 코호트, interaction 만 해석)',
            IUT=f'max(p_green, p_red), IUT_MODE = {IUT_MODE}',
            threat_반응='혼합효과 모형 (동물 랜덤 절편) + 동물 평균 one-sample t'),
    }
    txt = os.path.join(out_dir, 'group_analysis_parameters.txt')
    with open(txt, 'w', encoding='utf-8') as f:
        f.write('여러 마리 분석 — 이 실행에 쓴 기준\n' + '=' * 70 + '\n')
        for sec, d in P.items():
            f.write(f'\n[{sec}]\n')
            for k, v in d.items():
                f.write(f'  {k:<28} {v}\n')
        f.write('\n[동물별 세션 · trial 수]\n' + animal_table.to_string(index=False) + '\n')
        f.write('\n[세션별 trial 수 (필터 전 → 후)]\n' + trial_counts.to_string(index=False) + '\n')
    print(f'  saved: {txt}')


def compute_stats():
    """코호트 × 정규화 × bin 길이마다 통계 → RESULTS (이미 있으면 그대로)."""
    if RESULTS:
        return
    for coh, sess_c in COHORT_SESSIONS.items():
        ctx = set_group(coh, sess_c)
        GROUP_CTX[coh] = ctx
        print(f"\n{'#' * 90}\n코호트 {coh}: 세션 {len(sess_c)}개 | 채널 " +
              ', '.join(f"{SENSORS[k]['short']} = {SENSORS[k]['label']} ({SENSORS[k]['wavelength']})" for k in CHANNELS) +
              ('  → 두 채널 비교 포함' if DUAL else '  → 단일 채널 (두 채널 비교 통계 생략)'))
        if DUAL:
            print('IUT 가설: ' + ' | '.join(f'{st}: {iut_desc(st)}' for st in STATES))
        for ver, excl in VERSIONS.items():
            sess_v = [s_ for s_ in sess_c if not any(e in s_['session_id'] for e in excl)]
            for norm, bw in [(n, b) for n in NORMALIZES for b in BIN_WIDTHS]:      # 정규화 × bin 길이
                set_norm(norm)
                bins = make_bins(bw)
                key = f'{coh}__{NORM_TAG}__{ver}_bin{bw:g}s'
                print(f"\n{'=' * 90}\n[{coh} / {ver}]  norm = {NORM_DESC}  |  bin = {bw:g} s  ({len(bins[STATES[0]])} bins / state)")
                df_bins, traces, grid, df_delta, tr_an = collect_bins(sess_v, bins, bw)   # trial 값 (trial 마다 정규화)
                if df_bins.empty:
                    print('  분석할 trial 이 없음 — 건너뜀')
                    continue
                df_u, dd_u = to_units(df_bins, df_delta)                  # 통계 단위 값 (기본: 동물마다 trial 평균)
                if df_u.empty:
                    print(f'  trial 이 MIN_TRIALS_PER_ANIMAL ({MIN_TRIALS_PER_ANIMAL}) 이상인 동물이 없음 — 건너뜀')
                    continue
                kept = set(df_u.state)                                     # 대표값이 있는 state (그림 · 통계 대상)
                traces = {st: (v if st in kept else {c: [] for c in SHORTS}) for st, v in traces.items()}
                tr_an = {st: (v if st in kept else []) for st, v in tr_an.items()}
                n_u = df_u.groupby('state').unit.nunique()
                low = [st for st in STATES if st in n_u.index and n_u[st] < MIN_N]
                if low:
                    print(f"  {'동물' if STAT_UNIT == 'animal' else 'trial'} < {MIN_N} → 통계 n/a (그림만): "
                          + ', '.join(f'{st} ({n_u[st]})' for st in low))
                res = run_stats(df_u, bins, dd_u)
                used = set(df_bins.session)
                res.update(bins=df_u, delta=dd_u, bins_trial=df_bins, delta_trial=df_delta, traces=traces, trace_animals=tr_an,
                           grid=grid, BINS=bins, bw=bw, ver=ver, cohort=coh, ctx=ctx, norm=NORMALIZE,
                           sessions=[s_['session_id'] for s_ in sess_v if s_['session_id'] in used])
                RESULTS[key] = res
                if STAT_UNIT == 'animal' and bw == BIN_WIDTHS[0] and norm == NORMALIZES[0]:   # 동물별 대표값에 들어간 trial 수 (버전마다 한 번)
                    print('── 동물별 trial 수 (동물 대표값 = 이 trial 들의 평균) ──')
                    display(df_u.drop_duplicates(['state', 'animal']).pivot(index='animal', columns='state', values='n_trials')
                            .reindex(columns=[st for st in STATES if st in kept]).fillna(0).astype(int))

                print(f"세션: {', '.join(res['sessions'])}")
                if DUAL:
                    print(f'\n── 두 채널 직접 비교 ({G} vs {R}, Δ = post − pre, 구간 = delta_window) ──')
                    display(res['IUT'][['state', 'hypothesis', 'delta_window', 'n_mice', 'n_trials', f'd{G}_mean', f'd{R}_mean',
                                        'interaction_p', 'interaction_sig', 'IUT_p', 'IUT_sig', 'IUT_p_Holm']].round(4))
                print('── 채널별 one-way RM ANOVA (Greenhouse–Geisser) ──')
                display(res['oneway'][['state', 'channel', 'n_mice', 'n_trials', 'report', 'sig']])
                if DUAL:
                    print('── channel × time interaction ──')
                    tw = res['twoway']
                    display(tw[tw.effect == 'channel × bin'][['state', 'report', 'sig']])

        # ── bin 길이별 요약 비교 (RM ANOVA P) ──
        _rs = [r for r in RESULTS.values() if r['cohort'] == coh]
        if len(BIN_WIDTHS) > 1 and _rs:
            cmp = pd.concat([r['oneway'][['state', 'channel', 'p_GG', 'sig']].assign(bin=f"{NORM_INFO[r['norm']][1]} {r['ver']} {r['bw']:g} s") for r in _rs])
            print(f'\n── [{coh}] bin 길이별 채널별 RM ANOVA 비교 ──')
            display(cmp.pivot_table(index=['state', 'channel'], columns='bin', values=['p_GG', 'sig'],
                                    aggfunc='first', sort=False).round(4))
    set_norm(NORMALIZES[0])


def _gdir(coh):
    """코호트 저장 폴더 (OUT_DIR\\<코호트>). 저장 안 하면 None."""
    if not OUT_DIR:
        return None
    d = os.path.join(OUT_DIR, coh)
    os.makedirs(d, exist_ok=True)
    return d


def extra_groups():
    """코호트 × 버전마다 (코호트, 버전, 세션 목록, 저장 폴더). 넘기기 전에 채널 전역 변수 (CHANNELS, SHORTS, COL ...) 를 그 코호트로 바꾼다."""
    for coh, sess_c in COHORT_SESSIONS.items():
        if coh not in GROUP_CTX:
            continue
        for ver, excl in VERSIONS.items():
            use_ctx(GROUP_CTX[coh])
            sess_v = [signal_session(s_) for s_ in sess_c if not any(e in s_['session_id'] for e in excl)]
            if _has_cont(sess_v, f'{coh} / {ver}'):
                yield coh, ver, sess_v, _gdir(coh)


def extra_results():
    """RESULTS 마다 (파일 이름용 키 '<정규화>_<버전>_bin<길이>s', 결과, 세션 목록, 저장 폴더).
    채널 전역 변수는 그 결과의 코호트로, 정규화 (Y_LABEL · NORM_TAG · NORM_DESC) 는 그 결과의 정규화로. 끝나면 주 정규화로 되돌림."""
    try:
        for key, res in RESULTS.items():
            use_ctx(res['ctx'])
            set_norm(res['norm'])
            excl = VERSIONS[res['ver']]
            sess_v = [signal_session(s_) for s_ in COHORT_SESSIONS[res['cohort']] if not any(e in s_['session_id'] for e in excl)]
            if _has_cont(sess_v, key):
                yield f"{NORM_TAG}_{res['ver']}_bin{res['bw']:g}s", res, sess_v, _gdir(res['cohort'])
    finally:
        set_norm(NORMALIZES[0])


def _chl(ch):
    return 'Ca$^{2+}$' if ch == 'Ca' else ch


def plot_figure(res, title, mark='anova', save_path=None):
    df, traces, grid = res['bins'], res['traces'], res['grid']
    bins, bw = res.get('BINS', BINS), res.get('bw', 1.0)
    oneway, post, twoway, iut = res['oneway'], res['posthoc'], res['twoway'], res['IUT']
    sts = [s for s in STATES if s in df.state.unique()]
    n = len(sts)
    NT = len(SHORTS)                                                # trace 행 수 = 채널 수 (채널마다 따로, red 가 위)
    hr = [1.1] * NT + [1] * NT + ([1.25] if DUAL else [])          # 채널별 trace / 채널별 bin / (Δ 비교)
    fig, ax = plt.subplots(len(hr), n, figsize=(2.9 * n, 2.65 * sum(hr)), squeeze=False,
                           gridspec_kw=dict(height_ratios=hr))
    for j, st in enumerate(sts):
        d = df[df.state == st]
        # ── 채널별 trace 행: 채널마다 축을 따로 (겹치지 않게) ──
        for r, ch in enumerate(SHORTS):
            a = ax[r, j]
            M = unit_rows(traces[st][ch], res['trace_animals'][st]); mu = np.nanmean(M, 0)   # 'animal': 동물 평균 trace 들
            se = np.nanstd(M, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(M), 0))
            a.plot(grid, mu, color=COL[ch], lw=1.6)
            a.fill_between(grid, mu - se, mu + se, color=COL[ch], alpha=.25, lw=0)
            a.axvline(0, color='k', ls='--', lw=.8)
            a.axvspan(bins[st][0], bins[st][-1] + bw, color='#eeeeee', zorder=0)
            a.set_xlim(-PRE_S, POST_S); a.set_xticks(np.arange(-PRE_S, POST_S + 1e-9, X_TICK_S)); a.tick_params(axis='x', labelsize=8)
            a.text(.98, .98, f'[{_chl(ch)}]', transform=a.transAxes, ha='right', va='top', fontsize=8.5, color=COL[ch])
            if r == NT - 1: a.set_xlabel('Time (s)')
            if j == 0: a.set_ylabel(f'[{_chl(ch)}]\n{Y_LABEL}', color=COL[ch])
            if r == 0:
                a.set_title(f'{STATE_TITLE[st]}\n({n_desc(d)})', fontsize=9)
                if DUAL:
                    tw = twoway[(twoway.state == st) & (twoway.effect == 'channel × bin')].iloc[0]
                    a.text(.02, .98, f'channel×time\n{p_txt(tw.p_GG, tw.sig)}', transform=a.transAxes, va='top', fontsize=7.5)

        # ── 채널별 행: bin 평균 + ANOVA / 사후검정 ──
        for r, ch in enumerate(SHORTS, start=NT):
            a = ax[r, j]
            dc = d[d.channel == ch]
            m = dc.groupby('bin').value.mean(); s = dc.groupby('bin').value.sem().fillna(0)   # 반복 단위 하나면 s.e.m. 없음
            a.errorbar(m.index, m.values, yerr=s.values, fmt='o', color=COL[ch], ms=5, capsize=2.5, lw=1.2)
            a.axhline(0, color='#bbb', lw=.6)
            a.set_xticks(bins[st]); a.set_xlim(bins[st][0] - .6 * bw, bins[st][-1] + .6 * bw)
            a.tick_params(axis='x', labelsize=8 if len(bins[st]) <= 4 else 6.5)
            o = oneway[(oneway.state == st) & (oneway.channel == ch)].iloc[0]
            chl = _chl(ch)
            top, bot = float((m + s).max()), float((m - s).min()); rg = max(top - bot, .2)
            h = top + .10 * rg
            if mark in ('anova', 'both'):
                if np.isfinite(o.p_GG):                                     # 통계 n/a 면 막대 없이 글씨만
                    a.plot([bins[st][0], bins[st][-1]], [h, h], color='k', lw=1)
                a.text(np.mean(bins[st]), h + .02 * rg, (f'{o.sig}  (RM ANOVA P = {o.p_GG:.2g})' if np.isfinite(o.p_GG) else p_txt(np.nan)),
                       ha='center', va='bottom', fontsize=7.5)
                h += .22 * rg
                a.set_title(f'[{chl}]', fontsize=9, color=COL[ch])
            else:
                a.set_title(f'[{chl}]  RM ANOVA ' + (f'{o.sig} (P = {o.p_GG:.2g})' if np.isfinite(o.p_GG) else p_txt(np.nan)), fontsize=8.5, color=COL[ch])
            if mark in ('posthoc', 'both') and o.p_GG < ALPHA:
                ph = post[(post.state == st) & (post.channel == ch) & (post.p_bonf < ALPHA)].copy()
                ph['span'] = (ph.bin_B - ph.bin_A).abs()
                for _, q in ph.sort_values('span').iterrows():
                    x0, x1 = sorted([q.bin_A, q.bin_B])
                    a.plot([x0, x0, x1, x1], [h - .03 * rg, h, h, h - .03 * rg], color='k', lw=.8)
                    a.text((x0 + x1) / 2, h + .005 * rg, q.sig, ha='center', va='bottom', fontsize=8)
                    h += .14 * rg
            a.set_ylim(top=max(a.get_ylim()[1], h + .05 * rg))
            if j == 0: a.set_ylabel(Y_LABEL)
            if r == 2 * NT - 1: a.set_xlabel(f'Time bin start (s), {bw:g} s bins')

        if not DUAL:
            continue

        # ── 마지막 행: ΔG vs ΔR ──
        a = ax[-1, j]
        dd = res['delta']
        w = dd[dd.state == st].set_index(['unit', 'channel'])[['pre', 'post']].unstack('channel')
        tr = pd.DataFrame({'dG': w[('post', G)] - w[('pre', G)],
                           'dR': w[('post', R)] - w[('pre', R)]})
        for _, q in tr.iterrows():                                     # 회색 선 = 반복 단위 (동물) 하나
            a.plot([0, 1], [q.dG, q.dR], color='#d0d0d0' if len(tr) > 12 else '#a8a8a8', lw=.6 if len(tr) > 12 else 1.0, zorder=1)
        for x, c, cc in ((-.18, 'dG', COL[G]), (1.18, 'dR', COL[R])):
            a.errorbar(x, tr[c].mean(), yerr=np.nan_to_num(tr[c].sem()), fmt='s', color=cc, ms=6, capsize=3, lw=1.5, zorder=4)
        a.axhline(0, color='#888', ls='--', lw=.7)
        a.set_xticks([0, 1]); a.set_xticklabels([f'Δ{_chl(G)}', f'Δ{_chl(R)}']); a.set_xlim(-.45, 1.45)
        o = iut[iut.state == st].iloc[0]
        txt = f'Δ = {delta_desc(st)}\ninteraction {p_txt(o.interaction_p, o.interaction_sig)}'
        if o.IUT_test != 'none':
            txt += (f'\nIUT {o.hypothesis}'
                    f'\n {p_txt(o.IUT_p, o.IUT_sig)}')
        else:
            txt += '\nIUT: 검정 안 함\n'
        a.set_title(txt, fontsize=7.8)
        if j == 0: a.set_ylabel('Δ (post − pre)')
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        print(f'  saved: {save_path}')
    return fig


LABEL = {'anova': 'bar = RM ANOVA', 'posthoc': 'brackets = significant post hoc pairs', 'both': 'bar = RM ANOVA, brackets = post hoc'}


# ── 설정 ──────────────────────────────────────────────────────────────────
TL_PANELS = [   # (state, 이벤트 이름, x 축 이름, 윈도우 (s))   ※ 순서 = onset → shelter-in → offset
    ('threat_onset', 'Threat on',  'Time from\nThreat onset (s)', (-2.0, 2.5)),
    ('threat_entry', 'Shelter-In', 'Time from Shelter-In (s)',     (-0.5, 4.0)),
    ('threat_end',   'Threat off', 'Time from Threat offset (s)',  (-4.0, 2.0)),
]
TL_BIN    = 0.1             # s. 점 하나 = 이 길이 bin 의 평균
TL_XTICK  = 1.0             # s. x 축 눈금 간격
TL_ASPECT = 3.85            # 그래프 한 행의 가로 : 세로 비 (참고 논문 그림 ≈ 3.85). 줄이면 그림 폭이 좁아진다
TL_Z_WIN  = 'stats'         # TL_ZSCORE 일 때 z-score 평균 · 표준편차를 계산하는 구간
#   'stats': 통계 그림과 같은 trial 윈도우 (-TRIAL_PRE_S ~ +POST_S) → 같은 시점이면 두 그림 값이 같다 (권장)
#   'panel': 이 그림의 패널 표시 범위
TL_BAR_COL = {'Threat': '#aaaaf0', 'Shelter': '#a8def0'}
TL_FONT    = 13            # 기본 글씨 크기 (축 숫자 · 축 이름). 나머지 글씨는 이 값에 맞춰 커진다
TL_BOLD    = True          # 글씨 굵게
TL_N_POS   = [(0.03, 'left'), (0.98, 'right'), (0.98, 'right')]   # 패널별 trial 수 글씨 (가로 위치, 정렬)
TL_N_FONT  = TL_FONT - 4   # trial 수 글씨 크기
TL_SHOW_N  = False         # True 면 패널마다 trial 수 · 동물 수 글씨 표시


def tl_collect(sessions, st, win, bw):
    # state 이벤트마다 윈도우 신호 → bw bin 평균.
    # 반환: bin 중앙 시각, {채널 · dist · spd: 반복 단위 × bin} ('animal' 이면 동물마다 trial 평균), 동물 수, trial 수
    edges = np.round(np.arange(win[0], win[1] + 1e-9, bw), 6)
    cx = (edges[:-1] + edges[1:]) / 2
    out, ani = {k: [] for k in list(SHORTS) + ['dist', 'spd']}, []   # 채널 + 거리 · 속도, trial 마다 동물 ID
    for s_ in sessions:
        if s_.get('fip_t') is None or any(k not in s_.get('sigs', {}) for k in CHANNELS):
            continue
        t, fs = s_['fip_t'], s_['fps_fip']
        zw = ztrial_win(s_, st) if TL_Z_WIN == 'stats' else win              # z-score 계산 구간 ('stats' = 통계와 같은 trial z 창)
        g = tgrid(min(win[0], zw[0]), max(win[1], zw[1]), fs)               # 표시 + z 구간을 모두 덮는 시간축 (FIP 샘플)
        show = tmask(g, win[0], win[1], fs)
        zm = tmask(g, zw[0], zw[1], fs)
        idx = np.clip(np.digitize(g[show] + 0.5 / fs, edges) - 1, 0, len(cx) - 1)   # bin 경계도 반 샘플 여유
        cnt = np.bincount(idx, minlength=len(cx)).astype(float)
        cnt[cnt == 0] = np.nan
        for ev in np.asarray(s_['states2'][st], float):
            ys = {CH_SHORT[k]: np.interp(ev + g, t, s_['sigs'][k], left=np.nan, right=np.nan) for k in CHANNELS}
            if any(np.isnan(y).any() for y in ys.values()):
                continue                                       # 윈도우가 세션 밖으로 나가는 trial 제외
            for ch, y in ys.items():
                if TL_ZSCORE:                                  # 평균 · 표준편차는 z 구간에서, 변환은 전체에 적용
                    y = (y - y[zm].mean()) / y[zm].std()
                out[ch].append(np.bincount(idx, weights=y[show], minlength=len(cx)) / cnt)
            for bk, key in (('dist', 'dist_fip'), ('spd', 'spd_fip')):     # 행동 (정규화 안 함)
                v = np.interp(ev + g, t, s_['beh'][key], left=np.nan, right=np.nan)
                out[bk].append(np.bincount(idx, weights=np.nan_to_num(v[show]), minlength=len(cx)) / cnt)
            ani.append(s_['animal'])
    return cx, {ch: unit_rows(np.array(v), ani) for ch, v in out.items()}, len(set(ani)), len(ani)


def plot_threat_timeline(sessions, title, save_path=None, with_beh=False):
    # with_beh=True: 채널 행 위에 거리 · 속도 행 (TLB_ROWS, TLB_H 아래에 정의)
    w = 'bold' if TL_BOLD else 'normal'
    rc = {'font.size': TL_FONT, 'font.weight': w, 'axes.labelweight': w, 'axes.labelsize': TL_FONT + 1,
          'xtick.labelsize': TL_FONT, 'ytick.labelsize': TL_FONT, 'axes.linewidth': 1.3,
          'xtick.major.width': 1.3, 'ytick.major.width': 1.3}
    with plt.rc_context(rc):
        return _plot_threat_timeline(sessions, title, save_path, w, with_beh)


def _plot_threat_timeline(sessions, title, save_path, w, with_beh=False):
    data = [tl_collect(sessions, st, win, TL_BIN) for st, _, _, win in TL_PANELS]
    wr = [w[1] - w[0] for *_, w in TL_PANELS]
    if with_beh:      # 행 사이 기본 간격은 작게, 묶음 사이 (행동 ↔ 신호, 신호 ↔ 신호) 는 빈 행으로 띄운다
        rowspec = [('beh',) + tuple(b) for b in TLB_ROWS]
        hr = [TLB_H] * len(TLB_ROWS)
        for i, ch in enumerate(SHORTS):
            rowspec += [('gap',), ('sig', ch)]
            hr += [TLB_GAP_BEH if i == 0 else TLB_GAP_SIG, 1.0]
        hs = TLB_HSPACE
    else:
        rowspec = [('sig', ch) for ch in SHORTS]
        hr = [1.0] * len(SHORTS)
        hs = 0.38
    nr = len(hr)
    H = 2.5 * sum(hr) + 2.3                                     # 그림 높이 (inch)
    f = lambda inch: inch / H                                   # inch → figure 비율
    top, bot = 1 - f(1.6), f(0.95)
    ax_h = H * (top - bot) / (sum(hr) * (1 + hs * (nr - 1) / nr))   # 채널 행 그래프 높이 (inch)
    W = TL_ASPECT * ax_h + 1.5                                  # 그래프 폭 + 왼쪽 y 축 이름 · 여백
    fig, ax = plt.subplots(nr, len(TL_PANELS), figsize=(W, H), squeeze=False, sharey='row',
                           gridspec_kw=dict(width_ratios=wr, height_ratios=hr, wspace=0.10, hspace=hs))
    fig.subplots_adjust(left=1.3 / W, right=1 - 0.2 / W, top=top, bottom=bot)
    rows = []
    for j, ((st, name, xl, win), (cx, D, n_mice, n_tr)) in enumerate(zip(TL_PANELS, data)):
        for r, spec in enumerate(rowspec):
            a = ax[r, j]
            if spec[0] == 'gap':                               # 빈 행 (간격용)
                a.set_visible(False)
                continue
            a.axvline(0, color='k', ls='--', lw=1.1)
            a.set_xlim(win)
            a.xaxis.set_major_locator(MultipleLocator(TL_XTICK))
            if j > 0:
                a.spines['left'].set_visible(False); a.tick_params(left=False)
            if spec[0] == 'beh':                               # 거리 · 속도 행
                _, bk, lab, col = spec
                M = D[bk]
                if len(M):
                    mu = np.nanmean(M, 0)
                    se = np.nanstd(M, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(M), 0))
                    a.plot(cx, mu, color=col, lw=2.0)
                    a.fill_between(cx, mu - se, mu + se, color=col, alpha=.25, lw=0)
                    rows += [dict(panel=name, channel=bk, time_s=round(x, 3), mean=m, sem=s_, **{UNIT_COL: len(M)})
                             for x, m, s_ in zip(cx, mu, se)]
                a.yaxis.set_major_locator(plt.MaxNLocator(2))
                a.tick_params(labelbottom=False)
                if j == 0:
                    a.set_ylabel(lab, linespacing=1.2, rotation=0, ha='right', va='center', labelpad=10)   # 가로 행 이름
                continue
            ch = spec[1]                                       # 채널 행
            M = D[ch]
            if len(M):
                mu = np.nanmean(M, 0)
                se = np.nanstd(M, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(M), 0))
                a.errorbar(cx, mu, yerr=se, color=COL[ch], lw=1.8, elinewidth=1.3, capsize=0)
                rows += [dict(panel=name, channel=ch, time_s=round(x, 3), mean=m, sem=s_, **{UNIT_COL: len(M)}, trials=n_tr)
                         for x, m, s_ in zip(cx, mu, se)]
            if j == 0:
                chn = 'Ca²⁺' if ch == 'Ca' else ch          # 굵은 글씨가 적용되도록 일반 문자로
                a.set_ylabel(f'[{chn}]\n{Y_LABEL}', linespacing=1.5)
            if r == nr - 1:
                a.set_xlabel(xl)
            if spec == next(sp for sp in rowspec if sp[0] == 'sig') and TL_SHOW_N:    # 첫 채널 행에 trial 수
                a.text(TL_N_POS[j][0], .98, f'{n_tr} trials\n{_mice(n_mice)}', transform=a.transAxes,
                       ha=TL_N_POS[j][1], va='top', fontsize=TL_N_FONT, color='k', weight=w)

    for r, spec in enumerate(rowspec):                     # 행동 행: 세 패널을 다 그린 뒤 0 부터 최대값까지
        if spec[0] == 'beh':
            hi = max(np.nanmax(np.nanmean(D[spec[1]], 0) + np.nan_to_num(np.nanstd(D[spec[1]], 0, ddof=1) / np.sqrt(len(D[spec[1]]))))
                     for _c, D, _n, _t in data if len(D[spec[1]]))
            ax[r, 0].set_ylim(0, hi * 1.08)

    # ── 위 막대: Threat (on → off), Shelter (shelter-in → 끝) ──
    inv = fig.transFigure.inverted()
    fx = lambda a, x: inv.transform(a.transData.transform((x, 0)))[0]
    x_on, x_in, x_off = fx(ax[0, 0], 0), fx(ax[0, 1], 0), fx(ax[0, 2], 0)
    x_end = fx(ax[0, 2], TL_PANELS[2][3][1])
    for (lab, x0, x1, y) in (('Shelter', x_in, x_end, top + f(0.10)), ('Threat', x_on, x_off, top + f(0.44))):
        fig.add_artist(Rectangle((x0, y), x1 - x0, f(0.28), transform=fig.transFigure,
                                 color=TL_BAR_COL[lab], lw=0, zorder=0))
        fig.text((x0 + x1) / 2, y + f(0.14), lab, ha='center', va='center', fontsize=TL_FONT + 1, weight=w)
    for x, (_, name, _, _) in zip((x_on, x_in, x_off), TL_PANELS):
        fig.text(x, top + f(0.74), '▼', ha='center', va='bottom', fontsize=TL_FONT - 2)
        fig.text(x, top + f(0.93), name, ha='center', va='bottom', fontsize=TL_FONT + 3, style='italic', weight=w)
    fig.suptitle(title, y=1 - f(0.02), va='top', fontsize=TL_FONT - 1, weight=w)

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        pd.DataFrame(rows).to_excel(save_path.replace('.png', '.xlsx'), index=False)
        print(f'  saved: {save_path}')
    return fig


# ── 설정 ──────────────────────────────────────────────────────────────────
TB_HEIGHT       = [0.28, 0.28, 0.9]         # 거리 / 속도 / 채널 trace 한 행 (채널마다 한 행씩) 높이 비
TB_COL_DIST     = '#37474f'                 # 거리 선 색
TB_COL_SPD      = '#ff8c1a'                 # 속도 선 색
TB_COL_EVENT    = 'k'                       # 0 s 선 색 (검은 점선)
TB_EVENT_LW     = 1.0                       # 0 s 선 굵기
TB_COL_SHADE    = '#f0f0f0'                 # shelter 안 음영 색
TB_SHELTER_FRAC = 0.5                       # 회색 음영 = 이 비율 이상의 trial 이 shelter 안에 있는 시간 구간
TB_PANEL_W      = 2.9 * 0.8                 # state 패널 하나의 가로 폭 (inch)
TB_SHARE_Y      = True                      # 신호 trace 행: 모든 state 에서 같은 y 범위
TB_SHARE_Y_BEH  = False                     # 거리 · 속도 행: True = 모든 state 같은 범위 / False = 패널마다 자기 범위 (0 부터)


def collect_beh(sessions, grid):
    # collect_bins 와 같은 trial 로 거리 · 속도 · shelter 안 여부를 모은다. {state: {키: 반복 단위 × 시간 배열}}
    # ('animal' 이면 동물마다 trial 평균 → shelter 안 비율도 동물 평균들의 평균)
    out = {st: {k: [] for k in ('dist_fip', 'spd_fip', 'in_shelter')} for st in STATES}
    ani = {st: [] for st in STATES}
    for s_ in sessions:
        if s_.get('fip_t') is None or any(k not in s_.get('sigs', {}) for k in CHANNELS):
            continue
        t, fs = s_['fip_t'], s_['fps_fip']
        g = tgrid(-PRE_S, POST_S, fs)
        g_on = np.asarray(s_['beh']['general_on'], float)            # shelter 방문 (3 s 이상 머문 방문)
        g_off = np.asarray(s_['beh']['general_off'], float)
        fit = (lambda v: np.interp(grid, g, v)) if len(g) != len(grid) else (lambda v: v)
        for st in STATES:
            zm = tmask(g, -TRIAL_PRE_S[st], POST_S, fs)
            for ev in np.asarray(s_['states2'][st], float):
                ys = [np.interp(ev + g, t, s_['sigs'][k], left=np.nan, right=np.nan) for k in CHANNELS]
                if any(np.isnan(y).any() for y in ys):
                    continue                                   # trace 와 같은 제외 기준
                for k in ('dist_fip', 'spd_fip'):
                    v = np.interp(ev + g, t, s_['beh'][k], left=np.nan, right=np.nan)
                    out[st][k].append(fit(np.where(zm, v, np.nan)))
                tt = ev + g
                ins = np.any((tt[:, None] >= g_on[None, :]) & (tt[:, None] <= g_off[None, :]), axis=1).astype(float)
                out[st]['in_shelter'].append(fit(np.where(zm, ins, np.nan)))
                ani[st].append(s_['animal'])
    return {st: {k: unit_rows(np.asarray(v, float), ani[st]) for k, v in d.items()} for st, d in out.items()}


def _mean_sem(M):
    M = np.asarray(M, float)
    return np.nanmean(M, 0), np.nanstd(M, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(M), 0))


def _tb_xticks():
    """TB_XLIM 안의 x 눈금 (X_TICK_S 간격)."""
    return np.arange(np.ceil(TB_XLIM[0] / X_TICK_S - 1e-9) * X_TICK_S, TB_XLIM[1] + 1e-9, X_TICK_S)


def _shelter_spans(frac, grid):
    inside = np.nan_to_num(frac) >= TB_SHELTER_FRAC
    e = np.diff(np.r_[0, inside.astype(int), 0])
    dt = grid[1] - grid[0]
    return [(grid[a], grid[b - 1] + dt) for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0])]


def plot_trace_behavior(res, sessions, title, save_path=None):
    grid, traces, df = res['grid'], res['traces'], res['bins']
    beh = collect_beh(sessions, grid)
    sts = [s for s in STATES if len(traces[s][SHORTS[0]])]
    hr = TB_HEIGHT[:2] + [TB_HEIGHT[2]] * len(SHORTS)          # 채널마다 trace 한 행
    nr = len(hr)
    fig, ax = plt.subplots(nr, len(sts), figsize=(TB_PANEL_W * len(sts), 2.1 * sum(hr)), squeeze=False,
                           sharex=True, gridspec_kw=dict(height_ratios=hr, hspace=0.22))
    for j, st in enumerate(sts):
        d = df[df.state == st]
        B = beh[st]
        spans = _shelter_spans(np.nanmean(B['in_shelter'], 0), grid)
        # ── 1: 거리 ──
        a = ax[0, j]
        mu, se = _mean_sem(B['dist_fip'])
        a.plot(grid, mu, color=TB_COL_DIST, lw=2.2)
        a.fill_between(grid, mu - se, mu + se, color=TB_COL_DIST, alpha=.25, lw=0)
        a.set_title(f'{STATE_TITLE[st]}\n({n_desc(d)})', fontsize=9)
        # ── 2: 속도 ──
        a = ax[1, j]
        mu, se = _mean_sem(B['spd_fip'])
        a.plot(grid, mu, color=TB_COL_SPD, lw=2.2)
        a.fill_between(grid, mu - se, mu + se, color=TB_COL_SPD, alpha=.3, lw=0)
        # ── 3~: 채널별 z-score trace (채널마다 한 행) ──
        for r, ch in enumerate(SHORTS, start=2):
            a = ax[r, j]
            mu, se = _mean_sem(unit_rows(traces[st][ch], res['trace_animals'][st]))
            a.plot(grid, mu, color=COL[ch], lw=1.6)
            a.fill_between(grid, mu - se, mu + se, color=COL[ch], alpha=.25, lw=0)
            a.axhline(0, color='#bbbbbb', lw=.6, zorder=1)
        if DUAL:
            tw = res['twoway']
            tw = tw[(tw.state == st) & (tw.effect == 'channel × bin')].iloc[0]
            ax[2, j].text(.02, .98, f'channel×time\n{p_txt(tw.p_GG, tw.sig)}', transform=ax[2, j].transAxes,
                          va='top', fontsize=7.5)
        ax[-1, j].set_xlabel('Time (s)')
        # ── 공통: 0 s 빨간 점선, shelter 안 음영 ──
        for r in range(nr):
            ax[r, j].axvline(0, color=TB_COL_EVENT, ls='--', lw=TB_EVENT_LW, zorder=5)
            for x0, x1 in spans:
                ax[r, j].axvspan(x0, x1, color=TB_COL_SHADE, zorder=0, lw=0)
            ax[r, j].yaxis.set_major_locator(plt.MaxNLocator(3))
            ax[r, j].tick_params(axis='y', labelsize=8)
            ax[r, j].set_xlim(*TB_XLIM); ax[r, j].set_xticks(_tb_xticks()); ax[r, j].tick_params(axis='x', labelsize=8)
        if j == 0:                                             # 행 이름: 첫 패널 왼쪽에 가로로
            ax[0, j].set_ylabel('Distance\nto shelter\n(cm)', fontsize=8.5, rotation=0, ha='right', va='center', labelpad=12)
            ax[1, j].set_ylabel('Speed\n(cm/s)', fontsize=8.5, rotation=0, ha='right', va='center', labelpad=12)
        if not TB_SHARE_Y_BEH:
            for r in (0, 1):
                ax[r, j].set_ylim(bottom=0)
        if j == 0:
            for r, ch in enumerate(SHORTS, start=2):
                ax[r, j].set_ylabel(f'[{_chl(ch)}]\n{Y_LABEL}', fontsize=8.5, color=COL[ch])
    if TB_SHARE_Y:                                             # 행마다 모든 state 에서 같은 y 범위
        for r in range(0 if TB_SHARE_Y_BEH else 2, nr):
            lims = np.array([ax[r, j].get_ylim() for j in range(len(sts))])
            for j in range(len(sts)):
                ax[r, j].set_ylim(lims[:, 0].min(), lims[:, 1].max())
    plt.tight_layout()
    top = max(ax[0, j].get_position().y1 for j in range(len(sts)))
    fig.text(0.5, top + 0.55 / fig.get_size_inches()[1], title, ha='center', va='bottom', fontsize=11)   # 패널 제목 위 (저장 시 포함)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        print(f'  saved: {save_path}')
    return fig


# ── 설정 ──────────────────────────────────────────────────────────────────
TBS_MARK    = 'both'     # 아래 bin 행 표시: 'anova' (막대) / 'posthoc' (괄호) / 'both'
TBS_H_BIN   = 0.9        # 채널별 bin 행 높이 (TB_HEIGHT 와 같은 단위)
TBS_H_DELTA = 1.1        # Δ 비교 행 높이
TBS_UNIT    = 2.1        # 높이 1 = 이 inch


def _tbs_bin_row(a, res, st, ch, mark):
    # plot_figure 의 채널별 bin 행과 같은 내용
    bins, bw = res['BINS'], res['bw']
    df, oneway, post = res['bins'], res['oneway'], res['posthoc']
    dc = df[(df.state == st) & (df.channel == ch)]
    m = dc.groupby('bin').value.mean(); s = dc.groupby('bin').value.sem().fillna(0)
    a.errorbar(m.index, m.values, yerr=s.values, fmt='o', color=COL[ch], ms=5, capsize=2.5, lw=1.2)
    a.axhline(0, color='#bbb', lw=.6)
    a.set_xticks(bins[st]); a.set_xlim(bins[st][0] - .6 * bw, bins[st][-1] + .6 * bw)
    a.tick_params(axis='x', labelsize=8 if len(bins[st]) <= 4 else 6.5)
    a.tick_params(axis='y', labelsize=8)
    o = oneway[(oneway.state == st) & (oneway.channel == ch)].iloc[0]
    top, bot = float((m + s).max()), float((m - s).min()); rg = max(top - bot, .2)
    h = top + .10 * rg
    if mark in ('anova', 'both'):
        if np.isfinite(o.p_GG):                                             # 통계 n/a 면 막대 없이 글씨만
            a.plot([bins[st][0], bins[st][-1]], [h, h], color='k', lw=1)
        a.text(np.mean(bins[st]), h + .02 * rg, (f'{o.sig}  (RM ANOVA P = {o.p_GG:.2g})' if np.isfinite(o.p_GG) else p_txt(np.nan)),
               ha='center', va='bottom', fontsize=7)
        h += .34 * rg                                          # ANOVA 글씨 위로 괄호가 올라가게
        a.set_title(f'[{_chl(ch)}]', fontsize=9, color=COL[ch])
    else:
        a.set_title(f'[{_chl(ch)}]  RM ANOVA ' + (f'{o.sig} (P = {o.p_GG:.2g})' if np.isfinite(o.p_GG) else p_txt(np.nan)), fontsize=8.5, color=COL[ch])
    if mark in ('posthoc', 'both') and o.p_GG < ALPHA:
        ph = post[(post.state == st) & (post.channel == ch) & (post.p_bonf < ALPHA)].copy()
        ph['span'] = (ph.bin_B - ph.bin_A).abs()
        for _, q in ph.sort_values('span').iterrows():
            x0, x1 = sorted([q.bin_A, q.bin_B])
            a.plot([x0, x0, x1, x1], [h - .03 * rg, h, h, h - .03 * rg], color='k', lw=.8)
            a.text((x0 + x1) / 2, h + .005 * rg, q.sig, ha='center', va='bottom', fontsize=8)
            h += .22 * rg
    a.set_ylim(top=max(a.get_ylim()[1], h + .05 * rg))


def _tbs_delta_row(a, res, st):
    # plot_figure 의 Δ 비교 행과 같은 내용
    dd, iut = res['delta'], res['IUT']
    w = dd[dd.state == st].set_index(['unit', 'channel'])[['pre', 'post']].unstack('channel')
    tr = pd.DataFrame({'dG': w[('post', G)] - w[('pre', G)], 'dR': w[('post', R)] - w[('pre', R)]})
    for _, q in tr.iterrows():                                         # 회색 선 = 반복 단위 (동물) 하나
        a.plot([0, 1], [q.dG, q.dR], color='#d0d0d0' if len(tr) > 12 else '#a8a8a8', lw=.6 if len(tr) > 12 else 1.0, zorder=1)
    for x, c, cc in ((-.18, 'dG', COL[G]), (1.18, 'dR', COL[R])):
        a.errorbar(x, tr[c].mean(), yerr=np.nan_to_num(tr[c].sem()), fmt='s', color=cc, ms=6, capsize=3, lw=1.5, zorder=4)
    a.axhline(0, color='#888', ls='--', lw=.7)
    a.set_xticks([0, 1]); a.set_xticklabels([f'Δ{_chl(G)}', f'Δ{_chl(R)}']); a.set_xlim(-.45, 1.45)
    a.tick_params(axis='y', labelsize=8)
    o = iut[iut.state == st].iloc[0]
    txt = f'Δ = {delta_desc(st)}\ninteraction {p_txt(o.interaction_p, o.interaction_sig)}'
    txt += (f'\nIUT {o.hypothesis}\n {p_txt(o.IUT_p, o.IUT_sig)}' if o.IUT_test != 'none' else '\nIUT: 검정 안 함\n')
    a.set_title(txt, fontsize=7.3)


def plot_trace_behavior_stats(res, sessions, title, mark='both', save_path=None, states=None):
    # states: 그릴 state 목록 (None = 전부)
    grid, traces, df = res['grid'], res['traces'], res['bins']
    beh = collect_beh(sessions, grid)
    sts = [s for s in (states or STATES) if len(traces[s][SHORTS[0]])]
    hu = TB_HEIGHT[:2] + [TB_HEIGHT[2]] * len(SHORTS)          # 위: 거리 / 속도 / 채널 trace
    hl = [TBS_H_BIN] * len(SHORTS) + ([TBS_H_DELTA] if DUAL else [])   # 아래: 채널 bin / Δ
    H = TBS_UNIT * (sum(hu) + sum(hl)) + 2.2
    fig = plt.figure(figsize=(TB_PANEL_W * len(sts), H))
    outer = fig.add_gridspec(2, 1, height_ratios=[sum(hu), sum(hl)], hspace=0.63 / np.mean([sum(hu), sum(hl)]),   # 위 · 아래 묶음 간격 (채널 수와 무관하게 일정)
                             
                             left=0.06, right=0.99, top=1 - 0.8 / H, bottom=0.4 / H)
    gu = outer[0].subgridspec(len(hu), len(sts), height_ratios=hu, hspace=0.22, wspace=0.48)
    gl = outer[1].subgridspec(len(hl), len(sts), height_ratios=hl, hspace=0.75, wspace=0.48)
    axu = np.array([[fig.add_subplot(gu[r, j]) for j in range(len(sts))] for r in range(len(hu))])
    axl = np.array([[fig.add_subplot(gl[r, j]) for j in range(len(sts))] for r in range(len(hl))])

    for j, st in enumerate(sts):
        d = df[df.state == st]
        B = beh[st]
        spans = _shelter_spans(np.nanmean(B['in_shelter'], 0), grid)
        # ── 위: 거리 · 속도 · 채널 trace (plot_trace_behavior 와 같음) ──
        for r, (k, col, al) in enumerate((('dist_fip', TB_COL_DIST, .25), ('spd_fip', TB_COL_SPD, .3))):
            mu, se = _mean_sem(B[k])
            axu[r, j].plot(grid, mu, color=col, lw=2.2)
            axu[r, j].fill_between(grid, mu - se, mu + se, color=col, alpha=al, lw=0)
        axu[0, j].set_title(f'{STATE_TITLE[st]}\n({n_desc(d)})', fontsize=9)
        for r, ch in enumerate(SHORTS, start=2):
            mu, se = _mean_sem(unit_rows(traces[st][ch], res['trace_animals'][st]))
            axu[r, j].plot(grid, mu, color=COL[ch], lw=1.6)
            axu[r, j].fill_between(grid, mu - se, mu + se, color=COL[ch], alpha=.25, lw=0)
            axu[r, j].axhline(0, color='#bbbbbb', lw=.6, zorder=1)
        if DUAL:
            tw = res['twoway']
            tw = tw[(tw.state == st) & (tw.effect == 'channel × bin')].iloc[0]
            axu[2, j].text(.02, .98, f'channel×time\n{p_txt(tw.p_GG, tw.sig)}', transform=axu[2, j].transAxes,
                           va='top', fontsize=7)
        for r in range(len(hu)):
            a = axu[r, j]
            a.axvline(0, color=TB_COL_EVENT, ls='--', lw=TB_EVENT_LW, zorder=5)
            for x0, x1 in spans:
                a.axvspan(x0, x1, color=TB_COL_SHADE, zorder=0, lw=0)
            a.yaxis.set_major_locator(plt.MaxNLocator(3))
            a.tick_params(axis='y', labelsize=8)
            a.set_xlim(*TB_XLIM); a.set_xticks(_tb_xticks()); a.tick_params(axis='x', labelsize=8)
            if r < len(hu) - 1:
                a.tick_params(labelbottom=False)
        axu[-1, j].set_xlabel('Time (s)')
        # ── 아래: 채널별 bin + 통계, Δ 비교 (plot_figure 와 같음) ──
        for r, ch in enumerate(SHORTS):
            _tbs_bin_row(axl[r, j], res, st, ch, mark)
        axl[len(SHORTS) - 1, j].set_xlabel(f"Time bin start (s), {res['bw']:g} s bins", fontsize=8.5)
        if DUAL:
            _tbs_delta_row(axl[-1, j], res, st)
        if j == 0:                                             # 행 이름: 첫 패널 왼쪽에 가로로
            axu[0, j].set_ylabel('Distance\nto shelter\n(cm)', fontsize=8.5, rotation=0, ha='right', va='center', labelpad=12)
            axu[1, j].set_ylabel('Speed\n(cm/s)', fontsize=8.5, rotation=0, ha='right', va='center', labelpad=12)
        if not TB_SHARE_Y_BEH:
            for r in (0, 1):
                axu[r, j].set_ylim(bottom=0)
        if j == 0:
            for r, ch in enumerate(SHORTS, start=2):
                axu[r, j].set_ylabel(f'[{_chl(ch)}]\n{Y_LABEL}', fontsize=8.5, color=COL[ch])
            for r, ch in enumerate(SHORTS):
                axl[r, j].set_ylabel(f'[{_chl(ch)}]\n{Y_LABEL}', fontsize=8.5, color=COL[ch])
            if DUAL:
                axl[-1, j].set_ylabel('Δ (post − pre)', fontsize=8.5)
    if TB_SHARE_Y:                                             # 위쪽 행: 모든 state 에서 같은 y 범위
        for r in range(0 if TB_SHARE_Y_BEH else 2, len(hu)):
            lims = np.array([axu[r, j].get_ylim() for j in range(len(sts))])
            for j in range(len(sts)):
                axu[r, j].set_ylim(lims[:, 0].min(), lims[:, 1].max())
    top = max(axu[0, j].get_position().y1 for j in range(len(sts)))
    fig.text(0.5, top + 0.55 / H, title, ha='center', va='bottom', fontsize=11)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        print(f'  saved: {save_path}')
    return fig


TBS_SUB_STATES = ['learning_entry', 'spont_entry', 'threat_onset', 'threat_entry']   # 그릴 state (순서대로)


# ── 설정 ──────────────────────────────────────────────────────────────────
ESC_RUN_THR   = 20.0          # cm/s. 달리기 시작 판정 속도
ESC_RUN_MIN_S = 0.2           # s. 이 시간 이상 유지해야 달리기로 인정
ESC_WIN       = (-3.0, 3.0)   # s. 정렬 그림 시간 범위
ESC_FS_WIN    = (-2.0, 8.0)   # s. fast / slow 그림의 threat onset 기준 그림 범위
ESC_DT        = 0.05          # s. 그림용 시간 간격
ESC_ALIGNS    = [('onset', 'Threat onset'), ('run', 'Escape run onset'), ('entry', 'Shelter entry')]


def collect_escape_trials(sessions):
    # 도피 trial 마다 threat onset · 달리기 시작 · 진입 시각과 각 정렬의 신호 · 속도 · 거리 조각을 모은다
    trials = []
    for s_ in sessions:
        if s_.get('fip_t') is None or any(k not in s_.get('sigs', {}) for k in CHANNELS):
            continue
        t = s_['fip_t']; spd = s_['beh']['spd_fip']; dist = s_['beh']['dist_fip']
        nmin = max(1, int(round(ESC_RUN_MIN_S / float(np.median(np.diff(t))))))
        on = np.asarray(s_['states']['threat_onset'], float)      # 분류 단계의 짝 (거리 필터 전, 같은 순서)
        en = np.asarray(s_['states']['threat_entry'], float)
        sn = s_['animal_id'].split(' / ')[-1]
        for a, e in zip(on, en):
            idx = np.where((t >= a) & (t <= e))[0]
            above = spd[idx] >= ESC_RUN_THR
            hit = [i for i in range(len(above) - nmin + 1) if above[i:i + nmin].all()]
            if not hit:
                continue                                        # 달리기 없음 → 제외
            r = t[idx[hit[0]]]
            ref = (t >= a - 3) & (t <= e + 3)                   # z-score 기준 구간
            norm = {}
            for k in CHANNELS:
                y = s_['sigs'][k]
                mu, sd = (np.nanmean(y[ref]), np.nanstd(y[ref])) if TRIAL_ZSCORE else (0.0, 1.0)
                norm[CH_SHORT[k]] = (y, mu, sd)
            segs, ok = {}, True
            for key, ev, win in (('onset', a, ESC_WIN), ('run', r, ESC_WIN), ('entry', e, ESC_WIN),
                                 ('onset_long', a, ESC_FS_WIN)):
                gg = dgrid(win[0], win[1], ESC_DT)
                sg = {ch: (np.interp(ev + gg, t, y, left=np.nan, right=np.nan) - mu) / sd for ch, (y, mu, sd) in norm.items()}
                sg['spd'] = np.interp(ev + gg, t, spd, left=np.nan, right=np.nan)
                sg['dist'] = np.interp(ev + gg, t, dist, left=np.nan, right=np.nan)
                if any(np.isnan(v).any() for v in sg.values()):
                    ok = False; break
                segs[key] = sg
            if ok:
                trials.append(dict(session=sn, animal=s_['animal'], onset=a, run=r, entry=e,
                                   run_lat=r - a, lat=e - a, segs=segs))
    return trials


def _esc_mean_sem(trials, key, var):
    # 'animal': 동물마다 trial 평균 → 동물 평균들의 평균 ± s.e.m. / 'trial': 모든 trial
    M = unit_rows(np.vstack([tr['segs'][key][var] for tr in trials]), [tr['animal'] for tr in trials])
    return M.mean(0), (M.std(0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else np.zeros(M.shape[1]))


def plot_escape_align(trials, title, save_path=None):
    gg = dgrid(ESC_WIN[0], ESC_WIN[1], ESC_DT)
    rows = [('dist', 'Distance\n(cm)', TB_COL_DIST, 0.45), ('spd', 'Speed\n(cm/s)', TB_COL_SPD, 0.45)] + \
           [(ch, f'[{_chl(ch)}]\n{Y_LABEL}', COL[ch], 1.0) for ch in SHORTS]
    fig, ax = plt.subplots(len(rows), len(ESC_ALIGNS), figsize=(3.2 * len(ESC_ALIGNS), 2.1 * sum(r[3] for r in rows) + 0.6),
                           squeeze=False, sharex=True, gridspec_kw=dict(height_ratios=[r[3] for r in rows], hspace=0.22))
    med = {k: np.median([tr[k] for tr in trials]) for k in ('onset', 'run', 'entry')}
    peaks = []
    for j, (key, name) in enumerate(ESC_ALIGNS):
        for r, (var, lab, col, _) in enumerate(rows):
            a = ax[r, j]
            mu, se = _esc_mean_sem(trials, key, var)
            a.plot(gg, mu, color=col, lw=2.0)
            a.fill_between(gg, mu - se, mu + se, color=col, alpha=.25, lw=0)
            a.axvline(0, color=TB_COL_EVENT, ls='--', lw=TB_EVENT_LW, zorder=5)
            for other, _n in ESC_ALIGNS:                         # 다른 사건의 중앙값 시점 (회색 점선)
                if other != key:
                    x = np.median([tr[other] - tr[key] for tr in trials])
                    if ESC_WIN[0] < x < ESC_WIN[1]:
                        a.axvline(x, color='#888888', ls=':', lw=1.1)
                        if r == 0:
                            a.text(x, 1.02, _n.split()[-1] if other != 'run' else 'run', transform=a.get_xaxis_transform(),
                                   ha='center', va='bottom', fontsize=7, color='#666666')
            a.yaxis.set_major_locator(plt.MaxNLocator(3)); a.tick_params(labelsize=8)
            a.set_xlim(*ESC_WIN)
            if j == 0:
                a.set_ylabel(lab, fontsize=8.5, color=col if var in SHORTS else 'k')
            if var in SHORTS:
                ip = int(np.argmax(mu))
                peaks.append(dict(channel=var, align=name, n_mice=len({tr['animal'] for tr in trials}), n_trials=len(trials),
                                  peak=round(float(mu[ip]), 3),
                                  peak_time_s=round(float(gg[ip]), 2),
                                  peak_minus_pre=round(float(mu[ip] - mu[gg < -2].mean()), 3)))
        ax[0, j].set_title(f'aligned to {name}', fontsize=10, pad=14)
        ax[-1, j].set_xlabel(f'Time from {name.lower()} (s)')
    for r in range(len(rows)):                                  # 행마다 같은 y 범위
        lims = np.array([ax[r, j].get_ylim() for j in range(len(ESC_ALIGNS))])
        for j in range(len(ESC_ALIGNS)):
            ax[r, j].set_ylim(lims[:, 0].min(), lims[:, 1].max())
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    pk = pd.DataFrame(peaks)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        lat = pd.DataFrame([{k: tr[k] for k in ('session', 'animal', 'onset', 'run', 'entry', 'run_lat', 'lat')} for tr in trials])
        with pd.ExcelWriter(save_path.replace('.png', '.xlsx')) as w:
            pk.to_excel(w, sheet_name='peak_by_alignment', index=False)
            lat.to_excel(w, sheet_name='trial_times', index=False)
        print(f'  saved: {save_path}')
    return fig, pk


ESC_SPLIT_S = None      # s. 빠른 / 느린 도피 기준 (None = 진입 시간 중앙값)
ESC_FS_TEST = [(0.0, 2.0), (2.0, 6.0)]   # Welch t 비교 구간 (threat onset 기준, s)


def plot_escape_fast_slow(trials, title, save_path=None):
    lat = np.array([tr['lat'] for tr in trials])
    thr = float(np.median(lat)) if ESC_SPLIT_S is None else float(ESC_SPLIT_S)
    grp = {'fast': [tr for tr in trials if tr['lat'] <= thr], 'slow': [tr for tr in trials if tr['lat'] > thr]}
    sty = {'fast': dict(ls='-', alpha=1.0), 'slow': dict(ls='--', alpha=0.75)}
    g_long = dgrid(ESC_FS_WIN[0], ESC_FS_WIN[1], ESC_DT)
    g_ent = dgrid(ESC_WIN[0], ESC_WIN[1], ESC_DT)
    rows = [('spd', 'Speed\n(cm/s)', TB_COL_SPD, 0.5)] + [(ch, f'[{_chl(ch)}]\n{Y_LABEL}', COL[ch], 1.0) for ch in SHORTS]
    wr = [ESC_FS_WIN[1] - ESC_FS_WIN[0], ESC_WIN[1] - ESC_WIN[0]]
    fig, ax = plt.subplots(len(rows), 2, figsize=(0.55 * sum(wr) + 1.5, 2.1 * sum(r[3] for r in rows) + 0.8), squeeze=False,
                           gridspec_kw=dict(height_ratios=[r[3] for r in rows], width_ratios=wr, hspace=0.25, wspace=0.12))
    tests = []
    for r, (var, lab, col, _) in enumerate(rows):
        for gname, trs in grp.items():
            if len(trs) < 2:
                continue
            n_lbl = (f"{_mice(len({tr['animal'] for tr in trs}))}, {len(trs)} trials" if STAT_UNIT == 'animal' else f'{len(trs)}')
            lbl = f"{gname} (lat {'≤' if gname == 'fast' else '>'} {thr:.1f} s, n = {n_lbl})"
            for j, (key, gg) in enumerate((('onset_long', g_long), ('entry', g_ent))):
                mu, se = _esc_mean_sem(trs, key, var)
                ax[r, j].plot(gg, mu, color=col, lw=1.8, label=lbl, **sty[gname])
                ax[r, j].fill_between(gg, mu - se, mu + se, color=col, alpha=.15 * sty[gname]['alpha'], lw=0)
            ax[r, 0].axvline(np.median([tr['lat'] for tr in trs]), color='#666666', lw=1.1, **{'ls': ':' if gname == 'fast' else '-.'})
        for j, win in enumerate((ESC_FS_WIN, ESC_WIN)):
            ax[r, j].axvline(0, color=TB_COL_EVENT, ls='--', lw=TB_EVENT_LW, zorder=5)
            ax[r, j].set_xlim(*win); ax[r, j].tick_params(labelsize=8)
            ax[r, j].yaxis.set_major_locator(plt.MaxNLocator(3))
        lims = np.array([ax[r, j].get_ylim() for j in range(2)])
        for j in range(2):
            ax[r, j].set_ylim(lims[:, 0].min(), lims[:, 1].max())
        ax[r, 1].tick_params(labelleft=False)
        ax[r, 0].set_ylabel(lab, fontsize=8.5, color=col if var in SHORTS else 'k')
        if var in SHORTS and all(len(v) >= 2 for v in grp.values()):   # 그룹 비교 (threat onset 기준 구간 평균)
            for (x0, x1) in ESC_FS_TEST:
                m = (g_long >= x0) & (g_long < x1)
                vals = {gname: pd.DataFrame([dict(animal=tr['animal'], v=tr['segs']['onset_long'][var][m].mean()) for tr in trs])
                        for gname, trs in grp.items()}
                if STAT_UNIT == 'animal':            # 동물마다 빠른 · 느린 도피 평균 → 두 그룹이 다 있는 동물끼리 paired t
                    pm = pd.concat({g: v.groupby('animal').v.mean() for g, v in vals.items()}, axis=1).dropna()
                    test, n, fm, sm_ = 'paired t (mouse means)', len(pm), pm['fast'].mean(), pm['slow'].mean()
                    t_, p_ = stats.ttest_rel(pm['fast'], pm['slow']) if n >= MIN_ANIMALS else (np.nan, np.nan)
                else:                                # trial 끼리 Welch t (예전 방식)
                    test, n = 'Welch t (trials)', f"{len(vals['fast'])} / {len(vals['slow'])}"
                    fm, sm_ = vals['fast'].v.mean(), vals['slow'].v.mean()
                    t_, p_ = stats.ttest_ind(vals['fast'].v, vals['slow'].v, equal_var=False)
                tests.append(dict(channel=var, window_s=f'{x0:g}–{x1:g}', test=test, n=n, fast_mean=fm, slow_mean=sm_,
                                  t=t_, p=p_, sig=stars(p_)))
    ax[0, 0].legend(frameon=False, fontsize=7.5, loc='upper right')
    ax[0, 0].set_title('aligned to threat onset   (gray lines = median shelter entry per group)', fontsize=9)
    ax[0, 1].set_title('aligned to shelter entry', fontsize=9)
    ax[-1, 0].set_xlabel('Time from threat onset (s)'); ax[-1, 1].set_xlabel('Time from shelter entry (s)')
    tb = pd.DataFrame(tests)
    for r, (var, *_x) in enumerate(rows):                       # 신호 행에 검정 결과 표시
        if var in SHORTS and len(tb):
            q = tb[tb.channel == var]
            ax[r, 0].text(.01, .97, '\n'.join(f"{w} s: fast vs slow " + (f'P = {p:.2g} {sg}' if np.isfinite(p) else f'n/a (n = {n})')
                                              for w, p, sg, n in zip(q.window_s, q.p, q.sig, q.n)),
                          transform=ax[r, 0].transAxes, va='top', fontsize=7.5)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        with pd.ExcelWriter(save_path.replace('.png', '.xlsx')) as w:
            tb.to_excel(w, sheet_name='fast_vs_slow_test', index=False)
            pd.DataFrame([dict(session=tr['session'], animal=tr['animal'], lat=tr['lat'], run_lat=tr['run_lat'],
                               group='fast' if tr['lat'] <= thr else 'slow') for tr in trials]).to_excel(w, sheet_name='trials', index=False)
        print(f'  saved: {save_path}')
    return fig, tb


# ── 설정 ──────────────────────────────────────────────────────────────────
THR_WIN         = (0.0, 0.5)    # s. threat 반응 구간 (onset 기준). 길수록 달리기 제외로 trial 이 줄어든다
THR_PRE         = (-2.0, 0.0)   # s. 비교 구간 (onset 전)
THR_EXCLUDE_RUN = True          # THR_WIN 안에 달리기가 시작된 trial 제외
THR_PLOT_WIN    = (-2.0, 3.0)   # s. 평균 trace 그림 범위
THR_SENS        = [((0.0, 0.5), True), ((0.0, 0.5), False), ((0.0, 0.7), True), ((0.0, 0.7), False),
                   ((0.0, 1.0), True), ((0.0, 1.0), False)]   # 민감도 표: (반응 구간, 달리기 제외 여부)


def collect_threat_responses(sessions):
    # 모든 threat 의 onset 정렬 신호와 반응 값을 모은다
    rows, traces = [], {ch: [] for ch in SHORTS}
    gg = dgrid(THR_PLOT_WIN[0], THR_PLOT_WIN[1], ESC_DT)
    for s_ in sessions:
        if s_.get('fip_t') is None or any(k not in s_.get('sigs', {}) for k in CHANNELS):
            continue
        zw = ztrial_win(s_, 'threat_onset')                     # 통계 그림과 같은 trial z 창
        t = s_['fip_t']; spd = s_['beh']['spd_fip']
        nmin = max(1, int(round(ESC_RUN_MIN_S / float(np.median(np.diff(t))))))
        sn = s_['animal_id'].split(' / ')[-1]; an = s_['animal']
        tab = s_['threat_table']
        for i, a in enumerate(np.asarray(s_['evts']['threat_on'], float)):
            # 달리기 시작 (onset 후 12 s 안)
            idx = np.where((t >= a) & (t <= a + 12))[0]
            above = spd[idx] >= ESC_RUN_THR
            hit = [k for k in range(len(above) - nmin + 1) if above[k:k + nmin].all()]
            run_lat = t[idx[hit[0]]] - a if hit else np.nan
            if THR_EXCLUDE_RUN and np.isfinite(run_lat) and run_lat < THR_WIN[1]:
                continue
            status = tab.loc[tab.threat == i + 1, 'status']
            row = dict(session=sn, animal=an, threat_no=i + 1, onset_s=a, run_lat=run_lat,
                       status=status.iloc[0] if len(status) else '')
            segs, ok = {}, True
            for k in CHANNELS:
                ch = CH_SHORT[k]; y = s_['sigs'][k]
                gz = dgrid(zw[0], zw[1], ESC_DT); gz = gz[gz < zw[1] - 1e-9]   # z 창 (끝 제외)
                yz = np.interp(a + gz, t, y, left=np.nan, right=np.nan)
                yp = np.interp(a + gg, t, y, left=np.nan, right=np.nan)
                if np.isnan(yz).any() or np.isnan(yp).any():
                    ok = False; break
                mu, sd = (yz.mean(), yz.std()) if TRIAL_ZSCORE else (0.0, 1.0)
                yp = (yp - mu) / sd
                segs[ch] = yp
                row[f'{ch}_resp'] = yp[(gg >= THR_WIN[0]) & (gg < THR_WIN[1])].mean() - yp[(gg >= THR_PRE[0]) & (gg < THR_PRE[1])].mean()
            if not ok:
                continue
            for ch, yp in segs.items():
                traces[ch].append(yp)
            rows.append(row)
    return pd.DataFrame(rows), {ch: np.array(v) for ch, v in traces.items()}, gg


def fit_threat_mixed(df, ch):
    # 혼합효과 모형 1 · 2, 동물 차이 우도비 검정, 동물별 BLUP + 동물 평균의 one-sample t (반복 단위 = 동물)
    # trial 이 5 개 미만이거나 동물이 2 마리 미만이면 None (민감도 설정에서 trial 이 다 빠지는 경우 등)
    if f'{ch}_resp' not in df.columns:
        return None
    d = df[['animal', 'threat_no', f'{ch}_resp']].rename(columns={f'{ch}_resp': 'resp'}).dropna()
    if len(d) < 5 or d.animal.nunique() < 2:
        return None
    m1 = smf.mixedlm('resp ~ 1', d, groups=d['animal']).fit(reml=False)
    m0 = smf.ols('resp ~ 1', d).fit()
    lr = max(0.0, 2 * (m1.llf - m0.llf))
    p_animal = 0.5 * chi2.sf(lr, 1) if lr > 0 else 1.0
    m2 = smf.mixedlm('resp ~ 1 + threat_no', d, groups=d['animal']).fit(reml=False)
    pm = d.groupby('animal').resp.mean()                     # 동물 평균 (대표값)
    tm = stats.ttest_1samp(pm, 0) if len(pm) >= MIN_ANIMALS else None
    summ = dict(channel=ch, n_trials=len(d), n_mice=d.animal.nunique(),
                intercept=m1.fe_params['Intercept'], intercept_se=m1.bse_fe['Intercept'], intercept_p=m1.pvalues['Intercept'],
                animal_var=float(m1.cov_re.iloc[0, 0]), residual_var=float(m1.scale), animal_LR=lr, animal_p=p_animal,
                habituation_slope=m2.fe_params['threat_no'], habituation_slope_p=m2.pvalues['threat_no'],
                mouse_mean_response=pm.mean(), mouse_mean_sem=pm.sem(),
                mouse_mean_t=tm.statistic if tm is not None else np.nan, mouse_mean_p=tm.pvalue if tm is not None else np.nan)
    blup = pd.DataFrame([dict(animal=an, blup=m1.fe_params['Intercept'] + float(re.iloc[0]))
                         for an, re in m1.random_effects.items()])
    per = d.groupby('animal').resp.agg(['count', 'mean', 'sem']).reset_index().merge(blup, on='animal')
    per.insert(0, 'channel', ch)
    return summ, per


def threat_sensitivity(sessions):
    # 반응 구간 · 달리기 제외 여부를 바꿔 가며 trial 수와 모형 결과를 비교
    global THR_WIN, THR_EXCLUDE_RUN
    keep = (THR_WIN, THR_EXCLUDE_RUN); out = []
    try:
        for win, ex in THR_SENS:
            THR_WIN, THR_EXCLUDE_RUN = win, ex
            d, _, _ = collect_threat_responses(sessions)
            for ch in SHORTS:
                fit = fit_threat_mixed(d, ch)
                if fit is None:                                # trial 이 거의 다 빠진 설정 → 모형 생략, trial 수만 기록
                    out.append(dict(channel=ch, window_s=f'{win[0]:g}–{win[1]:g}', exclude_run=ex, n_trials=len(d),
                                    n_mice=d.animal.nunique() if len(d) else 0, response=np.nan, response_p=np.nan))
                    continue
                sm, pr = fit
                top = pr.sort_values('mean', ascending=False).head(3)
                out.append(dict(channel=ch, window_s=f'{win[0]:g}–{win[1]:g}', exclude_run=ex, n_trials=sm['n_trials'],
                                n_mice=sm['n_mice'], response=sm['intercept'], response_p=sm['intercept_p'],
                                mouse_mean_p=sm['mouse_mean_p'], animal_var=sm['animal_var'],
                                animal_p=sm['animal_p'], habituation_slope=sm['habituation_slope'], habituation_p=sm['habituation_slope_p'],
                                top3_mice=', '.join(f"{a} {m:+.2f} (n={int(n)})" for a, m, n in zip(top.animal, top['mean'], top['count']))))
    finally:
        THR_WIN, THR_EXCLUDE_RUN = keep
    return pd.DataFrame(out)


def plot_threat_mixed(df, traces, gg, summ, per, title, save_path=None, sens=None):
    nr = len(SHORTS)
    fig, ax = plt.subplots(nr, 3, figsize=(13, 3.0 * nr + 0.6), squeeze=False,
                           gridspec_kw=dict(width_ratios=[1.1, 1.4, 1.0], wspace=0.35, hspace=0.55))
    animals = sorted(df.animal.unique())
    for r, ch in enumerate(SHORTS):
        sm = summ[summ.channel == ch].iloc[0]
        pc = per[per.channel == ch].set_index('animal')
        # ① 평균 trace
        a = ax[r, 0]
        M = unit_rows(traces[ch], df.animal.values)         # 'animal': 동물 평균 trace 들 → 평균 ± s.e.m.
        mu = M.mean(0); se = M.std(0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else np.zeros(M.shape[1])
        a.plot(gg, mu, color=COL[ch], lw=1.8); a.fill_between(gg, mu - se, mu + se, color=COL[ch], alpha=.25, lw=0)
        a.axvspan(*THR_WIN, color='#ffe9a8', zorder=0); a.axvspan(*THR_PRE, color='#eeeeee', zorder=0)
        a.axvline(0, color=TB_COL_EVENT, ls='--', lw=TB_EVENT_LW)
        a.set_xlim(*THR_PLOT_WIN); a.set_xlabel('Time from threat onset (s)'); a.set_ylabel(f'[{_chl(ch)}]\n{Y_LABEL}', color=COL[ch])
        a.set_title(f'all threats (n = {_mice(df.animal.nunique())}, {len(df)} trials, {MEAN_DESC.split(" (")[0]})\n'
                    f'yellow = response window, gray = pre', fontsize=8.5)
        # ② 동물별 trial 반응
        a = ax[r, 1]
        for x, an in enumerate(animals):
            v = df.loc[df.animal == an, f'{ch}_resp'].values
            a.scatter(np.full(len(v), x) + np.random.default_rng(x).uniform(-.12, .12, len(v)), v, s=12, color=COL[ch], alpha=.5, lw=0)
            if an in pc.index:
                a.errorbar(x + .25, pc.loc[an, 'mean'], yerr=pc.loc[an, 'sem'], fmt='o', color='k', ms=4, capsize=2, lw=1)
                a.scatter(x + .25, pc.loc[an, 'blup'], marker='D', s=22, color='white', edgecolor='k', zorder=5)
        a.axhline(0, color='#888', ls='--', lw=.8)
        a.axhline(sm.intercept, color=COL[ch], lw=1.2)
        a.set_xticks(range(len(animals))); a.set_xticklabels(animals, rotation=45, fontsize=7.5)
        a.set_ylabel('threat response\n(window − pre)')
        mt = (f'P = {sm.mouse_mean_p:.2g} {stars(sm.mouse_mean_p)}' if np.isfinite(sm.mouse_mean_p)
              else f'n/a (< {MIN_ANIMALS} mice)')
        a.set_title(f"mixed model: response = {sm.intercept:.2f} ± {sm.intercept_se:.2f}, P = {sm.intercept_p:.2g} {stars(sm.intercept_p)}\n"
                    f"mouse means (one-sample t): {sm.mouse_mean_response:.2f}, {mt}\n"
                    f"animal difference: LR = {sm.animal_LR:.2f}, P = {sm.animal_p:.2g} {stars(sm.animal_p)}   (● mean ± s.e.m., ◇ BLUP)",
                    fontsize=8)
        # ③ 습관화 (threat 순번)
        a = ax[r, 2]
        pa = df.groupby(['animal', 'threat_no'])[f'{ch}_resp'].mean()         # 동물 × threat 순번 (세션이 여러 개면 평균)
        for an in animals:
            dd = pa.loc[an]
            a.plot(dd.index, dd.values, color='#cccccc', lw=.7, marker='o', ms=2.5)
        mm = (pa.groupby('threat_no').agg(['mean', 'sem']) if STAT_UNIT == 'animal'      # 동물 평균들의 평균 ± s.e.m.
              else df.groupby('threat_no')[f'{ch}_resp'].agg(['mean', 'sem']))
        a.errorbar(mm.index, mm['mean'], yerr=mm['sem'], color=COL[ch], marker='o', ms=4, capsize=2, lw=1.6)
        a.axhline(0, color='#888', ls='--', lw=.8)
        a.set_xlabel('threat number in session'); a.set_ylabel('threat response')
        a.set_title(f'habituation slope = {sm.habituation_slope:.3f} / threat, P = {sm.habituation_slope_p:.2g} {stars(sm.habituation_slope_p)}',
                    fontsize=8.5)
    fig.suptitle(title, fontsize=10, y=1.06)                  # 패널 제목과 겹치지 않게 위로
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        with pd.ExcelWriter(save_path.replace('.png', '.xlsx')) as w:
            summ.to_excel(w, sheet_name='mixed_model', index=False)
            per.to_excel(w, sheet_name='per_animal', index=False)
            df.to_excel(w, sheet_name='trials', index=False)
            if sens is not None:
                sens.to_excel(w, sheet_name='sensitivity', index=False)
        print(f'  saved: {save_path}')
    return fig


TLB_ROWS = [('dist', 'Distance\nto shelter\n(cm)', TB_COL_DIST),
            ('spd',  'Speed\n(cm/s)',              TB_COL_SPD)]
TLB_H       = 0.25       # 거리 · 속도 행 높이 (채널 행 = 1)
TLB_HSPACE  = 0.15       # 행 사이 기본 간격 (거리 ↔ 속도 간격). 줄이면 더 붙는다
TLB_GAP_BEH = 0.04       # 속도 ↔ 첫 신호 행 사이 추가 간격 (채널 행 = 1)
TLB_GAP_SIG = 0.12       # 신호 ↔ 신호 사이 추가 간격 (x 축 숫자 자리)


# ── 설정 ──────────────────────────────────────────────────────────────────
TLF_MODES    = ('warp', 'real')   # 그릴 버전
TLF_PRE_S    = 2.0                # threat onset 전 (s)
TLF_POST_S   = 4.0                # warp: shelter-in 후 (s)
TLF_WARP_S   = None               # warp: onset ~ 진입 구간의 표시 길이 (s). None = 진입 시간 중앙값
TLF_REAL_END = 12.0               # real: threat onset 후 표시 끝 (s)
TLF_Z_PAD    = 3.0                # z-score 구간 = [onset − 3 s, 진입 + 3 s]
TLF_SUB      = 10                 # bin 하나를 이 개수의 점으로 보간해 평균 (warp 로 늘어난 구간도 빈칸 없게)
TLF_COL_WARP = '#eeeeee'          # warp 구간 배경색
TLF_ENTRY_RUG = True              # real: 첫 행 위쪽에 trial 별 진입 시점 눈금


def tlf_pairs(s_):
    # 같은 trial 의 (threat onset, 진입) 짝. 분류 단계 순서 그대로, 진입 거리 필터 통과한 것만
    on = np.asarray(s_['states']['threat_onset'], float)
    en = np.asarray(s_['states']['threat_entry'], float)
    keep = np.isin(en, np.asarray(s_['states2']['threat_entry'], float))
    return on[keep], en[keep]


def tlf_collect(sessions, mode, L):
    # 반환: bin 중앙 x, {채널/dist/spd: trial × bin}, trial 표
    bw = TL_BIN
    x_end = (L + TLF_POST_S) if mode == 'warp' else TLF_REAL_END
    nb_ = int(round((x_end + TLF_PRE_S) / bw))
    edges = -TLF_PRE_S + bw * np.arange(nb_ + 1)
    cx = (edges[:-1] + edges[1:]) / 2
    xs = -TLF_PRE_S + (np.arange(nb_ * TLF_SUB) + 0.5) * bw / TLF_SUB      # bin 안 촘촘한 점
    out = {k: [] for k in list(SHORTS) + ['dist', 'spd']}
    rows = []
    for s_ in sessions:
        if s_.get('fip_t') is None or any(k not in s_.get('sigs', {}) for k in CHANNELS):
            continue
        t = s_['fip_t']
        sn = s_['animal_id'].split(' / ')[-1]
        for a, e in zip(*tlf_pairs(s_)):
            if mode == 'warp':          # x → 실제 시각
                tr = np.where(xs < 0, a + xs, np.where(xs <= L, a + xs / L * (e - a), e + (xs - L)))
            else:
                tr = a + xs
            zm = (t >= a - TLF_Z_PAD) & (t <= e + TLF_Z_PAD)
            seg = {}
            for k in CHANNELS:
                y = s_['sigs'][k]
                v = np.interp(tr, t, y, left=np.nan, right=np.nan)
                if TL_ZSCORE:
                    v = (v - np.nanmean(y[zm])) / np.nanstd(y[zm])
                seg[CH_SHORT[k]] = v
            seg['dist'] = np.interp(tr, t, s_['beh']['dist_fip'], left=np.nan, right=np.nan)
            seg['spd'] = np.interp(tr, t, s_['beh']['spd_fip'], left=np.nan, right=np.nan)
            if any(np.isnan(seg[ch]).any() for ch in SHORTS) or not zm.any():
                continue                                    # 윈도우가 세션 밖 → 제외
            for k, v in seg.items():
                out[k].append(np.nanmean(v.reshape(nb_, TLF_SUB), 1))
            rows.append(dict(session=sn, animal=s_['animal'], onset_s=round(a, 2), entry_s=round(e, 2),
                             entry_lat_s=round(e - a, 2)))
    ani = [r['animal'] for r in rows]                       # 'animal': 동물마다 trial 평균 (반복 단위 × bin)
    return cx, {k: unit_rows(np.array(v), ani) for k, v in out.items()}, pd.DataFrame(rows)


def plot_threat_timeline_full(sessions, mode, title, save_path=None):
    w = 'bold' if TL_BOLD else 'normal'
    rc = {'font.size': TL_FONT, 'font.weight': w, 'axes.labelweight': w, 'axes.labelsize': TL_FONT + 1,
          'xtick.labelsize': TL_FONT, 'ytick.labelsize': TL_FONT, 'axes.linewidth': 1.3,
          'xtick.major.width': 1.3, 'ytick.major.width': 1.3}
    with plt.rc_context(rc):
        return _plot_tlf(sessions, mode, title, save_path, w)


def _plot_tlf(sessions, mode, title, save_path, w):
    lat_all = [e - a for s_ in sessions if s_.get('states2') is not None for a, e in zip(*tlf_pairs(s_))]
    if len(lat_all) < 2:
        print(f'  도피 trial 이 {len(lat_all)} 개 — 그림 생략'); return None
    L = TLF_WARP_S if TLF_WARP_S else float(np.median(lat_all))
    L = max(TL_BIN, round(L / TL_BIN) * TL_BIN)
    cx1, D1, trial_tbl = tlf_collect(sessions, mode, L)
    if len(trial_tbl) < 2:
        print(f'  유효 trial 이 {len(trial_tbl)} 개 — 그림 생략'); return None
    med_lat = float(trial_tbl['entry_lat_s'].median())
    x_in = L if mode == 'warp' else med_lat                  # Shelter-In 위치 (첫 패널 x)
    st_off, name_off, xl_off, win_off = TL_PANELS[2]
    cx2, D2, _n, _t = tl_collect(sessions, st_off, win_off, TL_BIN)
    x1 = (-TLF_PRE_S, cx1[-1] + TL_BIN / 2)
    tk_pre = np.arange(-TLF_PRE_S, 0 + 1e-9, TL_XTICK)            # warp: 눈금 (onset 전 / 진입 후)
    tk_post = np.arange(0, TLF_POST_S + 1e-9, TL_XTICK)
    panels = [(x1, cx1, D1), (win_off, cx2, D2)]

    rowspec = [('beh',) + tuple(b) for b in TLB_ROWS]
    hr = [TLB_H] * len(TLB_ROWS)
    for i, ch in enumerate(SHORTS):
        rowspec += [('gap',), ('sig', ch)]
        hr += [TLB_GAP_BEH if i == 0 else TLB_GAP_SIG, 1.0]
    nr, hs = len(hr), TLB_HSPACE
    H = 2.5 * sum(hr) + 2.3
    f = lambda inch: inch / H
    top, bot = 1 - f(1.6), f(1.25)
    ax_h = H * (top - bot) / (sum(hr) * (1 + hs * (nr - 1) / nr))
    span = sum(p[0][1] - p[0][0] for p in panels)
    W = TL_ASPECT * ax_h * span / 14.5 + 1.5                 # full timeline (패널 합 14.5 s) 와 같은 초당 폭
    fig, ax = plt.subplots(nr, 2, figsize=(W, H), squeeze=False, sharey='row',
                           gridspec_kw=dict(width_ratios=[p[0][1] - p[0][0] for p in panels],
                                        height_ratios=hr, wspace=0.06, hspace=hs))
    fig.subplots_adjust(left=1.3 / W, right=1 - 0.2 / W, top=top, bottom=bot)
    rows = []
    for j, (xlim, cx, D) in enumerate(panels):
        pname = ('Threat on → Shelter-In' if j == 0 else name_off)
        for r, spec in enumerate(rowspec):
            a = ax[r, j]
            if spec[0] == 'gap':
                a.set_visible(False); continue
            a.set_xlim(xlim)
            if j == 0:
                a.axvline(0, color='k', ls='--', lw=1.1)
                a.axvline(x_in, color='k', ls='--' if mode == 'warp' else ':', lw=1.1)
                if mode == 'warp':
                    a.axvspan(0, L, color=TLF_COL_WARP, lw=0, zorder=0)
                    a.set_xticks(list(tk_pre) + list(L + tk_post))
                else:
                    a.xaxis.set_major_locator(MultipleLocator(2.0))
            else:
                a.axvline(0, color='k', ls='--', lw=1.1)
                a.spines['left'].set_visible(False); a.tick_params(left=False)
            key = spec[1]
            M = D[key]
            if len(M):
                mu, se = _mean_sem(M)
                if spec[0] == 'beh':
                    a.plot(cx, mu, color=spec[3], lw=2.0)
                    a.fill_between(cx, mu - se, mu + se, color=spec[3], alpha=.25, lw=0)
                else:
                    a.errorbar(cx, mu, yerr=se, color=COL[key], lw=1.8, elinewidth=1.3, capsize=0)
                rows += [dict(panel=pname, channel=key, x=round(x, 3), mean=m, sem=s_, **{UNIT_COL: len(M)})
                         for x, m, s_ in zip(cx, mu, se)]
            if spec[0] == 'beh':
                a.yaxis.set_major_locator(plt.MaxNLocator(2))
                a.tick_params(labelbottom=False)
                if j == 0:
                    a.set_ylabel(spec[2], linespacing=1.2, rotation=0, ha='right', va='center', labelpad=10)
                continue
            if j == 0:
                chn = 'Ca²⁺' if key == 'Ca' else key
                a.set_ylabel(f'[{chn}]\n{Y_LABEL}', linespacing=1.5)
            if r == nr - 1:
                if j == 1:
                    a.xaxis.set_major_locator(MultipleLocator(TL_XTICK)); a.set_xlabel(xl_off)
                elif mode == 'warp':
                    a.set_xticklabels([f'{v:g}' for v in tk_pre] + [f'{v:g}' for v in tk_post])
                    xt = a.get_xaxis_transform()
                    a.text(-TLF_PRE_S / 2, -0.17, 'Time from\nThreat onset (s)', transform=xt,
                           ha='center', va='top', fontsize=TL_FONT + 1, weight=w, linespacing=1.2)
                    a.text(L / 2, -0.17, f'warped\nmedian {med_lat:.1f} s\n({trial_tbl.entry_lat_s.min():.1f}–'
                           f'{trial_tbl.entry_lat_s.max():.1f} s)', transform=xt,
                           ha='center', va='top', fontsize=TL_FONT - 4, color='#555555', linespacing=1.2)
                    a.text(L + TLF_POST_S / 2, -0.17, 'Time from\nShelter-In (s)', transform=xt,
                           ha='center', va='top', fontsize=TL_FONT + 1, weight=w, linespacing=1.2)
                else:
                    a.xaxis.set_major_locator(MultipleLocator(2.0)); a.set_xlabel('Time from Threat onset (s)')
            else:
                a.tick_params(labelbottom=False)
    for r, spec in enumerate(rowspec):                         # 행동 행: 0 부터
        if spec[0] == 'beh':
            hi = max(np.nanmax(_mean_sem(D[spec[1]])[0] + np.nan_to_num(_mean_sem(D[spec[1]])[1]))
                     for _x, _c, D in panels if len(D[spec[1]]))
            ax[r, 0].set_ylim(0, hi * 1.08)
    if mode == 'real' and TLF_ENTRY_RUG:                       # trial 별 진입 시점 눈금
        a0 = ax[0, 0]
        for lat in trial_tbl['entry_lat_s']:
            a0.plot([lat, lat], [0.90, 1.0], transform=a0.get_xaxis_transform(), color='#5b8fd6', lw=1.0, clip_on=False)

    inv = fig.transFigure.inverted()
    fx = lambda a, x: inv.transform(a.transData.transform((x, 0)))[0]
    xa, xb, xc = fx(ax[0, 0], 0), fx(ax[0, 0], x_in), fx(ax[0, 1], 0)
    x_end = fx(ax[0, 1], win_off[1])
    for (lab, x0, x1_, y) in (('Shelter', xb, x_end, top + f(0.10)), ('Threat', xa, xc, top + f(0.44))):
        fig.add_artist(Rectangle((x0, y), x1_ - x0, f(0.28), transform=fig.transFigure,
                                 color=TL_BAR_COL[lab], lw=0, zorder=0))
        fig.text((x0 + x1_) / 2, y + f(0.14), lab, ha='center', va='center', fontsize=TL_FONT + 1, weight=w)
    names = ['Threat on', 'Shelter-In' if mode == 'warp' else 'Shelter-In\n(median)', name_off]
    for x, name in zip((xa, xb, xc), names):
        fig.text(x, top + f(0.74), '▼', ha='center', va='bottom', fontsize=TL_FONT - 2)
        fig.text(x, top + f(0.93), name, ha='center', va='bottom', fontsize=TL_FONT + 3, style='italic', weight=w)
    fig.suptitle(title, y=1 - f(0.02), va='top', fontsize=TL_FONT - 1, weight=w)

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        with pd.ExcelWriter(save_path.replace('.png', '.xlsx')) as xw:
            pd.DataFrame(rows).to_excel(xw, sheet_name='bin_mean_sem', index=False)
            trial_tbl.to_excel(xw, sheet_name='trials', index=False)
            pd.DataFrame({'setting': ['mode', 'warp_len_s', 'TLF_PRE_S', 'TLF_POST_S', 'TLF_REAL_END', 'z_window',
                                      'TL_BIN', 'TL_ZSCORE'],
                          'value': [mode, L if mode == 'warp' else '', TLF_PRE_S, TLF_POST_S, TLF_REAL_END,
                                    f'[onset-{TLF_Z_PAD:g}, entry+{TLF_Z_PAD:g}] s', TL_BIN, TL_ZSCORE]}
                         ).to_excel(xw, sheet_name='settings', index=False)
        print(f'  saved: {save_path}')
    print(f'  [{mode}] trial {len(trial_tbl)} 개 ({trial_tbl.animal.nunique()} mice) | 진입까지 중앙값 {med_lat:.2f} s, '
          f'범위 {trial_tbl.entry_lat_s.min():.2f}–{trial_tbl.entry_lat_s.max():.2f} s'
          + (f' | warp 길이 {L:g} s' if mode == 'warp' else ''))
    return fig


# ── 설정 ──────────────────────────────────────────────────────────────────
TLC_MODES   = ('real', 'warp')   # 그릴 버전
TLC_PRE_S   = 2.0                # threat onset 전 (s)
TLC_POST_S  = 2.0                # threat offset 후 (s)
TLC_SUB     = 10                 # bin 하나를 이 개수의 점으로 보간해 평균
TLC_COL_WARP = None              # warp 구간 배경색 (None = 음영 없음, 예: '#eeeeee')
TLC_RUG     = True               # real: 첫 행 위쪽에 trial 별 진입 시점 눈금


def tlc_triples(s_):
    # 같은 trial 의 (threat onset, 진입, threat offset). 분류 단계 순서 그대로, 진입 거리 필터 통과한 것만
    st = s_['states']
    on, en, off = (np.asarray(st[k], float) for k in ('threat_onset', 'threat_entry', 'threat_end'))
    keep = en < off
    return on[keep], en[keep], off[keep]


def tlc_collect(sessions, mode, L, T):
    # L = 표시상 진입 위치, T = 표시상 offset 위치 (onset 기준 s). 반환: bin 중앙 x, {키: trial × bin}, trial 표
    bw = TL_BIN
    nb_ = int(round((T + TLC_POST_S + TLC_PRE_S) / bw))
    edges = -TLC_PRE_S + bw * np.arange(nb_ + 1)
    cx = (edges[:-1] + edges[1:]) / 2
    xs = -TLC_PRE_S + (np.arange(nb_ * TLC_SUB) + 0.5) * bw / TLC_SUB
    out = {k: [] for k in list(SHORTS) + ['dist', 'spd']}
    rows = []
    for s_ in sessions:
        if s_.get('fip_t') is None or any(k not in s_.get('sigs', {}) for k in CHANNELS):
            continue
        t = s_['fip_t']
        sn = s_['animal_id'].split(' / ')[-1]
        for a, e, b in zip(*tlc_triples(s_)):
            if mode == 'warp':      # x → 실제 시각 (onset 전 · offset 후는 실제 시간, 사이 두 구간은 늘이거나 줄임)
                tr = np.select([xs < 0, xs <= L, xs <= T],
                               [a + xs, a + xs / L * (e - a), e + (xs - L) / (T - L) * (b - e)],
                               b + (xs - T))
            else:
                tr = a + xs
            zm = (t >= a - TLC_PRE_S) & (t <= b + TLC_POST_S)       # trial 타임 윈도우
            if not zm.any() or t[0] > a - TLC_PRE_S or t[-1] < b + TLC_POST_S:
                continue                                           # 윈도우가 세션 밖 → 제외
            seg = {}
            for k in CHANNELS:
                y = s_['sigs'][k]
                v = np.interp(tr, t, y, left=np.nan, right=np.nan)
                if TL_ZSCORE:
                    v = (v - np.nanmean(y[zm])) / np.nanstd(y[zm])
                seg[CH_SHORT[k]] = v
            seg['dist'] = np.interp(tr, t, s_['beh']['dist_fip'], left=np.nan, right=np.nan)
            seg['spd'] = np.interp(tr, t, s_['beh']['spd_fip'], left=np.nan, right=np.nan)
            if any(np.isnan(seg[ch]).any() for ch in SHORTS):
                continue
            for k, v in seg.items():
                out[k].append(np.nanmean(v.reshape(nb_, TLC_SUB), 1))
            rows.append(dict(session=sn, animal=s_['animal'], onset_s=round(a, 2), entry_s=round(e, 2),
                             offset_s=round(b, 2), entry_lat_s=round(e - a, 2), threat_dur_s=round(b - a, 2)))
    ani = [r['animal'] for r in rows]                       # 'animal': 동물마다 trial 평균 (반복 단위 × bin)
    return cx, {k: unit_rows(np.array(v), ani) for k, v in out.items()}, pd.DataFrame(rows)


def _ms(M):
    mu = np.nanmean(M, 0)
    return mu, np.nanstd(M, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(M), 0))


def plot_threat_timeline_continuous(sessions, mode, title, save_path=None):
    w = 'bold' if TL_BOLD else 'normal'
    rc = {'font.size': TL_FONT, 'font.weight': w, 'axes.labelweight': w, 'axes.labelsize': TL_FONT + 1,
          'xtick.labelsize': TL_FONT, 'ytick.labelsize': TL_FONT, 'axes.linewidth': 1.3,
          'xtick.major.width': 1.3, 'ytick.major.width': 1.3}
    with plt.rc_context(rc):
        return _plot_tlc(sessions, mode, title, save_path, w)


def _plot_tlc(sessions, mode, title, save_path, w):
    trip = [(a, e, b) for s_ in sessions if s_.get('states2') is not None for a, e, b in zip(*tlc_triples(s_))]
    if len(trip) < 2:
        print(f'  도피 trial 이 {len(trip)} 개 — 그림 생략'); return None
    rb = lambda v: max(TL_BIN, round(v / TL_BIN) * TL_BIN)
    T = rb(float(np.median([b - a for a, e, b in trip])))           # offset 위치 = threat 지속 시간 중앙값
    L = min(rb(float(np.median([e - a for a, e, b in trip]))), T - TL_BIN)
    cx, D, tt = tlc_collect(sessions, mode, L, T)
    if len(tt) < 2:
        print(f'  유효 trial 이 {len(tt)} 개 — 그림 생략'); return None
    med_lat = float(tt['entry_lat_s'].median())
    x_in = L if mode == 'warp' else med_lat
    xlim = (-TLC_PRE_S, T + TLC_POST_S)

    rowspec = [('beh',) + tuple(b) for b in TLB_ROWS]
    hr = [TLB_H] * len(TLB_ROWS)
    for i, ch in enumerate(SHORTS):
        rowspec += [('gap',), ('sig', ch)]
        hr += [TLB_GAP_BEH if i == 0 else TLB_GAP_SIG, 1.0]
    nr, hs = len(hr), TLB_HSPACE
    H = 2.5 * sum(hr) + 2.3
    f = lambda inch: inch / H
    top, bot = 1 - f(1.6), f(1.25)
    ax_h = H * (top - bot) / (sum(hr) * (1 + hs * (nr - 1) / nr))
    W = TL_ASPECT * ax_h * (xlim[1] - xlim[0]) / 14.5 + 1.5           # full timeline 과 같은 초당 폭
    fig, ax = plt.subplots(nr, 1, figsize=(W, H), squeeze=False, sharex=True,
                           gridspec_kw=dict(height_ratios=hr, hspace=hs))
    fig.subplots_adjust(left=1.3 / W, right=1 - 0.2 / W, top=top, bottom=bot)
    if mode == 'warp':
        ticks = [-2, -1, 0, L, T, T + 1, T + 2]
        labels = ['-2', '-1', '0', '', '0', '1', '2']
    else:
        ticks = list(np.arange(-TLC_PRE_S, T + TLC_POST_S + 1e-9, 2.0))
        labels = [f'{v:g}' for v in ticks]
    rows = []
    for r, spec in enumerate(rowspec):
        a = ax[r, 0]
        if spec[0] == 'gap':
            a.set_visible(False); continue
        a.set_xlim(xlim)
        a.axvline(0, color='k', ls='--', lw=1.1)
        a.axvline(T, color='k', ls='--', lw=1.1)
        a.axvline(x_in, color='k', ls='--' if mode == 'warp' else ':', lw=1.1)
        if mode == 'warp' and TLC_COL_WARP:
            a.axvspan(0, T, color=TLC_COL_WARP, lw=0, zorder=0)
        key = spec[1]
        M = D[key]
        if len(M):
            mu, se = _ms(M)
            if spec[0] == 'beh':
                a.plot(cx, mu, color=spec[3], lw=2.0)
                a.fill_between(cx, mu - se, mu + se, color=spec[3], alpha=.25, lw=0)
            else:
                a.errorbar(cx, mu, yerr=se, color=COL[key], lw=1.8, elinewidth=1.3, capsize=0)
            rows += [dict(channel=key, x=round(x, 3), mean=m, sem=s_, **{UNIT_COL: len(M)})
                     for x, m, s_ in zip(cx, mu, se)]
        if spec[0] == 'beh':
            a.yaxis.set_major_locator(plt.MaxNLocator(2))
            a.set_ylim(0, np.nanmax(_ms(M)[0] + np.nan_to_num(_ms(M)[1])) * 1.08)
            a.set_ylabel(spec[2], linespacing=1.2, rotation=0, ha='right', va='center', labelpad=10)
        else:
            chn = 'Ca²⁺' if key == 'Ca' else key
            a.set_ylabel(f'[{chn}]\n{Y_LABEL}', linespacing=1.5)
        a.set_xticks(ticks)
        if r == nr - 1:
            a.set_xticklabels(labels)
            xt = a.get_xaxis_transform()
            if mode == 'warp':
                a.text(-TLC_PRE_S / 2, -0.17, 'Time from\nThreat onset (s)', transform=xt,
                       ha='center', va='top', fontsize=TL_FONT + 1, weight=w, linespacing=1.2)
                a.text(L / 2, -0.17, f'warped\nmedian {med_lat:.1f} s', transform=xt,
                       ha='center', va='top', fontsize=TL_FONT - 4, color='#555555', linespacing=1.2)
                a.text((L + T) / 2, -0.17, f'warped\nmedian {float((tt.threat_dur_s - tt.entry_lat_s).median()):.1f} s',
                       transform=xt, ha='center', va='top', fontsize=TL_FONT - 4, color='#555555', linespacing=1.2)
                a.text(T + TLC_POST_S / 2, -0.17, 'Time from\nThreat offset (s)', transform=xt,
                       ha='center', va='top', fontsize=TL_FONT + 1, weight=w, linespacing=1.2)
            else:
                a.set_xlabel('Time from Threat onset (s)')
        else:
            a.tick_params(labelbottom=False)
    if mode == 'real' and TLC_RUG:                     # trial 별 진입 시점 눈금
        a0 = ax[0, 0]
        for lat in tt['entry_lat_s']:
            a0.plot([lat, lat], [0.90, 1.0], transform=a0.get_xaxis_transform(), color='#5b8fd6', lw=1.0, clip_on=False)

    inv = fig.transFigure.inverted()
    fx = lambda x: inv.transform(ax[0, 0].transData.transform((x, 0)))[0]
    xa, xb, xc, x_end = fx(0), fx(x_in), fx(T), fx(xlim[1])
    for (lab, x0, x1_, y) in (('Shelter', xb, x_end, top + f(0.10)), ('Threat', xa, xc, top + f(0.44))):
        fig.add_artist(Rectangle((x0, y), x1_ - x0, f(0.28), transform=fig.transFigure,
                                 color=TL_BAR_COL[lab], lw=0, zorder=0))
        fig.text((x0 + x1_) / 2, y + f(0.14), lab, ha='center', va='center', fontsize=TL_FONT + 1, weight=w)
    names = ['Threat on', 'Shelter-In' if mode == 'warp' else 'Shelter-In\n(median)', 'Threat off']
    for x, name in zip((xa, xb, xc), names):
        fig.text(x, top + f(0.74), '▼', ha='center', va='bottom', fontsize=TL_FONT - 2)
        fig.text(x, top + f(0.93), name, ha='center', va='bottom', fontsize=TL_FONT + 3, style='italic', weight=w)
    fig.suptitle(title, y=1 - f(0.02), va='top', fontsize=TL_FONT - 1, weight=w)

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        fig.savefig(save_path.replace('.png', '.svg'), bbox_inches='tight')
        save_pdf(fig, save_path)
        with pd.ExcelWriter(save_path.replace('.png', '.xlsx')) as xw:
            pd.DataFrame(rows).to_excel(xw, sheet_name='bin_mean_sem', index=False)
            tt.to_excel(xw, sheet_name='trials', index=False)
            pd.DataFrame({'setting': ['mode', 'entry_x_s', 'offset_x_s', 'TLC_PRE_S', 'TLC_POST_S', 'z_window',
                                      'TL_BIN', 'TL_ZSCORE'],
                          'value': [mode, L if mode == 'warp' else 'real', T, TLC_PRE_S, TLC_POST_S,
                                    f'trial window [onset-{TLC_PRE_S:g}, offset+{TLC_POST_S:g}] s', TL_BIN, TL_ZSCORE]}
                         ).to_excel(xw, sheet_name='settings', index=False)
        print(f'  saved: {save_path}')
    print(f'  [{mode}] trial {len(tt)} 개 ({tt.animal.nunique()} mice) | 진입까지 중앙값 {med_lat:.2f} s '
          f'(범위 {tt.entry_lat_s.min():.2f}–{tt.entry_lat_s.max():.2f}) | threat 지속 중앙값 {tt.threat_dur_s.median():.2f} s')
    return fig


# ── 그림 실행 (prepare 다음에 부른다) ──────────────────────────────────────
def fig_stats():
    """state × 채널 통계 그림: 평균 trace · bin 평균 + RM ANOVA / 사후검정 · 두 채널 Δ 비교. 값은 xlsx 로도 저장."""
    for key, res in RESULTS.items():
        use_ctx(res['ctx'])
        set_norm(res['norm'])                                  # 이 결과의 정규화 (Y_LABEL · NORM_TAG · NORM_DESC)
        gdir = os.path.join(OUT_DIR, res['cohort']) if OUT_DIR else None
        if gdir:
            os.makedirs(gdir, exist_ok=True)
        for mark in MARK_MODES:
            path = os.path.join(gdir, f"FIP_stats_{NORM_TAG}_{res['ver']}_bin{res['bw']:g}s_{mark}.png") if gdir else None
            fig = plot_figure(res, f"[{res['cohort']} / {res['ver']}]  bin = {res['bw']:g} s  |  {LABEL[mark]}  —  one-way RM ANOVA (GG), "
                                   f"{SUBJ_DESC}  |  norm = {NORM_DESC}", mark, path)
            if mark == SHOW_MARK:
                _show()
            else:
                plt.close(fig)
    set_norm(NORMALIZES[0])
    if OUT_DIR:
        _sh = lambda s: re.sub(r'[\[\]:*?/\\]', '_', s)[:31]   # 엑셀 시트 이름 규칙
        for key, res in RESULTS.items():
            use_ctx(res['ctx'])
            set_norm(res['norm'])
            xl = os.path.join(OUT_DIR, res['cohort'], f"FIP_stats_{NORM_TAG}_{res['ver']}_bin{res['bw']:g}s.xlsx")
            with pd.ExcelWriter(xl) as w:
                if DUAL:
                    res['IUT'].to_excel(w, sheet_name=_sh(f'0_{G}_vs_{R}_IUT'), index=False)
                res['oneway'].to_excel(w, sheet_name='1_oneway_RM_ANOVA_GG', index=False)
                res['posthoc'].to_excel(w, sheet_name='2_posthoc_bonferroni', index=False)
                if DUAL:
                    res['twoway'].to_excel(w, sheet_name='3_channel_x_time_RM', index=False)
                    res['perbin'].to_excel(w, sheet_name=_sh(f'4_{G}_vs_{R}_per_bin'), index=False)
                session_table[session_table.session.isin(res['sessions'])].to_excel(w, sheet_name='5_sessions', index=False)
                trial_counts[trial_counts.session.isin(res['sessions'])].to_excel(w, sheet_name='6_trial_counts', index=False)
                bt = res['bins_trial']                         # 동물별 세션 · state 별 trial 수 (이 결과에 쓴 trial)
                at = (bt.drop_duplicates(['state', 'trial']).groupby(['animal', 'state']).size().unstack(fill_value=0)
                        .reindex(columns=[st for st in STATES if st in set(bt.state)]))
                at.insert(0, 'sessions', bt.groupby('animal').session.agg(lambda x: ', '.join(sorted(set(x)))))
                at.reset_index().to_excel(w, sheet_name='7_animals_trials', index=False)
                if STAT_UNIT == 'animal':                      # 통계에 쓴 값 = 동물 대표값, 참고로 trial 값도
                    res['bins'].to_excel(w, sheet_name='bin_values_per_mouse', index=False)
                    res['delta'].to_excel(w, sheet_name='delta_pre_post_per_mouse', index=False)
                    bt.to_excel(w, sheet_name='bin_values_trials', index=False)
                    res['delta_trial'].to_excel(w, sheet_name='delta_pre_post_trials', index=False)
                else:
                    res['bins'].to_excel(w, sheet_name='bin_values', index=False)
                    res['delta'].to_excel(w, sheet_name='delta_pre_post_values', index=False)
            print(f'saved: {xl}')
        set_norm(NORMALIZES[0])
    set_norm(NORMALIZES[0])


def fig_threat_timeline():
    """threat onset → shelter-in → threat offset 세 구간의 평균 신호."""
    for coh, ver, sess_v, gdir in extra_groups():
        tag = 'trialz' if TL_ZSCORE else SESSION_SIG_TAG
        path = os.path.join(gdir, f'FIP_threat_timeline_{ver}_{tag}.png') if gdir else None
        norm = (('trial z-score (same window as stats)' if TL_Z_WIN == 'stats' else 'trial z-score (panel window)')
                if TL_ZSCORE else SESSION_SIG_DESC)
        fig = plot_threat_timeline(sess_v, f'[{coh} / {ver}]  {TL_BIN:g} s bins, {MEAN_DESC}  |  {norm}', path)
        _show()


def fig_threat_timeline_behavior():
    """fig_threat_timeline 에 거리 · 속도를 더한 그림."""
    for coh, ver, sess_v, gdir in extra_groups():
        tag = 'trialz' if TL_ZSCORE else SESSION_SIG_TAG
        path = os.path.join(gdir, f'FIP_threat_timeline_beh_{ver}_{tag}.png') if gdir else None
        norm = (('trial z-score (same window as stats)' if TL_Z_WIN == 'stats' else 'trial z-score (panel window)')
                if TL_ZSCORE else SESSION_SIG_DESC)
        fig = plot_threat_timeline(sess_v, f'[{coh} / {ver}]  {TL_BIN:g} s bins, {MEAN_DESC}  |  {norm}',
                                   path, with_beh=True)
        _show()


def fig_trace_behavior():
    """state 마다 거리 · 속도 · 채널별 평균 trace."""
    for key, res, sess_v, gdir in extra_results():
        if res['bw'] != BIN_WIDTHS[0]:
            continue                                               # trace 는 bin 길이와 무관 → 버전마다 한 번
        path = os.path.join(gdir, f"FIP_trace_behavior_{NORM_TAG}_{res['ver']}.png") if gdir else None
        fig = plot_trace_behavior(res, sess_v, f"[{res['cohort']} / {res['ver']}]  distance · speed · {' / '.join(SHORTS)} trace  "
                                               f"({MEAN_DESC})  |  norm = {NORM_DESC}", path)
        _show()


def fig_trace_behavior_stats():
    """fig_trace_behavior 아래에 bin 통계 행을 더한 그림."""
    for key, res, sess_v, gdir in extra_results():
        path = os.path.join(gdir, f'FIP_trace_behavior_stats_{key}_{TBS_MARK}.png') if gdir else None
        fig = plot_trace_behavior_stats(
            res, sess_v, f"[{res['cohort']} / {res['ver']}]  bin = {res['bw']:g} s  |  {LABEL[TBS_MARK]}  —  one-way RM ANOVA (GG), "
                         f"{SUBJ_DESC}  |  norm = {NORM_DESC}", TBS_MARK, path)
        if res['bw'] == BIN_WIDTHS[0]:
            _show()
        else:
            plt.close(fig)


def fig_trace_behavior_stats_main():
    """fig_trace_behavior_stats 를 TBS_SUB_STATES 만."""
    for key, res, sess_v, gdir in extra_results():
        if not any(len(res['traces'][s][SHORTS[0]]) for s in TBS_SUB_STATES):
            print(f"[{res['cohort']} / {key}] TBS_SUB_STATES 중 trial 이 있는 state 가 없음 — 생략"); continue
        path = os.path.join(gdir, f'FIP_trace_behavior_stats_sub_{key}_{TBS_MARK}.png') if gdir else None
        fig = plot_trace_behavior_stats(
            res, sess_v, f"[{res['cohort']} / {res['ver']}]  bin = {res['bw']:g} s  |  {LABEL[TBS_MARK]}  |  {SUBJ_DESC}  |  norm = {NORM_DESC}",
            TBS_MARK, path, states=TBS_SUB_STATES)
        if res['bw'] == BIN_WIDTHS[0]:
            _show()
        else:
            plt.close(fig)


def fig_escape_align():
    """도피 trial 을 threat onset · 달리기 시작 · shelter 진입 세 시점에 맞춰 비교."""
    ESC_TRIALS.clear()
    for coh, ver, sess_v, gdir in extra_groups():
        trials = collect_escape_trials(sess_v)
        ESC_TRIALS[(coh, ver)] = trials
        if len(trials) < 3:
            print(f'[{coh} / {ver}] 도피 trial 이 {len(trials)} 개 — 그림 생략'); continue
        rl = np.array([tr['run_lat'] for tr in trials]); el = np.array([tr['lat'] for tr in trials])
        print(f"[{coh} / {ver}] 도피 trial {len(trials)} 개 ({len({tr['animal'] for tr in trials})} mice) | "
              f"threat onset → 달리기 시작 중앙값 {np.median(rl):.2f} s, → 진입 {np.median(el):.2f} s")
        path = os.path.join(gdir, f'FIP_escape_align_{ver}.png') if gdir else None
        norm = 'trial z ([onset−3, entry+3] s)' if TRIAL_ZSCORE else SESSION_SIG_DESC
        fig, pk = plot_escape_align(trials, f'[{coh} / {ver}]  same escape trials aligned to three events, {MEAN_DESC}  |  '
                                            f'run onset = speed ≥ {ESC_RUN_THR:g} cm/s for ≥ {ESC_RUN_MIN_S:g} s  |  norm = {norm}', path)
        display(pk)
        _show()


def fig_escape_fast_slow():
    """빠른 도피 vs 느린 도피 (진입까지 걸린 시간으로 나눔)."""
    ESC_TRIALS.clear()
    for coh, ver, sess_v, gdir in extra_groups():
        ESC_TRIALS[(coh, ver)] = collect_escape_trials(sess_v)
    for (coh, ver), trials in ESC_TRIALS.items():
        use_ctx(GROUP_CTX[coh])                                    # 그 코호트의 채널 (SHORTS, COL ...)
        if len(trials) < 4:
            print(f'[{coh} / {ver}] 도피 trial 이 {len(trials)} 개 — 그림 생략'); continue
        gdir = _gdir(coh)
        path = os.path.join(gdir, f'FIP_escape_fast_slow_{ver}.png') if gdir else None
        norm = 'trial z ([onset−3, entry+3] s)' if TRIAL_ZSCORE else SESSION_SIG_DESC
        test = ('paired t of mouse means (mice with both groups)' if STAT_UNIT == 'animal' else 'Welch t, subject = trial')
        fig, tb = plot_escape_fast_slow(trials, f'[{coh} / {ver}]  fast vs slow escape (split by threat onset → shelter entry latency), '
                                                f'{MEAN_DESC}  |  {test}  |  norm = {norm}', path)
        display(tb.round(4))
        _show()


def fig_threat_response():
    """모든 threat 의 onset 직후 반응 + 동물을 랜덤 효과로 둔 혼합효과 모형."""
    for coh, ver, sess_v, gdir in extra_groups():
        df_thr, tr_thr, gg_thr = collect_threat_responses(sess_v)
        if len(df_thr) < 5 or df_thr.animal.nunique() < 2:
            print(f'[{coh} / {ver}] threat trial 부족 ({len(df_thr)}) 또는 동물 1 마리 — 생략'); continue
        print(f"[{coh} / {ver}] threat {len(df_thr)} 개 사용 ({df_thr.animal.nunique()} mice) | 상태별: "
              + ', '.join(f'{k} {v}' for k, v in df_thr.status.value_counts().items())
              + (' | 반응 구간 안 달리기 시작 trial 제외' if THR_EXCLUDE_RUN else ''))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                          # 모형 수렴 경고 (경계 추정 등) 숨김
            out = [fit_threat_mixed(df_thr, ch) for ch in SHORTS]
            if any(o is None for o in out):
                print(f'[{coh} / {ver}] 모형에 쓸 trial 이 부족 — 생략'); continue
            sens = threat_sensitivity(sess_v)
        summ = pd.DataFrame([o[0] for o in out]); per = pd.concat([o[1] for o in out], ignore_index=True)
        display(summ.round(4)); display(per.round(3))
        print('── 민감도: 반응 구간 · 달리기 제외 여부 ──'); display(sens.round(3))
        path = os.path.join(gdir, f'FIP_threat_response_mixed_{ver}.png') if gdir else None
        norm = 'trial z (threat onset window)' if TRIAL_ZSCORE else SESSION_SIG_DESC
        fig = plot_threat_mixed(df_thr, tr_thr, gg_thr, summ, per,
                                f'[{coh} / {ver}]  threat onset response, all threats  |  window {THR_WIN[0]:g}–{THR_WIN[1]:g} s vs pre '
                                f'{THR_PRE[0]:g}–{THR_PRE[1]:g} s  |  linear mixed model (random intercept: mouse)  |  norm = {norm}', path, sens)
        _show()


def fig_threat_timeline_full():
    """onset → 진입 구간을 생략하지 않은 timeline (실제 시간 / 길이를 맞춘 시간)."""
    for coh, ver, sess_v, gdir in extra_groups():
        tag = 'trialz' if TL_ZSCORE else SESSION_SIG_TAG
        norm = f'trial z ([onset−{TLF_Z_PAD:g}, entry+{TLF_Z_PAD:g}] s)' if TL_ZSCORE else SESSION_SIG_DESC
        for mode in TLF_MODES:
            path = os.path.join(gdir, f'FIP_threat_timeline_full_{mode}_{ver}_{tag}.png') if gdir else None
            desc = 'onset→entry time-warped to median' if mode == 'warp' else 'real time from threat onset'
            fig = plot_threat_timeline_full(sess_v, mode, f'[{coh} / {ver}]  {TL_BIN:g} s bins, {MEAN_DESC}  |  '
                                                          f'{desc}  |  {norm}', path)
            if fig is not None:
                _show()


def fig_threat_timeline_continuous():
    """onset → 진입 → offset 을 모두 이어 그린 timeline."""
    for coh, ver, sess_v, gdir in extra_groups():
        tag = 'trialz' if TL_ZSCORE else SESSION_SIG_TAG
        norm = (f'trial-window z ([onset−{TLC_PRE_S:g}, offset+{TLC_POST_S:g}] s)' if TL_ZSCORE else SESSION_SIG_DESC)
        for mode in TLC_MODES:
            path = os.path.join(gdir, f'FIP_threat_timeline_continuous_{mode}_{ver}_{tag}.png') if gdir else None
            desc = 'real time from threat onset' if mode == 'real' else 'onset→entry→offset time-warped to medians'
            fig = plot_threat_timeline_continuous(sess_v, mode, f'[{coh} / {ver}]  {TL_BIN:g} s bins, {MEAN_DESC}  |  '
                                                                f'{desc}  |  {norm}', path)
            if fig is not None:
                _show()


_derive()
