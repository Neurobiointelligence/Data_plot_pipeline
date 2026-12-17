"""그림 이름 → 그리는 함수. 노트북은 nbi_plots.plot('그림 이름', sessions) 만 부르면 된다."""
import contextlib
import inspect
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pipeline_utils as U

from . import draw, extra_figures, frame_figures, group_figures, miniscope_figures, session_figures, sessions, settings, space_figures
from .sessions import NO_FIP, set_entry

MODULES = [settings, sessions, draw, session_figures, space_figures, extra_figures, frame_figures, group_figures, miniscope_figures]
REGISTRY = {}
KINDS = {'session': '세션 하나', 'group': '여러 마리', 'miniscope': 'Miniscope'}


def figure(name, title, kind='session', modes=False, entry=False, fip=False, events=False):
    """그림 등록. modes = dF/F · z-score 따로, entry = general / genuine 에 따라 달라짐,
    fip = FIP 신호가 있어야 함, events = 위치 없이 이벤트만 있는 세션 (전처리 4c) 에서도 그릴 수 있음."""
    def deco(f):
        REGISTRY[name] = dict(name=name, title=title, kind=kind, modes=modes, entry=entry, fip=fip,
                              events=events, func=f)
        return f
    return deco


def set_options(**kw):
    """설정을 바꾼다. 같은 이름을 쓰는 모든 모듈에 적용된다. 예: set_options(ENTRY_TYPE='genuine', ZOOM_POST_S=20)"""
    unknown = [k for k in kw if k.startswith('_') or not k.isupper() or not any(hasattr(m, k) for m in MODULES)]
    if unknown:
        raise KeyError(f'없는 설정: {unknown}. options() 로 이름을 확인하세요')
    if kw.get('ENTRY_TYPE', 'general') not in ('general', 'genuine'):
        raise ValueError("ENTRY_TYPE 은 'general' 또는 'genuine'")
    for m in MODULES:
        for k, v in kw.items():
            if hasattr(m, k):
                setattr(m, k, v)
    if 'THREAT_ENTRY_MAX_LAT' in kw:
        lat = kw['THREAT_ENTRY_MAX_LAT']
        settings.STATE_TITLE['threat_entry'] = 'Threat entry' + (f' (≤{lat:g} s)' if lat else '')
    group_figures._derive()


def options(contains=''):
    """설정 이름과 지금 값."""
    rows = {}
    for m in MODULES:
        for k, v in vars(m).items():
            if k.isupper() and not k.startswith('_') and contains.upper() in k and k not in rows and k not in ('MODULES', 'REGISTRY', 'KINDS', 'RC'):
                rows[k] = dict(설정=k, 값=repr(v)[:90], 모듈=m.__name__.split('.')[-1])
    return pd.DataFrame(rows.values())


def list_plots(kind=None):
    """그릴 수 있는 그림 목록."""
    return pd.DataFrame([dict(이름=r['name'], 그림=r['title'], 대상=KINDS[r['kind']], FIP='필요' if r['fip'] else '없어도 됨' if r['kind'] == 'session' else '',
                              단위='dF/F · z' if r['modes'] else '', entry='general / genuine' if r['entry'] else '')
                         for r in REGISTRY.values() if kind in (None, r['kind'])])


def new_run_dir(root):
    """root 안에 run_<날짜>_<시각> 폴더 이름 (그룹 그림 저장용, 덮어쓰기 방지)."""
    return os.path.join(root, datetime.now().strftime('run_%Y-%m-%d_%H-%M-%S'))


def _as_list(x):
    return [x] if isinstance(x, (str, dict)) else list(x)


def plot(names, data, entry=None, mode=None, out_dir=None, save=True, **kw):
    """그림을 그리고 저장한다.

    names   : 그림 이름 하나 또는 목록 (list_plots() 참고)
    data    : load_sessions() 또는 (miniscope 그림) load_miniscope() 의 결과
    entry   : 'general' | 'genuine' | None (settings 의 ENTRY_TYPE)
    mode    : 'dff' | 'zscore' | None (FIG_SIGNAL_MODES 모두)
    out_dir : 그룹 그림을 저장할 폴더 (None = 저장 안 함). 세션 그림은 항상 <세션 폴더>/Analysis/plots
    save    : False → 화면에만 (세션 그림)
    kw      : 그림 함수에 그대로 전달
    """
    if mode not in (None, 'dff', 'zscore'):
        raise ValueError("mode 는 'dff' 또는 'zscore'")
    data = _as_list(data)
    names = _as_list(names)
    bad = [n for n in names if n not in REGISTRY]
    if bad:
        raise KeyError(f'없는 그림: {bad}. list_plots() 로 이름을 확인하세요')
    if not data:
        print('세션이 없습니다')
        return
    group_key = None
    for name in names:
        r = REGISTRY[name]
        mini = r['kind'] == 'miniscope'
        if mini != ('z' in data[0] and 'A' in data[0]):
            raise TypeError(f"{name}: {'load_miniscope' if mini else 'load_sessions'}() 로 읽은 세션이 필요합니다")
        print(f"── {name} — {r['title']}")
        with plt.rc_context({**draw.RC, **(draw.RC_GROUP if r['kind'] == 'group' else {})}):
            if mini:
                for S in data:
                    r['func'](S, **kw)
            elif r['kind'] == 'group':
                key = (entry or settings.ENTRY_TYPE, out_dir)
                if group_key != key:
                    group_figures.prepare(data, out_dir, entry)
                    group_key = key
                r['func'](**kw)
            else:
                for base in data:
                    _plot_session(r, set_entry(base, entry), mode, save, kw)


def _plot_session(r, sess, mode, save, kw):
    sid = sess['session_id']
    if r['fip'] and sess['cohort'] == NO_FIP:
        print(f'  [{sid}] FIP 없음 — 건너뜀')
        return
    if sess.get('events_only') and not r['events']:
        print(f'  [{sid}] 위치 (DLC) 가 없는 세션 — 이 그림은 건너뜀')
        return
    modes = (settings.FIG_SIGNAL_MODES if mode is None else (mode,)) if r['modes'] else (None,)
    if sess['cohort'] == NO_FIP:
        modes = modes[:1]
    done = set()          # 이름이 * 로 끝나는 그림 (거리 · 속도) 은 신호 단위와 무관 → 한 번만
    for m in modes:
        for tag, fig in r['func'](sess, m, **kw) if r['modes'] else r['func'](sess, **kw):
            if fig is None:
                continue
            m_tag = settings_tag(m)
            if tag.endswith('*'):
                tag, m_tag = tag[:-1], ''
                if tag in done:
                    plt.close(fig)
                    continue
                done.add(tag)
            name = '_'.join(x for x in (sid, tag, m_tag, sess['entry'] if r['entry'] else '') if x)
            if save:
                p = os.path.join(U.out_dir_of(sess['path'], os.path.join('Analysis', settings.PLOT_SUBDIR)), name + '.png')
                draw._save_fig(fig, p)
                print(f'  saved: {p}')
            plt.show() if settings.SHOW_FIGS else plt.close(fig)


def settings_tag(mode):
    return draw.SIG_TAG[mode] if mode else ''


def _no_stim(sess):
    print(f"  [{sess['session_id']}] threat / opto 없음 — 건너뜀")


# ── 세션 그림 ────────────────────────────────────────────────────────────
F = session_figures


@figure('states_qc', 'state 분류 확인: 거리 · 이벤트 종류 · 신호를 세션 시간축에', modes=True, entry=True)
def states_qc(sess, mode, t_range_min=None):
    yield 'states_qc', F.plot_states_qc(sess, mode, t_range_min=t_range_min)


@figure('session_overview', '세션 전체의 신호 · shelter 거리 · 속도', modes=True, entry=True)
def session_overview(sess, mode):
    yield 'session_overview', F.plot_overview(sess, mode)


@figure('state_stack', 'state 별 히트맵 + 평균 (거리 · 속도 · 신호)', modes=True, entry=True)
def state_stack(sess, mode, states=None, rows=None):
    yield 'state_stack', F.plot_state_stack(sess, mode, row_keys=rows, states=states)
    if rows is None and settings.STACK_SAVE_ROWS:
        for k in list(F.STACK_BEH_ROWS) + list(sess['channels']):
            fig = F.plot_state_stack(sess, mode, row_keys=(k,), states=states, verbose=False)
            yield f"state_stack_{F.STACK_BEH_ROWS[k]}*" if k in F.STACK_BEH_ROWS else f"state_stack_{sess['channels'][k]['short']}", fig


@figure('threat_zoom', 'threat (없으면 opto) 하나마다 앞 5 s · 뒤 15 s 확대', modes=True, entry=True)
def threat_zoom(sess, mode):
    se = draw.stim_events(sess)
    if se is None:
        return _no_stim(sess)
    c = np.sort(se[0])[:F.ZOOM_N]
    for i, t in enumerate(c):
        yield f'threat_zoom{i + 1:02d}', F.plot_zoom(sess, mode, i, len(c), t, se[2])


@figure('threat_zoom_stack', 'threat 확대 그림을 한 장에 (자극 기준 · 세션 시각)', modes=True, entry=True)
def threat_zoom_stack(sess, mode):
    se = draw.stim_events(sess)
    if se is None:
        return _no_stim(sess)
    t = sess['fip_t']
    c = [x for x in np.sort(se[0])[:F.ZS_N] if np.any((t >= x - F.ZS_PRE_S) & (t <= x + F.ZS_POST_S))]
    for x_mode in ('rel', 'abs') if c else ():
        yield f'threat_zoom_stack_{x_mode}', F.plot_zoom_stack(sess, mode, c, se[2].lower(), x_mode)


@figure('threat_heatmap', 'threat onset 정렬: 거리 평균 · 신호 히트맵 · 신호 평균', modes=True, fip=True)
def threat_heatmap(sess, mode):
    se = draw.stim_events(sess)
    if se is None:
        return _no_stim(sess)
    yield f'{se[2].lower()}_heatmap', F.plot_aligned_stack(
        sess, se[0], f'{se[2]} onset', mode, ev_color=se[3], heat_ratio=1.8, col_width=3.0, row_unit=0.65, scale=1.5625, row_gap=0.18,
        pad_top=0.45, threat_win=F.AH_THREAT_WIN if se[2] == 'Threat' else None, threat_alpha=0.15, mean_lw=1.0)


def _aligned_sets(sess, mode, sets):
    """(이름, 파일 이름, 이벤트) 묶음마다 히트맵. 전체를 뺀 묶음끼리는 색 범위를 채널마다 같게."""
    vlim = {}
    for k in sess['channels']:
        v = []
        for _, tag, ev in sets[1:]:
            if len(ev):
                mat, _ = draw.event_aligned(draw.sig_of(sess, k, mode), sess['fip_t'], ev, F.AH_ENTRY_PRE_S, F.AH_ENTRY_POST_S,
                                            sess['fps_fip'], zscore=(mode == 'zscore'))
                if np.isfinite(mat).any():
                    v.append(float(np.nanpercentile(np.abs(mat), 98)))
        if v:
            vlim[k] = max(v)
    for i, (lab, tag, ev) in enumerate(sets):
        yield tag, F.plot_aligned_stack(sess, ev, lab, mode, ev_color=settings.SHELTER_C, pre_s=F.AH_ENTRY_PRE_S, post_s=F.AH_ENTRY_POST_S,
                                        heat_ratio=4.5, vlim=vlim if i else None)


@figure('entry_heatmap', 'shelter entry 정렬 히트맵 (전체 · threat · spontaneous)', modes=True, entry=True, fip=True)
def entry_heatmap(sess, mode):
    yield from _aligned_sets(sess, mode, [(lab, f'heatmap_{tag}', draw.entry_times(sess, kind)) for kind, lab, tag in draw.ENTRY_SETS])


@figure('exit_heatmap', 'shelter exit 정렬 히트맵 (전체 · threat · spontaneous)', modes=True, entry=True, fip=True)
def exit_heatmap(sess, mode):
    s = sess['states2']
    th, sp = np.asarray(s['threat_exit'], float), np.asarray(s['spont_exit_all'], float)
    yield from _aligned_sets(sess, mode, [('Shelter exit', 'heatmap_exit', np.unique(np.r_[sp, th])), ('Threat exit', 'heatmap_exit_threat', th),
                                          ('Spontaneous exit', 'heatmap_exit_spont', sp)])


@figure('threat_on_off_mean', 'threat onset · offset 전후 (−1 ~ 3 s) 평균', modes=True, fip=True)
def threat_on_off_mean(sess, mode, **kw):
    se = draw.stim_events(sess)
    if se is None:
        return _no_stim(sess)
    on, off, name, c = se
    yield f'{name.lower()}_on_off_mean', F.plot_mean_zoom(
        sess, on, f'{name} onset', mode, ev_color=c, off_events=np.where(off > on, off, np.nan), off_label=f'{name} offset',
        threat_win=F.AH_THREAT_WIN if name == 'Threat' else None, **kw)


@figure('threat_to_shelter', 'threat onset → shelter-in → threat offset 을 이어 붙인 평균', modes=True, entry=True, fip=True)
def threat_to_shelter(sess, mode):
    if mode not in F.EXF2F_MODES:
        return
    tr = F.exf2f_trials(sess)
    if not len(tr):
        return print(f"  [{sess['session_id']}] threat 중 shelter-in trial 없음 — 건너뜀")
    yield 'threat_to_shelter', F.plot_exf2f(sess, tr, mode)


@figure('entry_grid', 'entry 하나하나의 신호 · 거리를 격자로 (번호 표시)', modes=True, entry=True)
def entry_grid(sess, mode):
    for kind, lab, tag in draw.ENTRY_SETS:
        e = F.grid_entries(sess, kind)
        if e:
            yield f'grid_{tag}', F.plot_entry_grid(sess, e, lab, mode)


@figure('entry_single', '고른 entry 만 한 장씩 (번호 = entry_grid 의 번호)', modes=True, entry=True)
def entry_single(sess, mode, pick=None, pre_s=None, post_s=None):
    """pick = [번호, ...] 또는 {'세션 ID 앞부분': [번호, ...]}. None → 선택 창."""
    e = F.grid_entries(sess, 'all')
    if not e:
        return
    pre_s, post_s = F.PICK_PRE_S if pre_s is None else pre_s, F.PICK_POST_S if post_s is None else post_s
    if pick is None:
        done = sess.setdefault('picked', {})
        if 'choice' not in done:
            done['choice'] = F.ask_entries_window(sess, e, pre_s, post_s)
        nums, pre_s, post_s = done['choice']
        if mode == settings.FIG_SIGNAL_MODES[-1]:
            done.clear()
    elif isinstance(pick, dict):
        nums = [n for k, v in pick.items() if sess['session_id'].startswith(str(k)) for n in v]
    else:
        nums = pick
    for n in nums:
        if not 1 <= n <= len(e):
            print(f"  [{sess['session_id']}] entry {n}번 없음 (1 ~ {len(e)})")
            continue
        yield f'entry{n:02d}_win-{pre_s:g}to{post_s:g}s', F.plot_pick_entry(sess, n, e[n - 1], pre_s, post_s, mode)


@figure('opto_behavior', 'opto 자극마다 ±20 s 거리 · 속도')
def opto_behavior(sess):
    if not len(sess['evts']['opto_on']):
        return print(f"  [{sess['session_id']}] opto 이벤트 없음 — 건너뜀")
    yield 'opto_behavior', F.plot_opto_all(sess)


def _escape(sess):
    cam = space_figures.load_cam_track(sess)
    es = space_figures.escape_trials(sess, cam)
    if es is None or not es['rows']:
        return _no_stim(sess)
    return cam, es, space_figures.escape_groups(sess, es['rows'])


@figure('escape_panel', 'threat 뒤 도피: 궤적 · head direction · 속도 · 거리 · shelter 방향')
def escape_panel(sess):
    q = _escape(sess)
    for tag, lab, rows in q[2] if q else ():
        yield f'escape_panel_{tag}', space_figures.plot_escape_panel(q[0], rows, q[1]['grid'], f"{sess['session_id']}  |  {lab}", q[1]['name'])


@figure('trajectory_3d', '3D 궤적 (z = 시간) 과 위치 점유율')
def trajectory_3d(sess):
    q = _escape(sess)
    for tag, lab, rows in q[2] if q else ():
        yield f'trajectory_3d_{tag}', space_figures.plot_trajectory_3d(q[0], rows, f"{sess['session_id']}  |  {lab}")


X = extra_figures


@figure('trial_progression', '경험에 따른 변화: trial 전부 겹쳐 · trial 마다 한 줄 · 초기 → 후기 평균', modes=True, entry=True, fip=True)
def trial_progression(sess, mode, **kw):
    yield from X.trial_progression(sess, mode, **kw)


@figure('trial_details', 'trial 하나하나의 신호 · 속도 · 거리 (shelter · threat 음영)', modes=True, entry=True)
def trial_details(sess, mode, **kw):
    yield from X.trial_details(sess, mode, **kw)


@figure('trial_stack', 'trial 을 위아래로 쌓은 trace + 맨 위 평균 · 눈금자', modes=True, entry=True, fip=True)
def trial_stack(sess, mode, **kw):
    yield from X.trial_stack(sess, mode, **kw)


@figure('stim_signal', '자극 (opto · threat) 정렬 신호: 세션 전체 · 히트맵 · 평균 (위치 없는 세션도 가능)', modes=True, fip=True, events=True)
def stim_signal(sess, mode, **kw):
    yield from X.stim_signal(sess, mode, **kw)


@figure('fip_correction', 'FIP 보정 단계: raw → low-pass → fitted → dF → dF/F → z (전체 · 확대)', fip=True, events=True)
def fip_correction(sess, **kw):
    yield from X.fip_correction(sess, **kw)


@figure('opto_peri', 'opto 자극 전후 속도 · shelter 거리 (평균 ± s.e.m., trial 별, csv)')
def opto_peri(sess, **kw):
    yield from X.opto_peri(sess, **kw)


@figure('tracking_qc', 'DLC 추적 품질: bodypart 별 신뢰도 · 점프 · arena 밖')
def tracking_qc(sess):
    yield from X.tracking_qc(sess)


@figure('position_map', '위치별 지도: 체류 시간 · 신호 평균 · 속도', modes=True, fip=True)
def position_map(sess, mode):
    yield from X.position_map(sess, mode)


@figure('transient_distance', 'transient (신호 피크) 표시와 shelter 거리별 빈도', fip=True)
def transient_distance(sess):
    yield from X.transient_distance(sess)


@figure('shelter_epochs', 'shelter 를 옮긴 세션: 구간마다 entry 반응 비교 (전처리 4b 결과 필요)', modes=True, entry=True)
def shelter_epochs(sess, mode, **kw):
    yield from X.shelter_epochs(sess, mode, **kw)


@figure('trajectory_on_frame', '고른 영상 프레임 위에 궤적 (속도 색): 세션 전체 · threat 마다')
def trajectory_on_frame(sess, **kw):
    yield from frame_figures.trajectory_on_frame(sess, **kw)


# ── 그룹 그림 ────────────────────────────────────────────────────────────
G = group_figures
for _n, _t, _f, _s in (
        ('group_stats', 'state × 채널 평균 trace + bin 통계 (RM ANOVA · 사후검정 · 두 채널 비교, xlsx)', G.fig_stats, True),
        ('group_trace_behavior', 'state 별 거리 · 속도 · 신호 평균', G.fig_trace_behavior, True),
        ('group_trace_behavior_stats', '위 그림 + bin 통계', G.fig_trace_behavior_stats, True),
        ('group_trace_behavior_stats_main', '위 그림을 주요 state 네 개만', G.fig_trace_behavior_stats_main, True),
        ('group_threat_timeline', 'threat onset · shelter-in · offset 세 구간 평균', G.fig_threat_timeline, False),
        ('group_threat_timeline_behavior', '위 그림 + 거리 · 속도', G.fig_threat_timeline_behavior, False),
        ('group_threat_timeline_full', 'onset → 진입 구간을 생략하지 않은 timeline', G.fig_threat_timeline_full, False),
        ('group_threat_timeline_continuous', 'onset → 진입 → offset 을 모두 이은 timeline', G.fig_threat_timeline_continuous, False),
        ('group_escape_align', '도피를 threat onset · 달리기 시작 · 진입에 맞춰 비교', G.fig_escape_align, False),
        ('group_escape_fast_slow', '빠른 도피 vs 느린 도피', G.fig_escape_fast_slow, False),
        ('group_threat_response', '모든 threat 의 onset 직후 반응 + 혼합효과 모형', G.fig_threat_response, False)):
    def _wrap(f=_f, stats=_s):
        def run():
            if stats:
                G.compute_stats()
            f()
        return run
    figure(_n, _t, kind='group', entry=True, fip=True)(_wrap())

@figure('group_entry_exit_pool', 'entering / leaving shelter: 세션을 모은 평균 + 1 s bin 검정 (csv)', kind='group', entry=True, fip=True)
def group_entry_exit_pool(**kw):
    for coh, ss in G.COHORT_SESSIONS.items():
        G.use_ctx(G.GROUP_CTX[coh])
        d = G._gdir(coh)
        print(f'[{coh}]')
        for tag, fig in X.pooled_entry_exit(coh, ss, d, **kw):
            if d:
                p = os.path.join(d, f'FIP_{tag}.png')
                draw._save_fig(fig, p)
                print(f'  saved: {p}')
            plt.show() if settings.SHOW_FIGS else plt.close(fig)


# ── Miniscope 그림 ───────────────────────────────────────────────────────
M = miniscope_figures


def _peri(f):
    def run(S):
        for P in M.each_peri(S):
            f(S, P)
    return run


for _n, _t, _f in (('mini_overview', '세포 지도 · 전체 세포 히트맵 · 평균 활동 · 화면 이동', M.mini_overview),
                   ('mini_traces', '세포별 신호', M.mini_traces),
                   ('mini_population', '이벤트 정렬 집단 반응', _peri(M.mini_population)),
                   ('mini_top_cells', '반응이 가장 큰 세포의 trial 별 선', _peri(M.mini_top_cells)),
                   ('mini_response_map', '세포 위치에 반응 크기를 색으로', _peri(M.mini_response_map)),
                   ('mini_before_after', 'Shelter Remove 전후 비교', _peri(M.mini_before_after))):
    figure(_n, _t, kind='miniscope')(_f)
