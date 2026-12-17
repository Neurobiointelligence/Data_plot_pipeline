"""전처리 산출물 → 세션 dict. 읽는 파일은 <세션 폴더>/Analysis/{fip_analysis,behavior_analysis} 뿐이다 (원본은 열지 않음)."""
import glob
import json as _json
import os

import numpy as np
import pandas as pd
import pipeline_utils as U
from pipeline_utils import BEH_SUBDIR, FIP_SUBDIR

from .settings import *

NO_FIP = 'behavior_only'


def pre_files(d):
    """세션 폴더 d 안의 fip (Analysis\\fip_analysis) / beh (Analysis\\behavior_analysis) 결과 파일 경로 (없으면 None)."""
    sid = os.path.basename(os.path.normpath(d))
    def one(sub, suffix):
        folder = os.path.join(d, sub)
        p = os.path.join(folder, f'{sid}{suffix}')
        if os.path.isfile(p):
            return p
        hits = sorted(glob.glob(os.path.join(folder, f'*{suffix}')))
        return hits[0] if hits else None
    return dict(fip=one(FIP_SUBDIR, '_fip_preprocessed.csv'), fip_params=one(FIP_SUBDIR, '_fip_preprocessing_params.json'),
                beh_grid=one(BEH_SUBDIR, '_beh_on_fip_grid.csv'), beh=one(BEH_SUBDIR, '_beh_preprocessed.csv'),
                beh_events=one(BEH_SUBDIR, '_beh_events.csv'), beh_params=one(BEH_SUBDIR, '_beh_preprocessing_params.json'))


def is_session(d):
    """행동 전처리 결과가 있으면 세션. FIP 는 없어도 되고 (신호가 필요 없는 그림만), 위치가 없어도
    이벤트 표 + FIP 가 있으면 세션으로 본다 (homecage 처럼 DLC 가 없는 세션: 전처리 4c 결과)."""
    f = pre_files(d)
    if not f['beh_events']:
        return False
    return bool(f['beh_grid'] if f['fip'] and not f['beh'] else f['beh']) or bool(f['fip'])


def _behavior_clock(path):
    """FIP 가 없는 세션: 카메라 프레임 시각을 시간축으로."""
    return pd.read_csv(path, encoding='utf-8-sig', usecols=['time_s'])


def _read_json(p):
    try:
        with open(p, encoding='utf-8-sig') as f:
            return _json.load(f)
    except Exception:
        return {}


def _red_sensor_flag(raw_path):
    """원본 세션 폴더의 metadata-dir/*session_metadata*.json 의 Photo_RedSensorEnabled (없으면 None)."""
    if not raw_path or not os.path.isdir(raw_path):
        return None
    for mp in sorted(glob.glob(os.path.join(raw_path, 'metadata-dir', '*session_metadata*.json'))):
        v = _read_json(mp).get('session_metadata', {}).get('Photo_RedSensorEnabled')
        if isinstance(v, bool):
            return v
        if isinstance(v, str) and v.strip().lower() in ('true', 'false'):
            return v.strip().lower() == 'true'
    return None


def _has_data(v):
    """값이 실제로 들어 있는지 (유한값 10개 초과 + 변동 있음)."""
    v = pd.to_numeric(pd.Series(v), errors='coerce').to_numpy(float)
    v = v[np.isfinite(v)]
    return v.size > 10 and np.nanstd(v) > 0


def detect_cohort(sid, fip, pre_dir, raw_path, dark=()):
    """→ (코호트, 판별 근거). 순서: COHORT_BY_SESSION → 565 nm 신호 (+ metadata) → 단일 채널 규칙."""
    for key, coh in COHORT_BY_SESSION.items():
        if sid == str(key) or sid.startswith(str(key)):
            return coh, f'COHORT_BY_SESSION[{key!r}]'
    red_col = f"{WAVELENGTH['red']}_dFF(%)"
    red = red_col in fip.columns and _has_data(fip[red_col])
    flag = _red_sensor_flag(raw_path)
    if flag is not False:                                  # metadata 에 Red OFF 면 dual 동물이 아님 → 아래 규칙
        for w in dark:
            if w in DARK_CHANNEL_COHORT:
                return DARK_CHANNEL_COHORT[w], f'{w} 빛 없음 (3_FIP_preprocessing 이 제외) → 남은 채널만'
    if red and flag is not False:
        return DUAL_CHANNEL_COHORT, '565nm 신호' + (' + metadata Red ON' if flag else '')
    note = ('565nm 열은 있으나 metadata 에 Red sensor OFF' if red else
            'metadata 는 Red ON 인데 565nm 신호 없음' if flag else '565nm 신호 없음')
    if SINGLE_CHANNEL_COHORT and SINGLE_CHANNEL_COHORT != DUAL_CHANNEL_COHORT:
        return SINGLE_CHANNEL_COHORT, note + ' → 단일 채널'
    for p in (pre_dir, raw_path or ''):
        p = str(p).replace('\\', '/')
        for key in COHORTS:
            if key != DUAL_CHANNEL_COHORT and key in p:
                return key, note + ' → 경로 이름'
    return 'FIP_wt_CamKII+FGCaMP', note + ' → 기본값'


def load_pre_session(d):
    """전처리 결과 폴더 하나 → 세션 dict (fip_t, fps_fip, beh, evts, animal_id ...)."""
    sid = os.path.basename(os.path.normpath(d))
    f = pre_files(d)
    fpar, bpar = _read_json(f['fip_params']), _read_json(f['beh_params'])
    fip = pd.read_csv(f['fip'], encoding='utf-8-sig') if f['fip'] else _behavior_clock(f['beh'])   # FIP 없음 → 카메라 프레임 시각
    t = fip['time_s'].to_numpy(float)
    fs = float((fpar.get('settings') or {}).get('FPS') or 0) if f['fip'] else 0.0
    fs = fs or float(1.0 / np.median(np.diff(t)))
    raw_path = fpar.get('session_path') or bpar.get('session_path')

    # ── 행동 (FIP 격자) ──
    if f['fip'] and f['beh_grid']:
        g = pd.read_csv(f['beh_grid'], encoding='utf-8-sig')
        tg = g['time_s'].to_numpy(float)
        same = len(tg) == len(t) and np.allclose(tg, t, atol=1e-6)
        lin = (lambda c: g[c].to_numpy(float)) if same else \
              (lambda c: np.interp(t, tg, g[c].to_numpy(float), left=np.nan, right=np.nan))
        dist, spd = lin('dist_fip'), lin('spd_fip')
        grid_src = os.path.basename(f['beh_grid']) + ('' if same else ' (FIP time_s 로 다시 보간)')
    elif f['beh']:   # 4_Behavior_preprocessing 을 FIP 전처리보다 먼저 돌린 경우: 카메라 프레임 값을 FIP 시각으로 보간 (beh_on_grid 와 같은 방식)
        b = pd.read_csv(f['beh'], encoding='utf-8-sig', usecols=['time_s', 'dist_shelter_cm', 'speed_cm_s'])
        tb = b['time_s'].to_numpy(float)
        dist = np.interp(t, tb, b['dist_shelter_cm'].to_numpy(float), left=np.nan, right=np.nan)
        spd = np.interp(t, tb, b['speed_cm_s'].to_numpy(float), left=np.nan, right=np.nan)
        grid_src = os.path.basename(f['beh']) + ' → FIP time_s 로 보간'
    else:            # 위치가 없는 세션 (4c_Events_only): 이벤트 시각만 있다
        dist = spd = np.full(len(t), np.nan)
        grid_src = '위치 없음 — 이벤트만 (전처리 4c)'

    # ── 이벤트 ──
    ev = pd.read_csv(f['beh_events'], encoding='utf-8-sig')
    dur = bpar.get('sess_dur_s')
    dur = float(dur) if isinstance(dur, (int, float)) and np.isfinite(dur) else None
    tl = ev[ev['source'].astype(str).str.lower() == 'timeline']

    def find(pat):          # get_event_times 와 같은 규칙
        sel = tl[tl['event'].astype(str).str.contains(pat, case=False, na=False)]
        on = pd.to_numeric(sel['onset_s'], errors='coerce').to_numpy(float)
        off = pd.to_numeric(sel['offset_s'], errors='coerce').to_numpy(float)
        keep = np.isfinite(on)
        if dur is not None:
            keep = keep & (on >= 0) & (on <= dur)
        on, off = on[keep], off[keep]
        off = np.where(np.isfinite(off), off, on)          # point 이벤트는 off = on
        if dur is not None:
            off = np.clip(off, 0.0, dur)
        o = np.argsort(on, kind='stable')
        return on[o], off[o]

    def stays(name):
        s = ev[ev['event'].astype(str) == name]
        on = pd.to_numeric(s['onset_s'], errors='coerce').to_numpy(float)
        off = pd.to_numeric(s['offset_s'], errors='coerce').to_numpy(float)
        o = np.argsort(on, kind='stable')
        return on[o], off[o]

    threat_on, threat_off = find(r'Threat')
    shelter_rm, _ = find(r'Remove|remov')
    opto_on, opto_off = find(r'Opto')
    g_on, g_off = stays('general_shelter_stay')
    u_on, u_off = stays('genuine_shelter_stay')

    # ── 채널 ──
    coh, coh_src = detect_cohort(sid, fip, d, raw_path, fpar.get('dark_channels') or ()) if f['fip'] else (NO_FIP, 'FIP 전처리 결과 없음')
    if f['fip'] and coh not in COHORTS:
        raise KeyError(f'COHORTS 에 없는 코호트: {coh}')
    chans, dff, z = {}, {}, {}
    for k, sc in COHORTS.get(coh, {}).items():
        w = WAVELENGTH[k]
        col, zcol = f'{w}_dFF(%)', f'{w}_z'
        if col not in fip.columns or not _has_data(fip[col]):
            print(f'  ⚠ {sid}: {col} 신호 없음 → {k} 채널 생략')
            continue
        chans[k] = dict(sc, wavelength=w, col=col)
        dff[k] = fip[col].to_numpy(float)
        z[k] = (fip[zcol].to_numpy(float) if zcol in fip.columns else
                (dff[k] - np.nanmean(dff[k])) / np.nanstd(dff[k], ddof=1))
    if f['fip'] and not chans:
        raise ValueError(f'{sid}: 쓸 수 있는 채널이 없음 ({list(COHORTS[coh])})')

    gdc = ((bpar.get('settings') or {}).get('BEHAV') or {}).get('genuine_departure_cm')
    if gdc is not None and EXIT_DEPARTURE_CM and abs(float(gdc) - EXIT_DEPARTURE_CM) > 1e-9:
        print(f'  ⚠ {sid}: EXIT_DEPARTURE_CM ({EXIT_DEPARTURE_CM:g}) ≠ 4_Behavior_preprocessing 의 genuine_departure_cm ({gdc:g})')

    on, off = (u_on, u_off) if ENTRY_TYPE == 'genuine' else (g_on, g_off)
    beh = dict(dist_fip=dist, spd_fip=spd, general_on=g_on, general_off=g_off,
               genuine_on=u_on, genuine_off=u_off, shelter_on=on, shelter_off=off)
    evts = dict(threat_on=threat_on, threat_off=threat_off, shelter_rm=shelter_rm, opto_on=opto_on, opto_off=opto_off)
    return dict(session_id=sid, animal_id=sid, animal=sid.split('_')[0], path=d, raw_path=raw_path, files=f,
                events_only=not (f['beh'] or f['beh_grid']),
                fip_t=t, fps_fip=fs, sess_dur=dur, cohort=coh, cohort_src=coh_src, channels=chans,
                dff=dff, z=z, beh=beh, evts=evts, grid_src=grid_src, fip_params=fpar, beh_params=bpar)


STATE_LABELS = {
    'spont_entry' : 'spontaneous entry',
    'spont_exit'  : 'spontaneous exit',
    'threat_onset': 'threat onset',
    'threat_entry': 'threat entry',
    'threat_end'  : 'threat end',
    'threat_exit' : 'threat exit',
    'late_onset'  : 'late-trial threat onset',
    'late_entry'  : 'late threat entry',
    'late_end'    : 'late-trial threat end',
    'late_exit'   : 'late threat exit',
}


def find_departure_exits(beh, t, dist, min_cm=None):
    """방문(general bout)의 끝 중, 다음 방문 전까지 shelter 에서 min_cm 이상
    멀어진 것만 exit 로 인정한다. (입구에서 잠깐 나왔다 들어가는 peek 제외)"""
    if min_cm is None:
        min_cm = EXIT_DEPARTURE_CM
    g_on = np.asarray(beh['general_on'], float)
    g_off = np.asarray(beh['general_off'], float)
    out = []
    for k, off in enumerate(g_off):
        nxt = g_on[k + 1] if k + 1 < len(g_on) else t[-1]
        m = (t > off) & (t < nxt)
        if not m.any():
            continue                      # 세션 끝까지 shelter 안
        if min_cm <= 0 or np.nanmax(dist[m]) >= min_cm:
            out.append(off)
    return np.asarray(out, float)


def classify_states(sess, verbose=True):
    """6개 state 의 이벤트 시각을 sess['states'] 에, threat 별 표를 sess['threat_table'] 에 저장."""
    beh, evts, t = sess['beh'], sess['evts'], sess['fip_t']
    dist = beh['dist_fip']
    entries = np.asarray(beh['shelter_on'], float)          # ENTRY_TYPE 기준
    exits = find_departure_exits(beh, t, dist)
    thr_on = np.asarray(evts['threat_on'], float)
    thr_off = np.asarray(evts['threat_off'], float)
    rm = np.asarray(evts.get('shelter_rm', []), float)
    t_rm = rm.min() if len(rm) else np.inf

    used_en, used_ex = set(), set()
    st = {k: [] for k in STATE_LABELS}
    rows = []
    for i, (a, b) in enumerate(zip(thr_on, thr_off)):
        nxt = thr_on[i + 1] if i + 1 < len(thr_on) else np.inf
        after_rm = a >= t_rm
        drop = EXCLUDE_AFTER_SHELTER_REMOVE and after_rm

        cand = entries[(entries > a) & (entries < nxt)]
        en = cand[0] if len(cand) else np.nan
        ex = np.nan
        if np.isfinite(en):
            used_en.add(en)                       # threat 이후 첫 entry → spontaneous 아님
            c2 = exits[(exits > en) & (exits < nxt)]
            ex = c2[0] if len(c2) else np.nan
            if np.isfinite(ex):
                used_ex.add(ex)
        lat = en - a
        en_ok = np.isfinite(en) and (THREAT_ENTRY_MAX_LAT is None
                                     or lat <= THREAT_ENTRY_MAX_LAT)
        if not drop and np.isfinite(en):
            pre = 'threat' if en_ok else 'late'          # escape trial / late trial
            st[f'{pre}_onset'].append(a)
            st[f'{pre}_end'].append(b)
            st[f'{pre}_entry'].append(en)
            if np.isfinite(ex):
                st[f'{pre}_exit'].append(ex)

        if drop:
            status = 'shelter 제거 후 → 제외'
        elif not np.isfinite(en):
            status = 'entry 없음 → 그림 제외'
        elif not en_ok:
            status = f'late (> {THREAT_ENTRY_MAX_LAT:g} s)'
        else:
            status = 'escape'
        rows.append(dict(
            session=sess['animal_id'].split(' / ')[-1], threat=i + 1, onset_s=round(a, 1), end_s=round(b, 1),
            dist_at_onset_cm=round(float(dist[min(np.searchsorted(t, a), len(dist) - 1)]), 1),
            entry_lat_s=round(lat, 1) if np.isfinite(en) else np.nan,
            exit_lat_s=round(ex - a, 1) if np.isfinite(ex) else np.nan,
            stay_s=round(ex - en, 1) if np.isfinite(ex) else np.nan,
            after_remove=after_rm, status=status))

    lim = t_rm if EXCLUDE_AFTER_SHELTER_REMOVE else np.inf
    st['spont_entry'] = [e for e in entries if e not in used_en and e < lim]
    st['spont_exit'] = [e for e in exits if e not in used_ex and e < lim]

    sess['states'] = {k: np.asarray(v, float) for k, v in st.items()}
    sess['threat_table'] = pd.DataFrame(rows)
    if verbose:
        print('  ' + '  '.join(f"{k}={len(v)}" for k, v in sess['states'].items()))
        if len(rows):
            print('    ' + sess['threat_table'].drop(columns='session')
                  .to_string(index=False).replace('\n', '\n    '))
    return sess['states']


def split_learning_spont(sess):
    """classify_states 결과를 learning / spontaneous 로 나눈다.
    sess['states2'] 에 저장하고, 세션별 개수 dict 반환."""
    st0 = sess['states']
    thr = np.asarray(sess['evts']['threat_on'], float)
    t1 = thr.min() if len(thr) else np.inf                     # 첫 threat onset

    se = np.asarray(st0['spont_entry'], float)
    sx = np.asarray(st0['spont_exit'], float)
    st = dict(learning_entry=se[se < t1], learning_exit=sx[sx < t1],
              spont_entry=se[se >= t1],   spont_exit=sx[sx >= t1],
              threat_onset=np.asarray(st0['threat_onset'], float),
              threat_entry=np.asarray(st0['threat_entry'], float),
              threat_end=np.asarray(st0['threat_end'], float),
              threat_exit=np.asarray(st0['threat_exit'], float))

    row = dict(session=sess['animal_id'].split(' / ')[-1],
               first_threat_s=round(float(t1), 1),
               late_excluded=len(st0.get('late_entry', [])))
    for k in [k for k in STATES if k in st]:              # merge state 는 아래에서 따로 만든다
        n0 = len(st[k])
        row[k] = n0
    # merge = before threat (learning) + after threat (spontaneous).
    st['spont_entry_all'] = np.sort(np.r_[st['learning_entry'], st['spont_entry']])
    st['spont_exit_all']  = np.sort(np.r_[st['learning_exit'],  st['spont_exit']])
    row['spont_entry_all'] = len(st['spont_entry_all'])
    row['spont_exit_all']  = len(st['spont_exit_all'])
    sess['states2'] = st
    return row


TRIAL_COLS = ['session', 'animal', 'cohort', 'state', 'trial', 'trial_id', 'event_s', 'threat_idx',
              'lat_from_threat_onset_s', 'start_dist_cm', 'dist_at_event_cm', 'speed_pre1s_cm_s',
              'speed_post1s_cm_s', 'row']


def all_states(sess):
    """통계 state (states2) + late trial + opto onset."""
    out = {k: np.asarray(v, float) for k, v in sess['states2'].items()}
    out.update({k: np.asarray(sess['states'][k], float) for k in LATE_STATES})
    out['opto_on'] = np.asarray(sess['evts']['opto_on'], float)
    return out


def ztrial_window(st):
    """state st 의 trial z 창 (시작, 끝) s — settings ZTRIAL_*."""
    return -float(ZTRIAL_PRE_BY_STATE.get(st, ZTRIAL_PRE_S)), float(ZTRIAL_POST_BY_STATE.get(st, ZTRIAL_POST_S))


def trial_zscore(M, states, grid):
    """trial (행) 마다 그 state 의 z 창 안 평균 · 표준편차로 z-score → 행 전체 (저장 창 전체) 에 적용.
    창 경계는 격자 간격의 절반만큼 여유 → −2.0 s 같은 경계 샘플이 부동소수점 오차로 빠지지 않음. 창 안 값이 2개 미만 · 변화 없음 → NaN."""
    M = np.asarray(M, float)
    Z = np.full_like(M, np.nan)
    h = 0.5 * float(np.median(np.diff(grid))) if len(grid) > 1 else 0.0
    for i, st in enumerate(states):
        a, b = ztrial_window(st)
        v = M[i, (grid >= a - h) & (grid < b - h)]
        v = v[np.isfinite(v)]
        if v.size >= 2 and v.std() >= 1e-9:
            Z[i] = (M[i] - v.mean()) / v.std()
    return Z


def extract_trials(sess):
    """→ (trial 표, {이름: trial × 시간 배열}, grid)"""
    t, fs, sid = sess['fip_t'], sess['fps_fip'], sess['session_id']
    grid = np.arange(-int(round(SAVE_PRE_S * fs)), int(round(SAVE_POST_S * fs))) / fs
    src = {f'dff_{k}': v for k, v in sess['dff'].items()}
    src.update({f'z_{k}': v for k, v in sess['z'].items()})
    dist, spd = sess['beh']['dist_fip'], sess['beh']['spd_fip']
    src.update(dist=dist, speed=spd)
    thr_on, thr_off = sess['evts']['threat_on'], sess['evts']['threat_off']

    def at(x):                                   # x 시각 직후 샘플 
        return float(dist[min(int(np.searchsorted(t, x)), len(dist) - 1)])

    def mean_in(y, a, b):
        m = (t >= a) & (t < b)
        return float(np.nanmean(y[m])) if m.any() and np.isfinite(y[m]).any() else np.nan

    rows, arr = [], {k: [] for k in src}
    for st, evs in all_states(sess).items():
        for i, ev in enumerate(evs):
            ti, lat = np.nan, np.nan
            if st.startswith(('threat_', 'late_')) and len(thr_on):
                if st.endswith('_onset'):
                    ti = int(np.searchsorted(thr_on, ev, 'left')) + 1
                elif st.endswith('_end'):
                    ti = int(np.argmin(np.abs(thr_off - ev))) + 1
                else:                                            # entry / exit: 그 앞의 마지막 onset
                    ti = int(np.searchsorted(thr_on, ev, 'right'))
                lat = ev - thr_on[ti - 1] if 1 <= ti <= len(thr_on) else np.nan
            rows.append(dict(session=sid, animal=sess['animal'], cohort=sess['cohort'], state=st, trial=i + 1,
                             trial_id=f'{sid}#{i + 1}', event_s=ev, threat_idx=ti, lat_from_threat_onset_s=lat,
                             start_dist_cm=at(ev - 3.0), dist_at_event_cm=at(ev),
                             speed_pre1s_cm_s=mean_in(spd, ev - 1, ev), speed_post1s_cm_s=mean_in(spd, ev, ev + 1),
                             row=len(rows)))
            for k, y in src.items():
                arr[k].append(np.interp(ev + grid, t, y, left=np.nan, right=np.nan))
    trials = pd.DataFrame(rows, columns=TRIAL_COLS)
    arr = {k: (np.vstack(v) if v else np.empty((0, len(grid)))) for k, v in arr.items()}
    for k in sess['dff']:                        # trial z (settings ZTRIAL 창)
        arr[f'ztrial_{k}'] = trial_zscore(arr[f'dff_{k}'], trials['state'].to_numpy(str), grid)
    return trials, arr, grid


def set_entry(sess, entry=None):
    """entry 기준을 바꾼 세션 (원래 세션은 그대로). entry = 'general' | 'genuine' | None (settings 의 ENTRY_TYPE)."""
    entry = entry or ENTRY_TYPE
    if entry not in ('general', 'genuine'):
        raise ValueError("entry 는 'general' 또는 'genuine'")
    if sess.get('entry') == entry:
        return sess
    if entry not in sess['by_entry']:
        s = dict(sess, entry=entry)
        s['beh'] = dict(sess['beh'], shelter_on=sess['beh'][f'{entry}_on'], shelter_off=sess['beh'][f'{entry}_off'])
        classify_states(s, verbose=False)
        s['trial_counts'] = split_learning_spont(s)
        s['trials'], s['arr'], s['grid'] = extract_trials(s)
        sess['by_entry'][entry] = s
    return sess['by_entry'][entry]


def load_sessions(paths=(), verbose=True):
    """세션 폴더 (또는 상위 폴더) 목록 → 세션 dict 목록. [] = 선택 창, 'last' = 앞 노트북에서 쓴 세션."""
    out = []
    for d in U.select_sessions(paths, is_session, '행동 전처리 결과가 없음 → 4_Behavior_preprocessing 을 먼저 실행하세요'):
        try:
            s = load_pre_session(d)
            s['by_entry'] = {}
            s = set_entry(s)
        except Exception as e:
            print(f'  ❌ {os.path.basename(d)}: {e}')
            continue
        out.append(s)
        if verbose:
            b, e = s['beh'], s['evts']
            ch = ', '.join(f"{c['wavelength']} {c['label']}" for c in s['channels'].values()) or 'FIP 없음'
            tail = ' | 위치 없음 (이벤트만)' if s.get('events_only') else \
                   f" | stay general {len(b['general_on'])} / genuine {len(b['genuine_on'])}"
            print(f"▶ {s['session_id']} | {ch} | threat {len(e['threat_on'])} · opto {len(e['opto_on'])} · shelter remove {len(e['shelter_rm'])}"
                  + tail)
    return out


def trial_table(sessions, entry=None):
    """세션마다 state 별 trial 수."""
    ss = [set_entry(s, entry) for s in sessions]
    return pd.DataFrame([dict(s['trial_counts'], cohort=s['cohort'], entry=s['entry']) for s in ss])


def threat_table(sessions, entry=None):
    """threat 마다 entry / exit latency 와 판정 (escape · late · entry 없음)."""
    t = [set_entry(s, entry)['threat_table'] for s in sessions]
    t = [x for x in t if len(x)]
    return pd.concat(t, ignore_index=True) if t else pd.DataFrame()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def export_trials(sessions, entry=None):
    """trial 표 · trial 별 신호 배열을 <세션 폴더>/Analysis/plots/data 에 저장 (다른 프로그램에서 쓸 때만 필요)."""
    for s in (set_entry(x, entry) for x in sessions):
        base = os.path.join(U.out_dir_of(s['path'], os.path.join('Analysis', PLOT_SUBDIR, 'data')), f"{s['session_id']}_{s['entry']}")
        s['trials'].to_csv(base + '_trials.csv', index=False, encoding='utf-8-sig')
        s['threat_table'].to_csv(base + '_threat_table.csv', index=False, encoding='utf-8-sig')
        np.savez_compressed(base + '_peri_event.npz', grid=s['grid'], event_s=s['trials']['event_s'].to_numpy(float),
                            state=s['trials']['state'].to_numpy(str), **s['arr'])
        with open(base + '_summary.json', 'w', encoding='utf-8') as f:
            _json.dump(_jsonable(dict(session_id=s['session_id'], animal=s['animal'], cohort=s['cohort'], channels=s['channels'],
                                      entry=s['entry'], trial_counts=s['trial_counts'])), f, ensure_ascii=False, indent=1)
        print(f'  saved: {base}_*')
