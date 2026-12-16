"""Miniscope 세션 QC 와 실험을 계속할지 판정. 5_Miniscope_preprocessing 이 부르고, 결과 JSON 은 Data plot 3 도 읽음.

기준값은 노트북 Cell 1 의 QC_LIMITS 에서 옴 — 이 파일에는 계산식과 근거만 있음.
기준의 근거 (SOURCE) 는 셋으로 나눔:
  문헌      논문에 그 숫자가 그대로 있음
  문헌+실험실  논문에 방향 (예: 밝기가 줄면 안 됨) 만 있고 숫자는 우리가 정함
  실험실     문헌에서 숫자를 찾지 못해 우리가 정함 → 데이터가 쌓이면 고칠 것
"""
import glob, json, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

OK, WARN, STOP, NA = '통과', '주의', '중단', '판정 못 함'
COLOR = {OK: '#2E7D32', WARN: '#E08A00', STOP: '#C62828', NA: '#777777'}

REF = {
    'Resendez2016': ('Resendez 2016 Nat Protoc', 'https://doi.org/10.1038/nprot.2016.021'),
    'Wang2025':     ('Wang 2025 STAR Protoc', 'https://doi.org/10.1016/j.xpro.2025.103972'),
    'Tat2025':      ('HIV-1 Tat 2025 STAR Protoc', 'https://doi.org/10.1016/j.xpro.2025.103958'),
    'Dual2026':     ('Dual-color miniscope 2026 iScience', 'https://doi.org/10.1016/j.isci.2026.115514'),
    'Steinmetz2017': ('Steinmetz 2017 eNeuro', 'https://doi.org/10.1523/ENEURO.0207-17.2017'),
    'eLife110277':  ('Phillips 2026 eLife', 'https://doi.org/10.7554/eLife.110277'),
    'JoVE66916':    ('JoVE 66916 (검색 요약만 확인)', 'https://www.jove.com/t/66916'),
    'Sun2024':      ('Sun 2024 STAR Protoc', 'https://doi.org/10.1016/j.xpro.2024.103110'),
}

# key: (이름, 단위 표시, 나쁜 방향, 근거 종류, 문헌, 걸렸을 때 할 일)
ITEM = {
    'dropped_frames':   ('빠진 프레임', '{:.0f}개', 'high', '문헌', ['Dual2026'], '케이블 · PC 부하를 점검하고, 빠진 구간을 분석에서 뺌'),
    'saturated_frames': ('포화 픽셀이 있는 프레임', '{:.2%}', 'high', '문헌+실험실', ['Resendez2016'], 'LED 나 gain 을 낮춤 (LED 를 먼저)'),
    'led_percent':      ('LED 세기 (최대)', '{:.0f}%', 'high', '문헌', ['Resendez2016', 'Tat2025'], 'LED 를 20% 아래로 낮추고, 어두우면 gain 을 올림'),
    'duration_min':     ('촬영 시간', '{:.0f}분', 'high', '문헌', ['Resendez2016', 'Wang2025'], '촬영을 나누거나 LED 를 끄는 구간을 넣음 (예: 10분 켜고 5분 끔)'),
    'brightness_drop':  ('밝기 감소 (같은 LED 구간의 처음 → 끝)', '{:.1%}', 'high', '문헌+실험실', ['Wang2025', 'Sun2024'], 'LED 를 낮추거나 촬영을 줄임. 세션 사이에 2–3일 쉼'),
    'active_cell_drop': ('활동한 세포 수 감소 (앞 1/3 → 뒤 1/3)', '{:.0%}', 'high', '문헌+실험실', ['Resendez2016'], '광퇴색인지 확인 (밝기 감소와 함께 보기), 촬영을 줄임'),
    'motion_fraction':  ('움직임 구간 비율', '{:.1%}', 'high', '실험실', ['Resendez2016'], '베이스플레이트와 고정 나사를 확인. 나사가 멀쩡하면 시멘트를 다시 붙임'),
    'shift_at_limit':   ('이동량 / 보정 한계', '{:.0%}', 'high', '실험실', [], 'max_shift 를 올려 다시 계산'),
    'motion_suspects':  ('transient 가 움직임에 몰린 세포', '{:.0%}', 'high', '실험실', [], '해당 세포를 EXCLUDE_CELLS 에 적고, 비율이 높으면 움직임부터 해결'),
    'n_accepted':       ('accepted 세포 수', '{:.0f}개', 'low', '문헌+실험실', ['JoVE66916'], '초점을 다시 맞추고, 그래도 적으면 1–2주 뒤 재확인'),
    'cells_vs_best':    ('세포 수 / 이 동물의 이전 최고 세션', '{:.0%}', 'low', '실험실', [], '같은 초점 · 시야인지 이전 세션의 cell_map 과 비교'),
    'sync_rate_hz':     ('집단 동시 발화 (움직임 구간 제외)', '{:.3f} Hz', 'high', '문헌+실험실', ['Steinmetz2017'], '간질성 활동 · 과발현 가능성. 영상과 행동을 직접 확인하기 전에는 촬영을 잇지 않음'),
    'long_transients':  ('1분 넘게 켜져 있는 세포', '{:.0%}', 'high', '문헌+실험실', ['eLife110277'], '해당 세포를 제외. 많으면 과발현 · 세포 손상을 의심'),
    'clean_trials':     ('움직임 없는 trial 수 (가장 많은 이벤트)', '{:.0f}회', 'low', '실험실', [], '움직임 trial 을 빼면 통계에 쓸 수가 부족함. trial 이나 세션을 더함'),
    'clock':            ('행동 시계 맞춤', '{}', 'flag', '실험실', [], 'harp 기록 확인. 맞추기 전에는 이벤트 분석에 쓰지 않음'),
}


def _load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def _one(folder, pat):
    h = sorted(glob.glob(os.path.join(glob.escape(folder), pat)))
    return h[0] if h else None


def judge(key, v, limits):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return NA
    if ITEM[key][2] == 'flag':
        return OK if v else STOP
    warn, stop = limits[key]
    bad = (lambda x, th: x > th) if ITEM[key][2] == 'high' else (lambda x, th: x < th)
    return STOP if stop is not None and bad(v, stop) else WARN if warn is not None and bad(v, warn) else OK


def _intervals(x):
    k = np.flatnonzero(np.diff(np.r_[0, np.asarray(x, int), 0]))
    return k[::2], k[1::2]


def acquisition_metrics(sess, out, limits):
    """0–1단계가 끝나면 계산할 수 있는 지표 (세포 추출 전에 촬영 상태를 먼저 볼 때)."""
    M = os.path.join(sess, 'miniscope'); S = _load(os.path.join(out, 'session.json')); fps, T = S['fps'], S['T']
    v, x = {}, dict(changes=[])
    fm = np.load(os.path.join(out, 'frame_mean.npy')).astype(float) - S.get('dark', 0.0)      # 렌즈 안쪽 평균 − 센서 바닥값
    v['duration_min'] = T / fps / 60
    f, e, mj = _one(M, 'frame_times_*.csv'), _one(M, 'events_*.csv'), os.path.join(M, 'metadata.json')
    meta = _load(mj) if os.path.exists(mj) else {}
    cam = meta.get('camera', {}); x['camera'] = {k: cam.get(k + '_at_start') for k in ('led_percent', 'gain', 'focus_percent')}
    cuts = [0, T]
    if f:
        ft = pd.read_csv(f)
        if 'source_frame' in ft:
            v['dropped_frames'] = float(np.clip(np.diff(ft['source_frame']) - 1, 0, None).sum() + (meta.get('stats', {}).get('frames_dropped_queue_full') or 0))
        if 'sat_px' in ft:
            v['saturated_frames'] = float((ft['sat_px'] > 0).mean())
        if e and 'harp_time' in ft and len(ft) == T:
            ev = pd.read_csv(e); ht = ft['harp_time'].to_numpy(float)
            pr = ev[(ev['kind'] == 'param') & ev['detail'].astype(str).str.match(r'(led|gain|focus)=')]
            for h, d in zip(pd.to_numeric(pr['harp_time'], errors='coerce'), pr['detail']):
                x['changes'].append((float(h - ht[0]), d))
                if ht[0] < h < ht[-1]:
                    cuts.append(int(np.searchsorted(ht, h)))
    if x['camera']['led_percent'] is not None:
        # LED 0% 로 적혔는데 화면이 밝은 세션이 있음 (10371 2026-11-10) → 그런 값은 쓰지 않음
        led = [float(x['camera']['led_percent'])] + [float(d[4:]) for _, d in x['changes'] if d.startswith('led=')]
        v['led_percent'] = max(led) if max(led) > 0 else None
    cuts = sorted(set(cuts)); i = int(np.argmax(np.diff(cuts))); a, b = cuts[i], cuts[i + 1]     # LED · gain · 초점이 그대로인 가장 긴 구간
    a += int(5 * fps) if a else 0
    m = int(60 * fps); x['segment_s'] = (a / fps, b / fps)
    v['brightness_drop'] = float(1 - np.median(fm[b - m:b]) / np.median(fm[a:a + m])) if b - a >= 5 * m else None
    s1 = os.path.join(out, 'step1.json')
    if os.path.exists(s1):
        v['motion_fraction'] = float(np.load(os.path.join(out, 'motion_events.npy')).mean())
        st = _load(s1)['shift_stats']
        x['peak_shift_px'] = max(abs(st[p][q]) for p in 'yx' for q in ('min_fullres', 'max_fullres'))
        v['shift_at_limit'] = x['peak_shift_px'] / (limits['max_shift_px'])
    return v, x, fm


def cell_metrics(sess, out, sid, limits):
    P = np.load(os.path.join(out, f'{sid}_mini_preprocessed.npz')); info = _load(os.path.join(out, f'{sid}_mini_params.json'))
    cells = pd.read_csv(os.path.join(out, f'{sid}_mini_cells.csv')); ev = pd.read_csv(os.path.join(out, f'{sid}_mini_events.csv'))
    tr = pd.read_csv(os.path.join(out, 'transient_events.csv')); fps, T, n = info['fps'], info['n_frames'], len(cells)
    mo, t = P['motion'].astype(bool), P['time_s']; v, x = dict(n_accepted=info['n_accepted']), dict(n_review=info['n_review'], tag=info['tag'])
    v['clock'] = bool(info['clock'].get('aligned'))
    if n:
        tr = tr[tr['cell_id'].isin(cells['cell_id'])]
        act = [tr.loc[(tr.frame >= a * T / 3) & (tr.frame < (a + 1) * T / 3), 'cell_id'].nunique() for a in (0, 2)]
        v['active_cell_drop'] = 1 - act[1] / act[0] if act[0] else None
        v['motion_suspects'] = float(cells['motion_suspect'].mean())
        run = []
        for z in P['z']:
            s, e = _intervals(z > 3); run.append((e - s).max() / fps if len(s) else 0)
        v['long_transients'] = float((np.array(run) > 60).mean())
        x['long_cells'] = cells['cell_id'][np.array(run) > 60].tolist()
        w = max(1, int(0.25 * fps)); co = np.zeros(T)                           # 0.5 s 안에 transient 가 시작한 세포의 비율
        for _, g in tr.groupby('cell_id'):
            h = np.zeros(T + 1); np.add.at(h, np.clip(g.frame - w, 0, T), 1); np.add.at(h, np.clip(g.frame + w + 1, 0, T), -1)
            co += np.cumsum(h)[:T] > 0
        co /= n; x['coactive'] = co
        s, e = _intervals(co >= limits['sync_cell_fraction']); hit = [i for i, (a, b) in enumerate(zip(s, e)) if not mo[a:b].any()]
        still = (~mo).sum() / fps
        v['sync_rate_hz'] = len(hit) / still if still and n >= 10 else None     # 세포가 10개보다 적으면 비율이 의미 없음
    ev = ev[ev['in_recording'].astype(bool)] if len(ev) else ev
    if v['clock'] and len(ev):
        name = ev['event'].value_counts().index[0]; on = ev.loc[ev.event == name, 'start_s']
        # Data plot 3 의 '움직임 trial' 기본 기준과 같음 (−10 ~ +20 s 에서 움직임 프레임 5% 초과)
        v['clean_trials'] = float(sum(mo[(t >= o - 10) & (t <= o + 20)].mean() <= 0.05 for o in on)); x['trial_event'] = f'{name} {len(on)}회 중'
    return v, x


def animal_of(sid):
    return sid.split('_')[0]


def previous_qc(sess, sid, tag):
    """같은 폴더에 있는 이 동물의 이전 세션 QC 결과 (같은 CNMF-E 설정만, 날짜순)."""
    pat = os.path.join(glob.escape(os.path.dirname(os.path.abspath(sess))), glob.escape(animal_of(sid)) + '_*', 'Analysis', 'miniscope_analysis', '*_mini_qc.json')
    r = sorted((_load(f) for f in glob.glob(pat)), key=lambda q: q['session_id'])
    return [q for q in r if q['session_id'] < sid and q.get('tag') == tag]


def decide(rows, weeks, prev):
    """→ (판정, 이유, 할 일). 판정은 사람이 최종 확인하기 위한 제안."""
    st = {r['key']: r['status'] for r in rows}; names = lambda s: [r['item'] for r in rows if r['status'] == s]
    if st.get('sync_rate_hz') == STOP:
        return '촬영 중지 · 확인', '집단 동시 발화가 기준을 넘음', '원본 영상과 행동 영상에서 발작 여부를 확인. 실제 간질성 활동이면 이 동물을 제외'
    if st.get('n_accepted') == STOP:
        low_before = bool(prev) and prev[-1]['decision'] in ('대기 후 재확인', '제외 검토') and _days(prev[-1]['session_id'], rows[0]['session_id']) >= 7
        if (weeks is not None and weeks >= 12) or low_before:
            why = f'주입 후 {weeks:.0f}주인데' if weeks is not None and weeks >= 12 else '1주 넘게 기다린 뒤에도'
            return '제외 검토', f'{why} 세포 수가 기준 미만', '렌즈 위치와 발현을 조직에서 확인 (Tat2025: 12주까지 활동이 없으면 관류)'
        return '대기 후 재확인', '세포 수가 기준 미만', '초점을 다시 맞춰 보고, 그대로면 1–2주 뒤 짧게 촬영해 다시 확인 (Sun2024)'
    if names(STOP):
        return '고친 뒤 재촬영', '중단 항목: ' + ', '.join(names(STOP)), '아래 표의 할 일을 먼저 해결하고 짧은 시험 촬영으로 다시 확인'
    if names(WARN):
        return '계속 (조정)', '주의 항목: ' + ', '.join(names(WARN)), '다음 촬영 전에 아래 표의 할 일을 적용'
    return '계속', '걸린 항목 없음' + (' (판정 못 함: ' + ', '.join(names(NA)) + ')' if names(NA) else ''), '같은 설정으로 계속'


def _days(a, b):
    d = lambda s: pd.Timestamp(s.split('_')[1])
    return (d(b) - d(a)).days


def run_qc(sess, out, sid, limits, injection=None, quick=False):
    """injection: {'동물': 'YYYY-MM-DD'}. quick=True 면 촬영 지표만 (저장 안 함)."""
    v, x, fm = acquisition_metrics(sess, out, limits)
    weeks = None
    if (injection or {}).get(animal_of(sid)):
        weeks = (pd.Timestamp(sid.split('_')[1]) - pd.Timestamp(injection[animal_of(sid)])).days / 7
    prev = []
    if not quick:
        cv, cx = cell_metrics(sess, out, sid, limits); v.update(cv); x.update(cx)
        prev = previous_qc(sess, sid, x['tag']); best = max((q['values'].get('n_accepted') or 0 for q in prev), default=0)
        if best:
            v['cells_vs_best'] = v['n_accepted'] / best
    rows = []
    for k, (name, fmt, way, kind, refs, todo) in ITEM.items():
        if k not in v and (quick or k == 'cells_vs_best'):
            continue
        val, s = v.get(k), judge(k, v.get(k), limits)
        warn, stop = limits[k] if way != 'flag' else (None, None)
        lim = ' / '.join('—' if th is None else ('> ' if way == 'high' else '< ') + fmt.format(th) for th in (warn, stop)) if way != 'flag' else '— / 맞추지 못함'
        txt = '—' if s == NA else ('됨' if val else '안 됨') if way == 'flag' else fmt.format(val)
        if k == 'clean_trials' and s != NA:
            txt = f"{x['trial_event']} {txt}"
        rows.append(dict(session_id=sid, key=k, item=name, value=txt, status=s, limit=lim, basis=kind, refs=[REF[r] for r in refs], todo=todo if s in (WARN, STOP) else ''))
    d = decide(rows, weeks, prev)
    q = dict(session_id=sid, animal=animal_of(sid), tag=x.get('tag'), decision=d[0], reason=d[1], todo=d[2], weeks_after_injection=weeks, values=v, rows=rows,
             info={k: x[k] for k in ('camera', 'changes', 'segment_s', 'peak_shift_px', 'n_review', 'long_cells', 'trial_event') if k in x}, limits=limits)
    if not quick:
        with open(os.path.join(out, f'{sid}_mini_qc.json'), 'w', encoding='utf-8') as fo:
            json.dump(q, fo, ensure_ascii=False, indent=1, default=float)
        pd.DataFrame(rows).drop(columns=['refs']).to_csv(os.path.join(out, f'{sid}_mini_qc.csv'), index=False, encoding='utf-8-sig')
    return q, dict(fm=fm, coactive=x.get('coactive'))


def table(q):
    d = pd.DataFrame(q['rows'])
    d['refs'] = [', '.join(f'<a href="{u}">{n}</a>' for n, u in r) or '—' for r in d['refs']]
    d['limit'] = d['limit'].str.replace('<', '&lt;').str.replace('>', '&gt;')      # 부등호가 HTML 태그로 읽히지 않게
    d = d[['item', 'value', 'status', 'limit', 'basis', 'refs', 'todo']]
    d.columns = ['항목', '값', '판정', '기준 (주의 / 중단)', '기준의 근거', '문헌', '할 일']
    return d.style.hide(axis='index').map(lambda s: f'color:{COLOR[s]};font-weight:bold', subset=['판정']).set_properties(**{'text-align': 'left'})


def figure(q, tr, out, fps):
    """밝기 · 움직임 · 동시 발화 · 세포 SNR 한 장 → <sid>_mini_qc.png"""
    sid = q['session_id']; P = np.load(os.path.join(out, f'{sid}_mini_preprocessed.npz')); cells = pd.read_csv(os.path.join(out, f'{sid}_mini_cells.csv'))
    n = len(tr['fm']); m = np.arange(n) / fps / 60; mo = P['motion'].astype(bool); k = max(1, int(fps))
    fig = plt.figure(figsize=(13, 7.5), constrained_layout=True); g = fig.add_gridspec(3, 4)
    ax = [fig.add_subplot(g[i, :3]) for i in range(3)]; bx = [fig.add_subplot(g[i, 3]) for i in range(3)]
    ax[0].plot(m[::k], pd.Series(tr['fm']).rolling(k, center=True, min_periods=1).median()[::k], color='#333333', lw=.8)
    lo, hi = q['info']['segment_s']; ax[0].axvspan(lo / 60, hi / 60, color='#2F6DB5', alpha=.08, lw=0)
    for s, d in q['info']['changes']:
        if 0 < s / 60 < m[-1]:
            ax[0].axvline(s / 60, color='#E08A00', lw=.8)
    ax[0].set(ylabel='Brightness in lens\n(dark subtracted)', title='Brightness (blue = constant-setting segment used for drift, orange = LED/gain/focus change)')
    ax[0].set_ylim(0)
    sh = np.abs(P['shifts']).max(1); ax[1].plot(m, sh, color='#333333', lw=.5); ax[1].axhline(q['limits']['max_shift_px'], color='#C62828', ls='--', lw=1)
    ax[1].fill_between(m, 0, q['limits']['max_shift_px'], where=mo, color='#999999', alpha=.4, lw=0)
    ax[1].set(ylabel='Shift (sensor px)', title='Motion (grey = motion interval, red = correction limit)')
    if tr['coactive'] is not None:
        c = tr['coactive'] * 100; ax[2].plot(m, c, color='#BBBBBB', lw=.5); ax[2].plot(m, np.where(mo, np.nan, c), color='#333333', lw=.5)
        ax[2].axhline(q['limits']['sync_cell_fraction'] * 100, color='#C62828', ls='--', lw=1)
    ax[2].set(ylabel='Cells starting a\ntransient in 0.5 s (%)', title='Population synchrony (light = during motion, red = synchronous-event threshold)', xlabel='Time from first frame (min)')
    for a in ax:
        a.set_xlim(0, m[-1])
    for tier, col in (('accepted', '#2F6DB5'), ('review', '#C0392B')):
        s = cells[cells.tier == tier]
        bx[0].hist(s['peak_snr'], bins=np.arange(0, max(25, cells['peak_snr'].max() + 1) if len(cells) else 25, 1), color=col, alpha=.6, label=f'{tier} {len(s)}')
        bx[1].scatter(s['rate_per_min'], s['motion_ratio'], s=12, color=col, alpha=.7, lw=0)
    bx[0].set(xlabel='Peak SNR', ylabel='Cells', title='Signal quality'); bx[0].legend(frameon=False, fontsize=8)
    bx[1].axhline(1, color='#999999', lw=.8); bx[1].set(xlabel='Transients / min', ylabel='Motion ratio', title='Transients in motion (1 = chance)')
    im = P['cn_pnr']; bx[2].imshow(im, cmap='gray', vmax=np.percentile(im, 99.5)); bx[2].set_axis_off(); bx[2].set_title('Cn x PNR')
    for a in ax + bx[:2]:
        a.spines[['top', 'right']].set_visible(False)
    fig.suptitle(sid, fontsize=11); fig.savefig(os.path.join(out, f'{sid}_mini_qc.png'), dpi=150)
    return fig


def trend(sess, sid, tag):
    """이 동물의 세션별 변화표 (QC 가 저장된 세션만)."""
    pat = os.path.join(glob.escape(os.path.dirname(os.path.abspath(sess))), glob.escape(animal_of(sid)) + '_*', 'Analysis', 'miniscope_analysis', '*_mini_qc.json')
    r = [q for q in sorted(map(_load, glob.glob(pat)), key=lambda q: q['session_id']) if q.get('tag') == tag]
    pc = lambda v: '—' if v is None else f'{v:.1%}'
    return pd.DataFrame([dict(세션=q['session_id'], accepted=q['values']['n_accepted'], review=q['info']['n_review'], LED=q['values'].get('led_percent'), gain=q['info']['camera']['gain'],
                              focus=q['info']['camera']['focus_percent'], 밝기감소=pc(q['values'].get('brightness_drop')), 움직임=pc(q['values'].get('motion_fraction')), 판정=q['decision']) for q in r])
