"""전처리 · Data plot 노트북이 같이 쓰는 함수 (세션 선택, 결과 위치, 편집용 PDF 저장).

Preprocessing_pipeline 과 Data_plot_pipeline 저장소에 똑같은 파일이 하나씩 있습니다. 한쪽을 고치면 다른 쪽에도 복사하세요.

노트북은 자기 위치에서 위로 올라가며 이 파일을 찾으므로, 저장소 폴더 구조를 그대로 두고 쓰세요.
"""
import glob
import json
import logging
import os
from datetime import datetime

import matplotlib.collections as _mcoll
import numpy as np
import pandas as pd

logging.getLogger('fontTools').setLevel(logging.ERROR)    # pdf 저장 때 'MERG NOT subset ...' 메시지 숨김

# ── 결과 위치 (세션 폴더 기준) — 앞 단계가 쓰고 뒤 단계가 읽는 곳 ──────────────────
FIP_SUBDIR   = os.path.join('Analysis', 'fip_analysis')           # 3_FIP_preprocessing
BEH_SUBDIR   = os.path.join('Analysis', 'behavior_analysis')      # 4_Behavior_preprocessing
INDIV_SUBDIR = os.path.join('Analysis', 'individual_analysis')    # 1_Individual_analysis
MINI_SUBDIR  = os.path.join('Analysis', 'miniscope_analysis')     # 5_Miniscope_preprocessing
MINI_PLOT_SUBDIR = os.path.join('Analysis', 'miniscope_plot')     # 3_Miniscope_analysis

SAVE_PDF = True           # 노트북 Cell 1 의 SAVE_PDF 값으로 바뀜

_LAST_PATHS_FILE = os.path.join(os.path.expanduser('~'), '.fip_notebook_last_paths.json')


def load_last_paths():
    try:
        with open(_LAST_PATHS_FILE, 'r', encoding='utf-8') as f:
            return dict(json.load(f))
    except Exception:
        return {}


def save_last_paths(**kw):
    last = load_last_paths()
    last.update({k: v for k, v in kw.items() if v})
    try:
        with open(_LAST_PATHS_FILE, 'w', encoding='utf-8') as f:
            json.dump(last, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


def tk_root():
    import tkinter as tk
    r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True)
    return r


def ask_dir(title, initialdir=None):
    from tkinter import filedialog
    r = tk_root()
    f = filedialog.askdirectory(parent=r, title=title, initialdir=initialdir or None)
    r.destroy()
    return os.path.normpath(f) if f else None


# ── 세션 ──────────────────────────────────────────────────────────────────
def session_id_of(sess_path):
    return os.path.basename(os.path.normpath(sess_path))


def out_dir_of(sess_path, subdir):
    """<세션 폴더>/<subdir> (없으면 만든다)."""
    d = os.path.join(sess_path, subdir)
    os.makedirs(d, exist_ok=True)
    return d


def has_files(sess_path, subdir, *patterns):
    """patterns 중 하나라도 맞는 파일이 있으면 True."""
    return any(glob.glob(os.path.join(sess_path, subdir, p)) for p in patterns)


def select_sessions(paths, is_session, need):
    """세션 폴더 목록. 모든 노트북이 같은 방식으로 세션을 고른다.

    paths      : 세션 폴더 (또는 세션들이 든 상위 폴더) 목록.
                 []     → 폴더 선택 창 (여러 번 고르고, 다 골랐으면 취소)
                 'last' → 바로 앞에 실행한 노트북에서 쓴 세션 그대로
    is_session : 폴더 → 이 노트북이 처리할 수 있는 세션이면 True
    need       : 세션이 아닐 때 보여줄 설명 (무엇이 있어야 하는지)
    """
    out = []

    def add(folder):
        folder = os.path.normpath(folder)
        if not os.path.isdir(folder):
            print(f'  ⚠ 폴더가 없음: {folder}')
            return
        subs = sorted(d for d in glob.glob(os.path.join(glob.escape(folder), '*')) if os.path.isdir(d))
        cands = [folder] if is_session(folder) else [d for d in subs if is_session(d)]
        if not cands:
            print(f'  ⚠ 건너뜀 {session_id_of(folder)}: {need}')
        for d in cands:
            if d not in out:
                out.append(d)

    last = load_last_paths()
    if isinstance(paths, str) and paths.strip().lower() == 'last':
        paths = last.get('sessions') or []
        print(f'앞 노트북에서 쓴 세션 {len(paths)}개를 불러옴')
        if not paths:
            raise ValueError("SESSION_PATHS = 'last' 인데 저장된 세션이 없습니다. 경로를 적거나 [] 로 두세요")
    elif isinstance(paths, str):
        paths = [paths]
    if paths:
        for p in paths:
            add(p)
    else:
        print("세션 폴더 (또는 세션들이 든 상위 폴더) 를 고르세요. 다 골랐으면 '취소'.")
        start = last.get('session_dir')
        while True:
            f = ask_dir(f'세션 폴더 선택 ({len(out)}개 선택됨) — 끝내려면 취소', start)
            if not f:
                break
            start = os.path.dirname(f)
            add(f)
    if out:
        save_last_paths(session_dir=os.path.dirname(out[0]), sessions=out)

    print(f'세션 {len(out)}개')
    for s in out:
        print(f'   {session_id_of(s)}   ({s})')
    ids = [session_id_of(s) for s in out]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    if dups:
        print('⚠ 이름이 같은 세션이 여러 개 있음 (결과 표에서 구분되지 않음):', dups)
    if not out:
        print('⚠ 선택된 세션이 없습니다. 경로를 확인하고 이 셀을 다시 실행하세요.')
    return out


# ── 시간 기준 (FIP · 행동 전처리가 같은 시각을 0 으로 쓰게 함) ─────────────────────
def rel_time(ts, t0):
    """자정 기준 시각 → t0 기준 상대 시각 (자정 넘김 보정, ±12 h)."""
    return (np.asarray(ts, dtype=float) - t0 + 43200.0) % 86400.0 - 43200.0


def read_session_window(sess_path, start_events=('start',), end_events=('save',)):
    """→ (세션 시작 = 시간 0 (자정 기준 초), 세션 길이 s (모르면 None), 출처 파일).

    behavior/*session_timestamps.csv 의 start ~ save. 파일이 없으면 behavior/*.json 의 시작 시각.
    """
    beh = os.path.join(sess_path, 'behavior')
    hits = sorted(glob.glob(os.path.join(beh, '*session_timestamps.csv')))
    if hits:
        ts = pd.read_csv(hits[0], encoding='utf-8-sig')
        ev = ts['event'].astype(str).str.strip().str.lower()
        tt = pd.to_numeric(ts['timestamp_s'], errors='coerce')
        t0, t1 = tt[ev.isin(start_events)].dropna(), tt[ev.isin(end_events)].dropna()
        if t0.empty:
            raise ValueError(f'session_timestamps.csv 에 시작 이벤트 {start_events} 없음: {hits[0]}')
        start, src = float(t0.iloc[0]), os.path.basename(hits[0])
        if t1.empty:
            print('  ⚠ 세션 종료 이벤트 없음 — 시작 뒤 전체 사용')
            return start, None, src
        return start, float(rel_time(t1.iloc[-1], start)), src
    for p in sorted(glob.glob(os.path.join(beh, '*.json'))):
        with open(p, encoding='utf-8') as f:
            meta = json.load(f)
        if 'Other_SessionStartTime' in meta:
            print('  ⚠ session_timestamps.csv 없음 — JSON 의 시작 시각 사용, 시작 뒤 전체 사용')
            d = datetime.fromisoformat(meta['Other_SessionStartTime'])
            return d.hour * 3600 + d.minute * 60 + d.second + d.microsecond / 1e6, None, os.path.basename(p)
    raise FileNotFoundError(f'세션 시작 시각을 알 수 없음 (session_timestamps.csv / behavior JSON 없음): {sess_path}')


# ── 편집용 PDF 저장 (Illustrator 등에서 선 · 면 · 점 · 글자를 하나씩 선택 · 이동 · 수정) ──────────
def _drawn_extent(a, rend):
    """요소가 그려지는 화면 범위 [[x0, y0], [x1, y1]] (모르면 None)."""
    try:
        if not isinstance(a, _mcoll.Collection):
            p = a.get_window_extent(rend).get_points()
            return p if np.isfinite(p).all() else None
        # 점 · 면 · 화살표 모음 (scatter, fill_between, quiver, 3D 등): matplotlib 이 그리는 순서대로 직접 계산
        # (i 번째 = 모양 paths[i] → 크기 transforms[i] → transform → 위치 offsets[i])
        paths = a.get_paths()
        if not len(paths):
            return None
        tr = a.get_transform()
        Ts = np.asarray(a.get_transforms(), float).reshape(-1, 3, 3)
        offs = np.asarray(a.get_offsets(), float).reshape(-1, 2)
        offs = a.get_offset_transform().transform(offs) if len(offs) else np.zeros((1, 2))
        if not len(Ts) and len(offs) == 1:
            pts = tr.transform(np.concatenate([np.asarray(q.vertices, float) for q in paths])) + offs[0]
        else:
            pts = []
            for i in range(max(len(paths), len(offs))):
                v = np.asarray(paths[i % len(paths)].vertices, float)
                if len(Ts):
                    T = Ts[i % len(Ts)]
                    v = v @ T[:2, :2].T + T[:2, 2]
                pts.append(tr.transform(v) + offs[i % len(offs)])
            pts = np.concatenate(pts)
        pts = pts[np.isfinite(pts).all(axis=1)]
        return np.array([pts.min(axis=0), pts.max(axis=0)]) if len(pts) else None
    except Exception:
        return None


def save_pdf(fig, path):
    """편집용 PDF 저장 (path 의 확장자 → .pdf). SAVE_PDF = False 면 저장 안 함.
    - 글자 = 텍스트 (pdf.fonttype 42) → Illustrator 에서 글자 그대로 수정
    - 축 안에 다 들어오는 선 · 면 · 점 · 이미지는 clip (잘라내기 마스크) 없이 저장 → Clip Group 없이 하나씩 선택 · 이동
      축 밖으로 넘치는 요소만 clip 을 남김 (요소마다 따로라서 역시 요소 단위로 이동 가능)
    - 흰 바탕 사각형 (그림 · 축 배경) 은 빼고 저장 → 빈 곳을 눌러도 배경이 잡히지 않음
    저장한 뒤 그림은 원래대로 되돌림 (화면 · png · svg 에는 영향 없음)."""
    if not SAVE_PDF or fig is None:
        return None
    out = os.path.splitext(path)[0] + '.pdf'
    undo = []
    try:
        fig.canvas.draw()                                          # 위치 · 크기 확정
        try:
            rend = fig.canvas.get_renderer()
        except AttributeError:
            rend = fig._get_renderer()
        for a in fig.findobj(lambda o: o is not fig and o.get_visible() and o.get_clip_on()):
            cb = a.get_clip_box()
            if cb is None or a.get_clip_path() is not None:       # 사각형이 아닌 clip 은 그대로
                continue
            p, c = _drawn_extent(a, rend), cb.get_points()
            if p is not None and (p[0] >= c[0] - 1).all() and (p[1] <= c[1] + 1).all():
                lay = a.get_in_layout()
                a.set_clip_on(False)
                a.set_in_layout(False)                             # 축 안이므로 여백 (bbox_inches='tight') 계산에서 빼도 됨
                undo.append(lambda a=a, lay=lay: (a.set_clip_on(True), a.set_in_layout(lay)))
        for pa in [fig.patch] + [ax.patch for ax in fig.axes]:
            fc = tuple(pa.get_facecolor())
            if pa.get_visible() and fc[3] > 0 and min(fc[:3]) >= 0.99:   # 흰 바탕
                pa.set_facecolor('none')
                undo.append(lambda pa=pa, fc=fc: pa.set_facecolor(fc))
        fig.savefig(out, bbox_inches='tight')
    finally:
        for f in reversed(undo):
            f()
    return out
