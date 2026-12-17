"""모든 그림이 같이 쓰는 기준 · 설정. 값은 여기 한 곳에만 있다.

노트북에서 바꾸기: nbi_plots.set_options(ENTRY_TYPE='genuine', FIG_POST_S=8.0)
shelter stay 자체의 기준 (3 s 이상 · 2 s 이내 재진입 병합 · 경계 2 cm · genuine 25 cm) 은 Preprocessing_pipeline 의
4_Behavior_preprocessing 이 정해 저장하고, 여기서는 다시 계산하지 않는다.
"""

# ── 코호트 · 채널 ───────────────────────────────────────────────────────
#   green = 470 nm, red = 565 nm. 코호트마다 각 채널이 무엇인지 (표시 이름 · 짧은 이름 · 색).
#   그룹 그림은 같은 코호트끼리만 모아서 평균 · 통계를 낸다 (채널 의미가 코호트마다 다르므로).
COHORTS = {
    'FIP_pdyn_FGCaMP':      {'green': dict(label='Ca2+ (FGCaMP)',  short='Ca', color='#2ca02c')},
    'FIP_wt_CamKII+FGCaMP': {'green': dict(label='Ca2+ (FGCaMP)',  short='Ca', color='#2ca02c')},
    'FIP_wt_dLight+jRGECO': {'green': dict(label='DA (dLight)', short='DA', color='#2e8b3a'),
                             'red':   dict(label='Ca2+ (jRGECO)',  short='Ca', color='#f26b21')},
    # 위 dual 동물인데 한쪽 LED 가 꺼진 세션 (남은 채널만). 따로 두어야 dual 세션들의 두 채널 통계가 그대로 유지됨
    'FIP_wt_dLight+jRGECO_DA_only': {'green': dict(label='DA (dLight)', short='DA', color='#2e8b3a')},
    'FIP_wt_dLight+jRGECO_Ca_only': {'red':   dict(label='Ca2+ (jRGECO)',  short='Ca', color='#f26b21')},
}
WAVELENGTH = {'green': '470nm', 'red': '565nm'}   # 전처리 csv 의 열 이름 앞부분 (<파장>_dFF(%), <파장>_z)
DUAL_CHANNEL_COHORT   = 'FIP_wt_dLight+jRGECO'    # 565 nm 신호가 있는 세션
SINGLE_CHANNEL_COHORT = 'FIP_pdyn_FGCaMP'         # 470 nm 만 있는 세션. None → 폴더 경로에 코호트 이름이 있으면 그것, 없으면 FIP_wt_CamKII+FGCaMP
DARK_CHANNEL_COHORT   = {'565nm': 'FIP_wt_dLight+jRGECO_DA_only',     # 3_FIP_preprocessing 이 빛 없는 채널로 뺀 파장 → 코호트
                         '470nm': 'FIP_wt_dLight+jRGECO_Ca_only'}
COHORT_BY_SESSION     = {}                        # 자동 판별보다 우선. {'세션 ID 또는 앞부분': '코호트'}  예: {'10xxx': 'FIP_wt_CamKII+FGCaMP'}

# ── State 분류 ─────────────────────────────────
ENTRY_TYPE                   = 'general'   # entry 로 쓸 shelter stay: 'general' (3 s 이상 머문 방문 전부) | 'genuine' (그중 직전 stay 뒤 25 cm 이상 나갔다 온 것)
EXIT_DEPARTURE_CM            = 25.0        # exit 뒤 다음 방문 전까지 shelter 에서 이만큼 멀어져야 exit 로 인정 (0 = peek 포함 모두). beh 의 genuine_departure_cm 과 같게
THREAT_ENTRY_MAX_LAT         = 12.0        # s. threat onset 뒤 이 안의 첫 entry = threat entry, 넘으면 late trial (분석 제외). None = 전부 threat entry
EXCLUDE_AFTER_SHELTER_REMOVE = False       # True: 'Shelter Remove' 이후 이벤트 (threat 포함) 모두 제외

STATES = ('learning_entry', 'spont_entry', 'spont_entry_all',
          'learning_exit', 'spont_exit', 'spont_exit_all',
          'threat_onset', 'threat_entry', 'threat_end', 'threat_exit')
#   spont_entry_all / spont_exit_all = before threat (learning) + after threat 를 합친 것 (merge)
LATE_STATES  = ('late_onset', 'late_entry', 'late_end', 'late_exit')
EXTRA_STATES = LATE_STATES + ('opto_on',)   # 통계 기본 state 는 아니지만 같이 저장 (late trial, opto onset)
STATE_TITLE = {
    'learning_entry' : 'Spontaneous entry\n(before threat)', 'learning_exit' : 'Spontaneous exit\n(before threat)',
    'spont_entry'    : 'Spontaneous entry\n(after threat)',  'spont_exit'    : 'Spontaneous exit\n(after threat)',
    'spont_entry_all': 'Spontaneous entry\n(merge)',         'spont_exit_all': 'Spontaneous exit\n(merge)',
    'threat_onset'   : 'Threat onset',
    'threat_entry'   : 'Threat entry' + (f' (≤{THREAT_ENTRY_MAX_LAT:g} s)' if THREAT_ENTRY_MAX_LAT else ''),
    'threat_end'     : 'Threat end',   'threat_exit' : 'Threat exit',
    'late_onset'     : 'Late-trial threat onset', 'late_entry': 'Late threat entry', 'late_end': 'Late-trial threat end',
    'late_exit'      : 'Late threat exit', 'opto_on': 'Opto onset'}

# ── Trial 추출 창 (저장용, 넉넉하게) ──────────────────────────────────────
SAVE_PRE_S, SAVE_POST_S = 5.0, 10.0   # s. 그룹 그림은 이 안에서 창을 골라 쓴다 (기본 −5 ~ +5 s). 앞 5 s = threat onset z 기준 (−5 ~ 0 s) 을 담으려고

# ── Trial z-score 창 (state_stack · 그룹 통계가 같은 값을 씀) ───────────
#   trial 마다 이 창 안 dF/F 의 평균 · 표준편차로 z 를 구해 저장 창 전체 (−SAVE_PRE_S ~ +SAVE_POST_S) 에 적용 → peri_event.npz 의 ztrial_<채널>.
#   그림 · 통계는 이 값을 원하는 창으로 자르기만 함 → 보여주는 창 (FIG_PRE_S 등) 을 바꿔도 같은 trial 의 z 값은 그대로.
ZTRIAL_PRE_S, ZTRIAL_POST_S = 5.0, 0.0       # z 창 = 이벤트 −5 ~ 0 s → 모든 state 를 이벤트 전 baseline 만으로 z
ZTRIAL_PRE_BY_STATE  = {}                     # state 별 창 시작 예외 {state: s}. 예: {'threat_onset': 3.0} → −3 s 부터 (SAVE_PRE_S 이하)
ZTRIAL_POST_BY_STATE = {}                     # state 별 창 끝 예외 {state: s}. 예: {'threat_onset': 10.0} → +10 s 까지
#   이벤트 뒤 반응이 z 창에 들어가면 이벤트 뒤 하강이 이벤트 전 상승처럼 보임 (평균이 내려가서) → 창 끝 = 0 s. 그룹 그림도 이 값을 읽음

# ── 그림 ─────────────────────────────────────────────────────────────────
FIG_SIGNAL_MODES = ('dff', 'zscore')   # 신호 단위마다 그림 한 벌 (모든 세션 그림 공통): 'dff' = dF/F (%), 'zscore' = z-score
#   z 의 기준 구간은 그림마다 다르다 (README 의 "z-score 기준" 표)

# states_qc 그림
QC_TIME_RANGE_MIN = None               # x 범위 (분). None = 세션 전체, 예: (5, 20) → 5 ~ 20 분만

# state_stack 그림
FIG_STATES = ('learning_entry', 'spont_entry', 'learning_exit', 'spont_exit',
              'threat_onset', 'threat_entry', 'threat_end', 'threat_exit')   # 열 순서 (trial 2개 미만이면 열 생략)
FIG_PRE_S, FIG_POST_S = 5.0, 5.0        # 보여주는 시간 창 (s): 이벤트 −FIG_PRE_S ~ +FIG_POST_S (z 값은 ZTRIAL 창 기준이라 안 바뀜). 최대 = SAVE_PRE_S · SAVE_POST_S
FIG_XTICK_S = 1.0                       # x 축 (시간) 눈금 간격 (s)
FIG_TRIAL_YLIM = {'dff': None, 'zscore': (-3, 6)}     # 신호 trace 의 y 범위 (단위별, None = 자동). z 창 −5 ~ 0 s 면 threat end 평균이 +6 근처까지 감
STACK_SAVE_ROWS = True                 # True → 합친 그림과 함께 행마다 (distance · speed · 채널별) 따로도 저장
SHOW_FIGS = True                   # False → 화면에는 안 그리고 저장만
SAVE_SVG  = False                  # True → png 와 함께 svg 도 저장
SAVE_PDF  = True                   # True → png 와 함께 편집용 pdf 도 저장 (Illustrator 에서 선 · 면 · 글자를 하나씩 수정)


# ── 공통 색 · 단위 ─────────────────────────────────────────────────────────
SHELTER_C, THREAT_C, REMOVE_C, OPTO_C = '#88aaee', '#ff5555', '#aa00aa', '#00bb77'
STD = dict(dist='#37474f', speed='#ff8c1a', onset='#d40000')     # 거리 · 속도 · 이벤트 선
PLOT_SUBDIR = 'plots'          # 세션 그림 저장: <세션 폴더>/Analysis/plots
