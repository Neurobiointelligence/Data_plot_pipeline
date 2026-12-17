# Data plot pipeline — Behavior · FIP · Miniscope

전처리가 미리 뽑아 둔 데이터만 읽어 그림을 그립니다. 원본 영상이나 원시 신호는 열지 않습니다 (예외: `fip_correction` 의 맨 윗줄 raw).

**먼저 [Preprocessing_pipeline](https://github.com/Neurobiointelligence/Preprocessing_pipeline) 에서 전처리를 끝내야 합니다.** 아래에서 "전처리 `3`" 처럼 쓴 번호는 그 저장소의 노트북입니다.

그림은 모두 **`nbi_plots` 패키지** 하나에 들어 있고, 노트북은 그 패키지를 부르는 얇은 껍데기입니다. 노트북을 쓰든, 직접 파이썬에서 부르든 결과는 같습니다.

```python
import nbi_plots as npl

sessions = npl.load_sessions(['E:/data/10385_2026-10-02_15-33-58'])
npl.plot('entry_heatmap', sessions)                 # 그림 하나
npl.plot(['states_qc', 'session_overview'], sessions)   # 여러 개
npl.list_plots()                                    # 그릴 수 있는 그림 목록
```

---

## 노트북

노트북 이름이 곧 그리는 그림입니다. 설정 셀에 세션 폴더만 적고 Run All 하면 됩니다.

| 노트북 | 그리는 그림 | 필요한 전처리 결과 |
|---|---|---|
| `Session_overview_and_state_stack` | `states_qc`, `session_overview`, `state_stack`, `tracking_qc` | 행동 (전처리 `4`), 있으면 FIP (전처리 `3`) |
| `Shelter_entry_exit_heatmap` | `entry_heatmap`, `exit_heatmap`, `entry_grid`, `entry_single`, `shelter_epochs` | 〃 (`shelter_epochs` 는 전처리 `4b` 결과도 필요) |
| `Threat_opto_response_trace` | `threat_zoom`, `threat_zoom_stack`, `threat_heatmap`, `threat_on_off_mean`, `threat_to_shelter`, `opto_behavior`, `opto_peri`, `stim_signal` | 〃 |
| `Trial_progression_and_single_trials` | `trial_progression`, `trial_details`, `trial_stack` | 〃 |
| `FIP_correction_steps_and_transients` | `fip_correction`, `transient_distance`, `position_map` | 행동 + FIP |
| `Escape_trajectory_panel` | `escape_panel`, `trajectory_3d`, `trajectory_on_frame` | 행동 (전처리 `4`). `trajectory_on_frame` 은 배경으로 쓸 영상 프레임을 한 번 골라 둬야 합니다 |
| `Group_state_average_and_stats` | `group_stats`, `group_trace_behavior`, `group_trace_behavior_stats`, `group_trace_behavior_stats_main`, `group_entry_exit_pool` | 행동 + FIP (여러 세션) |
| `Group_threat_escape_timeline` | `group_threat_timeline`, `group_threat_timeline_behavior`, `group_threat_timeline_full`, `group_threat_timeline_continuous`, `group_escape_align`, `group_escape_fast_slow`, `group_threat_response` | 〃 |
| `Miniscope_cell_activity` | `mini_overview`, `mini_traces`, `mini_population`, `mini_top_cells`, `mini_response_map`, `mini_before_after` | `miniscope_analysis` (전처리 `5`) |

각 그림이 무엇을 그리는지는 노트북 맨 위 표와 `npl.list_plots()` 에 한 줄씩 적혀 있습니다.

late trial (threat onset 뒤 12 s 를 넘겨 들어온 trial) 이나 opto onset 처럼 기본 목록에 없는 state 도 저장은 되어 있습니다. 보고 싶으면 state 를 직접 주세요: `npl.plot('state_stack', sessions, states=['late_onset', 'late_entry', 'opto_on'])`.

**저장 위치** — 세션 그림: 세션 폴더의 `Analysis/plots/` (png + 편집용 pdf). 여러 마리 그림 · 통계표: `OUT_ROOT` 안에 실행할 때마다 새로 만드는 `run_<날짜>_<시각>/` 폴더.

---

## 흐름

```mermaid
flowchart LR
    subgraph PRE["Preprocessing_pipeline 저장소"]
        BP[("behavior_analysis/")]
        FP[("fip_analysis/")]
        MP[("miniscope_analysis/")]
    end
    subgraph PLOT["이 저장소"]
        PK["nbi_plots 패키지"]
        NB["노트북 9개"] --> PK
        PK --> S[("세션 폴더/Analysis/plots/")]
        PK --> G[("run_날짜_시각/ (여러 마리)")]
    end
    BP --> PK
    FP --> PK
    MP --> PK
```

전처리와 같은 PC에서 이어서 돌리면 `SESSION_PATHS = 'last'` 로 같은 세션을 이어받습니다.

---

## 패키지 쓰는 법

```python
import nbi_plots as npl

sessions = npl.load_sessions(['E:/data'])        # 폴더 밑의 세션을 모두 찾음, [] = 선택 창, 'last' = 직전 세션
npl.list_plots('session')                        # 'session' | 'group' | 'miniscope'
npl.plot('entry_heatmap', sessions, entry='genuine', mode='zscore')
npl.plot('group_stats', sessions, out_dir=npl.new_run_dir('E:/data/group_figures'))

npl.options('ZTRIAL')                            # 바꿀 수 있는 설정 찾기 (지금 값과 설명)
npl.set_options(SAVE_PDF=False, SHOW_FIGS=False) # 설정 바꾸기 (settings.py 를 고치지 않고)

npl.pick_frame(sessions)                         # 배경으로 쓸 영상 프레임 고르기 (창). at=135.0 / event='threat 2' 로도 가능
npl.trial_table(sessions)                        # state 별 trial 수
npl.threat_table(sessions)                       # threat 마다 entry · exit 시각과 판정
npl.export_trials(sessions, 'E:/data/trials.csv')
```

`plot()` 의 공통 인자

| 인자 | 뜻 |
|---|---|
| `entry` | `'general'` (기본) 또는 `'genuine'`. entry 를 쓰는 그림에만 적용되고 파일 이름에 붙습니다 |
| `mode` | `'dff'` = dF/F (%), `'zscore'` = trial z-score, `None` = 둘 다 |
| `out_dir` | 여러 마리 그림을 저장할 폴더 (`None` = 저장 안 함) |
| `save` | `False` 로 두면 화면에만 그립니다 |

---

## 기준 (모든 그림이 같은 값을 씁니다)

예전에는 그림마다 기준이 달랐습니다. 지금은 아래 하나로 통일했고, 여러 마리 실행마다 `group_analysis_parameters.txt` 에 그 실행에 쓴 값이 그대로 적힙니다.

### shelter 방문 (entry) — 행동 전처리에서 정해져 전처리 결과에 들어 있습니다

| 기준 | 값 | 뜻 |
|---|---|---|
| 들어감 | ROI 안 | 몸 중심이 shelter 다각형 안에 들어오면 진입 |
| 경계 여유 | 2 cm | 한 번 들어온 뒤 가장자리 밖 2 cm 까지는 아직 안으로 봄 |
| 재진입 합치기 | 2 s | 2 s 안에 다시 들어오면 한 번의 방문 |
| 머문 시간 | **3 s 이상** | 이보다 짧은 방문은 entry 로 세지 않음 |
| entry 시각 | 방문 시작 | 합친 방문의 시작 시각 |
| `general` | 위 조건을 만족한 방문 **전부** (기본값) | |
| `genuine` | 그중 직전 genuine stay 뒤 shelter 중심에서 **25 cm 이상** 멀어졌다 돌아온 방문 | 잠깐 나갔다 들어온 것을 새 entry 로 세지 않으려는 기준 |

entry 를 쓰는 그림은 모두 `ENTRY` 한 줄로 `general` / `genuine` 을 바꿀 수 있습니다. **시작 거리 필터 (20 / 25 / 40 cm) 는 쓰지 않습니다** — `genuine` 과 겹치는 기준이라 없앴습니다.

### 그 밖

| 기준 | 값 |
|---|---|
| exit | 나간 뒤 다음 방문 전까지 shelter 에서 25 cm 이상 멀어진 경우만 exit (`EXIT_DEPARTURE_CM`) |
| threat entry | threat onset 뒤 12 s 안의 첫 entry. 넘으면 late trial 로 빼둠 (`THREAT_ENTRY_MAX_LAT`) |
| trial 창 | 저장 −5 ~ +10 s, 그림은 그림마다 그 안에서 자름 |
| s.e.m. | 표준편차 (ddof = 1) / √n — 모든 그림 공통 |
| 통계 반복 단위 | 동물 (trial → 동물 대표값 → 통계). 동물이 3마리보다 적으면 평균만 그리고 통계 값은 n/a |

### z-score 창

| 쓰는 곳 | 창 | 설정 |
|---|---|---|
| trial 정렬 그림 · 통계 (`mode='zscore'`) | 이벤트 전 **−5 ~ 0 s** | `ZTRIAL_PRE_S`, `ZTRIAL_POST_S` |
| 세션 전체 그림 (`session_overview`, `states_qc`) | 세션 전체 | FIP 전처리의 `<채널>_z` |
| Miniscope 이벤트 정렬 | 이벤트 전 −10 ~ −2 s | `MINI_BASE` |

> 예전 `2_Session_analysis` 는 timeline · threat response 그림에서만 창 설정을 읽지 못해 **−5 ~ +5 s** 로 계산하고 있었습니다 (같은 노트북의 통계 그림은 −5 ~ 0 s). 지금은 모두 −5 ~ 0 s 입니다. 그래서 timeline · threat response 의 z 값은 예전 결과와 다릅니다.
>
> 그림마다 다른 창이 필요하면 `npl.set_options(ZTRIAL_PRE_S=..., ZTRIAL_POST_S=...)`, state 별 예외는 `ZTRIAL_PRE_BY_STATE` 로 정합니다.

---

## 저장소 구성

```
├── Session_overview_and_state_stack.ipynb
├── Shelter_entry_exit_heatmap.ipynb
├── Threat_opto_response_trace.ipynb
├── Trial_progression_and_single_trials.ipynb
├── FIP_correction_steps_and_transients.ipynb
├── Escape_trajectory_panel.ipynb
├── Group_state_average_and_stats.ipynb
├── Group_threat_escape_timeline.ipynb
├── Miniscope_cell_activity.ipynb
├── nbi_plots/                  # 그림 패키지
│   ├── settings.py             # 바꿀 수 있는 기준 · 색 · 저장 설정 (npl.options() 로도 확인)
│   ├── sessions.py             # 전처리 결과 읽기 · state 분류 · trial 자르기
│   ├── draw.py                 # 그림 공통 함수 (저장, s.e.m., 이벤트 표시)
│   ├── session_figures.py      # 세션 그림
│   ├── space_figures.py        # 궤적 · 도피 패널
│   ├── extra_figures.py        # trial 별 그림 · FIP 보정 단계 · 위치 지도 · 추적 QC · shelter 구간 비교
│   ├── frame_figures.py        # 영상 프레임 고르기 (창) 와 프레임 위 궤적
│   ├── group_figures.py        # 여러 마리 평균 · 통계
│   ├── miniscope_figures.py    # Miniscope 그림
│   └── plots.py                # npl.plot() · list_plots() · set_options()
├── pipeline_utils.py           # 세션 선택 · 저장 위치 · 편집용 PDF (Preprocessing_pipeline 과 같은 파일)
└── environment.yml             # conda 환경 (Preprocessing_pipeline 과 같음)
```

> 노트북만 따로 옮기지 말고 **저장소 폴더째로** 쓰세요. 노트북은 위쪽 폴더에서 `nbi_plots` 를 찾습니다.
>
> `pipeline_utils.py` 와 `environment.yml` 은 Preprocessing_pipeline 에도 똑같은 파일이 있습니다. **한쪽을 고치면 다른 쪽에도 복사하세요.**

---

## 요구 환경

전처리 `3`·`4`·`5` 와 같은 `nbi_fip_analysis` 환경 (Python 3.11) 을 씁니다. 이미 만들었으면 다시 설치할 필요가 없습니다.

```bash
conda env create -f environment.yml
```

---

## 전처리 결과 말고 더 필요한 그림

| 그림 | 더 필요한 것 | 어떻게 |
|---|---|---|
| `trajectory_on_frame` | 배경으로 쓸 영상 프레임 한 장 | 노트북의 `npl.pick_frame(sessions)` 셀에서 이벤트 (threat · opto) 구간 안의 프레임을 골라 `Analysis/plots/<세션>_bg_frame.png` 로 저장. 그 뒤로는 저장된 png 만 씁니다 |
| `shelter_epochs` | shelter 를 옮긴 시각과 새 위치 | 전처리 저장소의 `4b_Shelter_relocation` 을 한 번 돌려 구간을 정하면, 구간별로 다시 계산한 거리 · 체류가 저장됩니다 |
| `fip_correction` 의 raw 줄 | 원본 `fip/*_raw.csv` | 있으면 자동으로 맨 윗줄에 그리고, 없으면 low-pass 부터 그립니다 |

| `stim_signal` (homecage 세션) | 자극 시각 표 | 추적이 없는 세션은 전처리 저장소의 `4c_Events_only` 로 `timeline_events.csv` → `_beh_events.csv` 를 만들면 됩니다 |

**위치 (DLC) 가 없는 세션**은 신호와 자극 시각만 있으므로 `stim_signal` (자극 정렬 trace · 히트맵 · 평균) 과 `fip_correction` 만 그려지고, 거리 · 속도 · shelter 가 필요한 그림은 "위치 (DLC) 가 없는 세션 — 이 그림은 건너뜀" 이라고 알리고 넘어갑니다.

---

## 트러블슈팅

**세션이 목록에서 빠짐** — 세션 폴더의 `Analysis/behavior_analysis/` 가 있어야 합니다. FIP 가 없는 세션은 행동 그림만 그리고 여러 마리 그림에서는 빠집니다.

**`nbi_plots 를 찾지 못했습니다`** — 노트북만 다른 폴더로 복사한 경우입니다. 저장소 폴더 안에서 여세요.

**그림이 화면에 안 보임 / 너무 많이 뜸** — `npl.set_options(SHOW_FIGS=False)` 로 저장만 하거나, 노트북의 설정 셀에서 `MODE` 를 `'dff'` 또는 `'zscore'` 하나로 고정하세요.

---

## 알려진 제약

- 단일 동물 (single-animal) DLC 추적 결과를 전제로 합니다.
- 한 세션의 threat 는 보통 2–7회라 세포별 · 세션별 검정은 검정력이 낮습니다. 유의하지 않다는 것이 반응이 없다는 뜻은 아닙니다.
- 이벤트가 녹화 시작 · 끝에 너무 가까우면 그 trial 의 모자라는 구간은 비워 둡니다.

---

## 참조

도피 반응 패널 (`escape_panel`) 의 구성은 Bhatt et al., *Nature Neuroscience* (2024) 의 escape response panel 스타일을 따릅니다.
