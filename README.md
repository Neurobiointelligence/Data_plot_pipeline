# Data plot pipeline — Behavior · FIP · Miniscope

전처리된 세션 폴더를 읽어 세션별 그림과 여러 마리 통계를 만드는 노트북 모음입니다. 원본 영상이나 원시 신호는 열지 않습니다.

**먼저 [Preprocessing_pipeline](https://github.com/Neurobiointelligence/Preprocessing_pipeline) 저장소에서 전처리를 끝내야 합니다.** 아래에서 "전처리 `3`"처럼 쓴 번호는 그 저장소의 노트북입니다.

| 노트북 | 하는 일 | 필요한 전처리 결과 (세션 폴더의 `Analysis/`) |
|---|---|---|
| `1_Individual_analysis` | 세션별 state 분류 · trial 추출 · 그림 | `fip_analysis` (전처리 `3`) + `behavior_analysis` (전처리 `4`) |
| `2_Session_analysis` | 여러 마리 평균 · 통계 | 이 저장소 `1`번 결과 (`individual_analysis`) |
| `3_Miniscope_analysis` | miniscope 세션별 그림 · 이벤트 정렬 | `miniscope_analysis` (전처리 `5`) |
| `legacy/` | 단일 동물 그림 | `behavior_analysis` (전처리 `4`), 있으면 `fip_analysis` |

---

## 흐름

```mermaid
flowchart LR
    subgraph PRE["Preprocessing_pipeline 저장소"]
        FP[("fip_analysis/")]
        BP[("behavior_analysis/")]
        MP[("miniscope_analysis/")]
    end
    subgraph PLOT["이 저장소"]
        P1["1 Individual analysis"] --> IP[("individual_analysis/")] --> P2["2 Session analysis"]
        P3["3 Miniscope analysis"]
        LG["legacy/"]
    end
    FP --> P1
    BP --> P1
    MP --> P3
    BP --> LG
    FP -. 있으면 .-> LG
```

전처리와 같은 PC에서 이어서 돌리면 `SESSION_PATHS = 'last'`로 같은 세션을 이어받습니다.

---

## 저장소 구성

```
├── 1_Individual_analysis.ipynb        # 세션별 state 분류 · trial 추출 · 그림 (행동 + FIP)
├── 2_Session_analysis.ipynb           # 여러 마리 평균 · 통계 (행동 + FIP)
├── 3_Miniscope_analysis.ipynb         # miniscope 세션별 그림 · 이벤트 정렬
├── legacy/
│   ├── Escape_response_panel.ipynb    # escape response panel · 3D 궤적
│   └── Session_overview_heatmap.ipynb # 세션 개요 · 정렬 히트맵
├── pipeline_utils.py                  # 노트북이 같이 쓰는 함수 (세션 선택, 저장 위치, 편집용 PDF)
└── environment.yml                    # conda 환경 (Preprocessing_pipeline 과 같음)
```

> 노트북만 따로 옮기지 말고 **저장소 폴더째로** 쓰세요. 노트북은 위쪽 폴더에서 `pipeline_utils.py`를 찾습니다.
>
> `pipeline_utils.py`와 `environment.yml`은 Preprocessing_pipeline에도 똑같은 파일이 있습니다. **한쪽을 고치면 다른 쪽에도 복사하세요.**

---

## 요구 환경

전처리 `3`·`4`·`5`와 같은 `nbi_fip_analysis` 환경(Python 3.11)을 씁니다. 이미 만들었으면 다시 설치할 필요가 없습니다.

```bash
conda env create -f environment.yml
```

설정 셀에 경로를 적으면 선택 창 없이 돌아갑니다 (`1`의 Cell 19 entry 선택 창은 `PICK_ENTRIES`를 적거나 `EXTRA_FIGS`에서 끄면 뜨지 않습니다).

---

## 노트북

### 1 — 세션별 그림 (`1_Individual_analysis`)

entry / exit / threat 등 state를 나누고 trial을 잘라 저장한 뒤, state별 stack · 세션 개요 · threat 줌인 · 정렬 히트맵 · entry 격자 · escape response panel · 3D 궤적을 그립니다. 필요 없는 그림은 `EXTRA_FIGS`에서 끕니다. 전처리 `3`·`4`번 결과가 **둘 다** 있는 세션만 처리합니다.

### 2 — 여러 마리 통계 (`2_Session_analysis`)

`1`번 결과를 코호트별로 모아 동물을 반복 단위로 통계를 냅니다 (RM ANOVA, 사후검정, 채널 간 비교, 혼합효과 모형). 동물이 3마리보다 적은 state는 그림만 그립니다. 실행할 때마다 `OUT_ROOT`에 새 `run_<날짜>_<시각>` 폴더를 만듭니다.

### 3 — Miniscope 그림 (`3_Miniscope_analysis`)

전처리 `5`번 결과만 읽어 세포 지도 · 세션 활동 · 세포별 신호 · 이벤트 정렬(집단, 세포별, 지도) · Shelter Remove 전후 비교를 그립니다. QC 판정도 함께 보여줍니다. 세포마다의 반응과 p · q 값은 csv로, trial별 신호는 npz로 저장합니다.

### `legacy/`

이전 그림 노트북 3·4번(`3.Generate-Graph`, `4_additional_graph`)을 그림 이름으로 바꾼 것입니다. 원본 파일 대신 전처리 결과를 읽고, **한 번에 한 세션**(단일 동물)을 Run All로 끝까지 그립니다. `4_Behavior_preprocessing`을 먼저 돌리세요. FIP는 없어도 됩니다.

`SESSION_PATH`에 세션 폴더를 적거나 `'last'`로 두면 창 없이 돕니다. 비우면 폴더 선택 창이 한 번 뜹니다.

| 노트북 | 그림 | 저장 위치 |
|---|---|---|
| `Escape_response_panel` | escape response panel, 3D 궤적. 전체 · Shelter O · Shelter X (첫 Shelter Remove 시각으로 나눔, `SHELTER_SPLIT`) | `Analysis/escape_response_panel/` |
| `Session_overview_heatmap` | 세션 개요, opto 자극별 · 자극 전후 줌인, shelter 진입 · 자극 정렬 히트맵. FIP는 전처리 `3`번의 z-score(또는 dF/F, `FIP_VALUE`)를 다시 계산하지 않고 그대로 그림. FIP가 없으면 거리 · 속도만 | `Analysis/session_overview_heatmap/` |

shelter 체류 기준은 `4_Behavior_preprocessing`과 같습니다. 여러 마리를 모은 그림은 `2_Session_analysis`를 쓰세요.

---

## 트러블슈팅

**`전처리 결과가 없음`으로 세션이 빠짐**
`1`은 전처리 `3`·`4`번 결과가 둘 다 있어야 하고, `3`은 전처리 `5`번 결과가 있어야 합니다.

**`pipeline_utils.py 를 찾지 못했습니다`**
노트북만 다른 폴더로 복사한 경우입니다. 저장소 폴더 안에서 여세요.

---

## 알려진 제약

- `1_Individual_analysis`는 FIP가 있는 세션만 처리합니다.
- `legacy/`의 두 노트북은 한 번에 한 세션만 그립니다.
- 모든 노트북이 단일 동물(single-animal) DLC 추적 결과를 전제로 합니다.
- `Session_overview_heatmap`: 자극이 세션 시작 5초 이내 또는 종료 15초 이내에 있으면, 자극 정렬 히트맵에서 녹화 밖 구간만 비워 둡니다.

---

## 참조

플롯 구성은 Bhatt et al., *Nature Neuroscience* (2024)의 escape response panel 스타일을 따릅니다.
