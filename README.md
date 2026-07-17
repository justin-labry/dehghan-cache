# dehghan-cache — Utility-Driven TTL Caching on RLlib / IcarusGym

Dehghan et al., *"A Utility Optimization Approach to Network Cache Design"*
(INFOCOM 2016 / IEEE-ACM ToN 2019)의 **utility-driven TTL 캐싱** 알고리즘을
[IcarusGym](https://github.com/) (Icarus ICN 시뮬레이터의 Gymnasium/RLlib 포팅) 환경 위에
RLlib `Policy` / `Algorithm`으로 구현한 연구용 저장소입니다.

ICN/CDN 캐시 연구에서 **RL 정책과 고전 캐시 정책을 같은 환경·같은 지표로 비교**하는
프레임워크의 벤치마크 축이며, IEEE TNSM 제출을 목표로 합니다.

> **먼저 읽어야 할 문서**: 이 저장소는 2026-07-12에 논문 수식 ↔ 코드 ↔ 환경 계약을 대조한
> 전면 리뷰를 거쳤습니다. 버그·의도적 변형·함정 목록은 [`status.md`](status.md)에 정리되어
> 있으니, 코드를 수정하거나 결과를 신뢰하기 전에 반드시 참고하세요.

---

## 1. 핵심 아이디어

캐시를 "hit probability `h_i`를 결정하는 TTL 제어 문제"로 보고, 콘텐츠별 효용
`U_i(h_i)`의 합을 캐시 용량 제약 `Σ s_i·h_i ≤ B` 아래에서 최대화합니다.
매 요청마다 정책은

1. 콘텐츠별 도착률 `λ_i`를 추정하고,
2. TTL을 gradient 방식(primal / dual / primal-dual 중 하나)으로 갱신하며,
3. 모델 hit probability `h_i`를 다시 계산하고,
4. 배치마다 용량 제약의 Lagrange 승수 `α`를 한 번 갱신합니다.

**어떤 캐시 정책을 흉내내는지는 꽂아넣는 효용함수 `U`가 결정**합니다.

| 논문 정책 | 설정 | 효용함수 |
|---|---|---|
| **FIFO** | `utility_type='fifo'` (`is_reset` 자동 False) | `FifoUtilityFunction` (역설계 U) |
| **LRU** | `utility_type='lru'` (`is_reset` 자동 True) | `LruUtilityFunction` (역설계 U, li 함수) |
| **Proportionally-fair** | `utility_type='beta-fairness'`, `beta=1.0` | β-fair, `U=w·log h` |
| **Max-min fair** | `utility_type='beta-fairness'`, `beta=inf` | β-fair, `h*=B/N` |

> `beta-fairness`는 β 하나로 계열 전체를 포괄합니다: `β=0`(LFU/water-filling),
> `β=1`(proportional fair), `β=2`(min potential delay), `β=∞`(max-min).
> **주의**: `prop-fair`, `max-min`은 `utility_type` 값이 아니라 β 설정입니다.

이론값: 균형에서 콘텐츠 평균 hit probability ≈ `B/N`. 실측 npz(N=10⁴, B=10³)도
0.094~0.100으로 수렴함을 확인했습니다(§`status.md`).

---

## 2. 저장소 구조

```
dehghan-cache/
├─ dehghan_cache/                      # ── 핵심 패키지 (RLlib Policy/Algorithm)
│  ├─ dehghan_cache_policy.py          #   DehghanCachePolicy: TTL 제어·α 학습·λ 추정 (알고리즘 본체)
│  ├─ dehghan_cache_agent.py           #   DehghanCacheAlgorithm(=Agent) + DEFAULT_CONFIG + validate_config
│  ├─ cost_function.py                 #   elastic 저장비용 C, C' (linear/square/cubic/exp)
│  ├─ dummy_cache_policy.py / _agent   #   passive 관측용(RandomPolicy 기반) — 액션 무시, 통계만 측정
│  ├─ utility_functions/               #   BetaFairness / Fifo / Lru — U, U', U'⁻¹
│  └─ evaluation/
│     ├─ numerical.py                  #   closed-form / oracle hit prob + α root-finding (ground truth)
│     └─ dehghan_cache_callbacks.py    #   콜백 베이스
├─ experiments/
│  ├─ experiment0/                     # ── 논문 Fig.5 재현 세트 (기준 실험)
│  │  ├─ dehghan_{fifo,lru,prop_fair,max_min_fair}/   # utility-driven 4 정책
│  │  ├─ fifo/ , lru/                                 # plain 베이스라인
│  │  ├─ numerical/                    #   compute_alphas.py, compute_hit_probs.py
│  │  ├─ plots/                        #   plot_results2.py (비교 그림)
│  │  └─ experiment0_callbacks.py      #   결과 npz 저장 콜백
│  └─ experiment1 … experiment10/      # 파생 실험 (동일 패턴; lfu/, dehghan/ 등 추가)
├─ analyze_npz.py / inspect_npz.py     # 결과 npz 분석·조회 도구
├─ analyze_results.py                  # Icarus pickle 결과 분석 도구
├─ docs/                               # 아키텍처 / 시퀀스 mermaid 다이어그램
├─ tests/                              # pytest 단위 테스트
├─ status.md                           # ★ 코드 리뷰 핸드오프 문서 (버그·변형·함정)
├─ requirements-dev.txt                # 테스트 의존성 (pytest만)
└─ results_*.npz / *.png               # 실행 결과 아카이브 (git에 커밋됨)
```

---

## 3. 환경 설정

### 3.1 사전 요구사항 — 형제 저장소 3개

이 프로젝트는 아래 세 저장소가 **정확한 경로에** 있어야 동작합니다.

| 저장소 | 경로 | 로딩 방식 |
|---|---|---|
| `dehghan-cache` (본 저장소) | `/home/labry/git/dehghan-cache` | 스크립트가 `sys.path`에 REPO_ROOT 삽입 |
| `IcarusGym` (플랫폼) | `/home/labry/git/IcarusGym` | **하드코딩 `sys.path.insert`** (pip 미설치) |
| `icarus` (원본 시뮬레이터) | `/home/labry/git/icarus` | pip **editable** 설치 (v0.8.1) |
| `GymProxy` | `/home/labry/git/GymProxy` | pip **editable** 설치 (v1.0.0) |

> ⚠️ **`IcarusGym` 경로는 각 `main*.py` 안에 `/home/labry/git/IcarusGym`로 하드코딩**되어 있습니다.
> 다른 위치에 체크아웃했다면 각 스크립트의 `sys.path.insert(0, '/home/labry/git/IcarusGym')`
> 줄을 수정해야 합니다.

### 3.2 Python 환경

- **venv**: `.venv/` (Python **3.11.13**) — git에 포함되지 않으므로 새 체크아웃 시 재구성 필요.
- 런타임 의존성 매니페스트(`requirements.txt` 등)는 **없습니다**. 버전 진실은 `.venv`뿐입니다:

  | 패키지 | 버전 | 비고 |
  |---|---|---|
  | ray | **2.8.1** | 구 RLlib 스택. 업그레이드 금지 |
  | gymnasium | 0.28.1 | 1.x API 아님 |
  | numpy | **1.26.4** | `<2` 필수 (`np.int` 등 제거 별칭 주의) |
  | scipy | 1.16.2 | li 함수, root-finding |
  | torch | 2.8.0 | |
  | h5py | 3.14.0 | 체크포인트 HDF5 |

```bash
# 환경 확인
/home/labry/git/dehghan-cache/.venv/bin/python --version
/home/labry/git/dehghan-cache/.venv/bin/pip freeze          # 런타임 버전의 유일한 출처

# venv를 새로 만든 경우: editable 설치 재연결
.venv/bin/pip install -e /home/labry/git/icarus -e /home/labry/git/GymProxy
```

---

## 4. 사용법 — 논문 Fig.5 재현

> ⚠️ **모든 스크립트는 저장소 루트에서 실행하세요.** 콜백/numerical은 결과 npz를
> **CWD 기준**으로 저장하고, `plot_results2.py`는 `/home/labry/git/dehghan-cache/`
> **절대경로**로 읽습니다. 다른 디렉토리에서 돌리면 파일이 흩어져 그림이 안 그려집니다.

```bash
cd /home/labry/git/dehghan-cache

# ── (1) utility-driven 4 정책 시뮬레이션 (결과 npz는 루트에 저장됨)
.venv/bin/python experiments/experiment0/dehghan_fifo/main_zipf.py          # FIFO   (NUM_EPISODES=600)
.venv/bin/python experiments/experiment0/dehghan_lru/main_zipf.py           # LRU    (300)
.venv/bin/python experiments/experiment0/dehghan_prop_fair/main_fig_5_zipf.py   # prop-fair (300)  ← 스크립트명 다름!
.venv/bin/python experiments/experiment0/dehghan_max_min_fair/main_zipf.py  # max-min (5100, 매우 오래 걸림)

# ── (2) 고전 정책 closed-form 기준곡선
.venv/bin/python experiments/experiment0/numerical/compute_hit_probs.py     # results_numerical_*.npz 생성
#   (compute_alphas.py 는 α 값을 print 만 하는 진단용 — 생략 가능)

# ── (3) 비교 그림 생성
.venv/bin/python experiments/experiment0/plots/plot_results2.py             # results_*_fig_5_zipf.png
```

**실행 스크립트 이름이 디렉토리마다 다릅니다** (Fig.5-zipf 기준):
`dehghan_fifo/main_zipf.py`, `dehghan_lru/main_zipf.py`,
`dehghan_max_min_fair/main_zipf.py`, 그러나 **`dehghan_prop_fair/main_fig_5_zipf.py`**.
각 디렉토리의 밋밋한 `main.py`는 `_mu`(또는 fig_7) 변형이지 Fig.5-zipf가 아닙니다.

`experiment1`~`experiment10`은 파생 실험으로 동일한
`<policy>/{config,main}*.py → numerical/ → plots/` 패턴을 따릅니다.

---

## 5. 주요 설정 (config_*.py)

각 실험 디렉토리의 `config_fig_5_zipf.py`가 상수를 정의하며, 동시에 Icarus
시뮬레이터의 config로도 쓰입니다(앞부분 상수 ↔ 뒷부분 `experiment[...]` 트리 일관 필요).

| 키 | 유효값 / 예 | 의미 |
|---|---|---|
| `ALG_TYPE` | `'primal'` / `'dual'` / `'primal-dual'` | TTL gradient 갱신 방식 (기본 dual, max-min은 primal-dual) |
| `UTILITY_TYPE` | `'fifo'` / `'lru'` / `'beta-fairness'` | 효용함수 계열 |
| `UTILITY_BETA` | `0` / `1` / `2` / `np.inf` | β-fair 계열의 β |
| `UTILITY_INPUT` | `'hit-probability'` / `'hit-rate'` | x=h vs x=r (Panigrahy 모드) |
| `IS_RESET` | `bool` | reset vs non-reset TTL (fifo↔False, lru↔True 강제 페어링) |
| `W_PREPROCESS_TYPE` | `'lambda-as-w'` | 도착률을 가중치로 사용 (재현 실험 필수 — env weight는 상수 1.0) |
| `ARRIVAL_STATS_TYPE` | `'zipf'` / `'inter-arrival-time'` / `'arrival-rate'` | oracle λ vs 온라인 추정 |
| `IS_ELASTIC_B` | `bool` | 캐시 크기 B도 정책이 제어할지 |
| `C_TYPE` | `'linear'`/`'square'`/`'cubic'`/`'exp'` | elastic 저장비용 형태 |
| `N_CONTENTS`, `B`(`B_0`), `NUM_EPISODES`, `LR_GAMMA`(γ) | — | 스케일·학습률 (논문 그림은 N=10⁴, B=10³) |

> RLlib 흐름상 `compute_actions`는 요청마다(배치=1) 호출되고, α 갱신은 에피소드 배치
> 종료 시 1회 실행됩니다. `LR_GAMMA=1e-8`은 이 배치 구조에 맞춰 튜닝된 값이니
> 배치 구조를 바꾸면 함께 재튜닝해야 합니다(자세한 근거는 `status.md` D6/BUG-4).

---

## 6. 결과 분석 도구

```bash
# npz 빠른 조회 (키/shape/앞 10개 값)
.venv/bin/python inspect_npz.py results_dehghan_fifo_fig_5_zipf.npz

# npz 상세 분석 (통계 + Top/Bottom N + 그래프 + CSV) — 옵션은 ANALYZE_NPZ_README.md 참조
.venv/bin/python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --no-plot
.venv/bin/python analyze_npz.py results_dehghan_fifo_fig_5_mu.npz --full-output dehghan_fifo_all_data.txt
.venv/bin/python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --top 100 --save-plots --export-csv

# Icarus pickle 결과 분석 (csv/json/png → analysis_output/)
.venv/bin/python analyze_results.py result.pickle
```

**npz 스키마** (콜백 산출물): `is_`(콘텐츠 ID), `hit_probs`(콘텐츠별 누적 hit 비율),
`hit_probs_utility`, `request_counts`, `hit_counts`, `mean_cache_hit_ratio`(≈ B/N이면 정상),
`min_hit_ratio`(max-min 지표), `total_utility`.

**파일명 규칙**: `results_dehghan_<policy>_fig_5_<workload>.npz` (utility-driven),
`results_numerical_<policy>_fig_5*.npz` (closed-form 기준곡선). 루트의
`*_1500_1300_*`, `*_20260425_*` 등 접미사는 과거 런 태그입니다.

---

## 7. 테스트

```bash
.venv/bin/python -m pytest tests/
```

단위 테스트(Ray/IcarusGym 없이 실행 가능):

| 파일 | 커버리지 |
|---|---|
| `test_utility_roundtrip.py` | 각 효용함수 `U'(U'⁻¹(y)) ≈ y` |
| `test_lambda_estimator.py` | timestamp 기반 λ 추정기 τ̂→1/λ 수렴 (BUG-1) |
| `test_config_validation.py` | `__init__`에서 enum 정규화·페어링 강제 (BUG-4) |
| `test_checkpoint.py` | export/import 왕복 동등성 (BUG-5) |

---

## 8. 문서 & 알려진 함정

- **[`status.md`](status.md)** — 코드 리뷰 핸드오프 문서. 논문 수식 매핑, P0/P1 버그(수정 완료),
  "고치지 말 것"인 의도적 변형(D1~D8), 재현성 위생, 미해결 결정 사항 정리.
- **`docs/`** — 아키텍처 및 make/reset/step 시퀀스 mermaid 다이어그램
  (`*_mermaid.md` + 논문 설명용 `human-easy-*` 버전).
- **`IcarusGym_to_fix.md`** — 플랫폼(IcarusGym) 쪽 이슈 기록.

주의할 함정 몇 가지 (전체는 `status.md`):

- **인덱스 컨벤션**: 콘텐츠 ID는 1-based, 정책 내부 배열은 `n=N+1`이고 index 0은 더미.
  반면 `numerical.py`는 0-indexed. 공유 static method 수정 시 양쪽 확인 필수.
- **두 개의 `alg_type`**: 정책의 `['primal','dual','primal-dual']`과
  numerical의 `['lfu','lru','fifo','proportionally-fair','min-potential-delay','max-min-fair','utility-driven']`은 별개.
- **plot_results2.py**의 하드코딩 절대경로, FIFO 기준곡선 파일명 불일치,
  max-min numerical 라인 주석 처리 등 — 실행 전 `status.md` §7 참조.
- `experiment1/4/5/6/10`에는 numpy 1.26에서 크래시하는 `np.int`/`np.float` 잔존
  (범위 밖 미수정) — 돌리려면 일괄 치환 필요.

---

## 9. 참고 문헌

- M. Dehghan et al., *"A Utility Optimization Approach to Network Cache Design,"*
  IEEE INFOCOM 2016 (arXiv:1601.06838v1) / IEEE-ACM Transactions on Networking, 2019.
- 저장소 루트 PDF는 arXiv v1 (INFOCOM판). 코드 주석의 "Eq.(15)/(16)"은 ToN판 번호이며,
  arXiv v1 기준으로는 각각 Eq.(8)/(12)입니다 (매핑은 `status.md` §0).
