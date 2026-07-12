# dehghan-cache 구현 검토 상태 문서 (status.md)

- **작성**: 2026-07-12, Claude Fable 5 코드 리뷰 세션 (worktree: `.claude/worktrees/dehghan-cache-review-d57fbb`, branch `claude/dehghan-cache-review-d57fbb`)
- **대상 독자**: 이후 버그 수정/기능 구현을 수행할 Claude Opus 4.8 (및 연구자 본인)
- **검토 범위**: 논문 전체 수식 ↔ `dehghan_cache/` 코드 전체 ↔ IcarusGym 환경 계약 ↔ experiment0 설정/콜백/numerical/플롯 ↔ 실제 저장된 실행 결과(npz)
- **한 줄 요약**: 핵심 수학(유틸리티 함수, dual TTL 공식, 고정점)은 논문과 정확히 일치하고 실측 결과도 이론값(평균 hit prob = B/N)에 수렴함. 단, λ 온라인 추정기(P0), primal 경로(P0) 등 아래 버그 목록은 수정 필요. "의도적 변형" 섹션의 항목들은 **버그가 아니므로 고치지 말 것**.

---

## 0. 이 문서를 읽는 Opus 4.8에게 — 최우선 주의사항

1. **논문 버전/수식 번호 주의**: 저장소의 PDF(`A Utility Optimization Approach to Network Cache Design.pdf`)는 **arXiv:1601.06838v1 (INFOCOM 2016판)**이다. 코드 주석은 **ToN 2019판** 수식 번호를 인용한다. 매핑: 코드의 "Eq. (15)" = arXiv Eq. (8) (reset dual TTL), 코드의 "Eq. (16)" = arXiv Eq. (12) (primal-dual hit/miss 업데이트). Eq. (1),(2),(9),(10)은 양쪽 동일. 이 문서의 수식 번호는 **arXiv v1 기준**.
2. **sys.path 함정**: 모든 `main*.py`가 `sys.path.insert(0, '/home/labry/git/dehghan-cache')`를 하드코딩한다. **git worktree에서 코드를 수정해도 main을 실행하면 메인 체크아웃의 `dehghan_cache` 패키지가 import된다.** 수정은 메인 체크아웃에서 하거나, 실행 전 sys.path가 어디를 가리키는지 반드시 확인할 것.
3. **인덱스 컨벤션(+1 더미)**: 콘텐츠 ID는 **1부터 시작**(Icarus 컨벤션). 정책 내부 배열은 크기 `n = N_CONTENTS + 1`이고 **index 0은 더미**(모두 0으로 초기화, `dehghan_cache_policy.py:145`). 루프는 항상 `range(1, self._n)`. 반면 `evaluation/numerical.py`는 **0-indexed 배열**(더미 없음)을 쓴다. 이 두 컨벤션이 공유 static method에서 충돌하는 지점이 있다(BUG-9b). 배열 크기/루프 범위를 바꾸는 수정을 할 때 반드시 양쪽 컨벤션을 확인할 것.
4. **`w = λ` 컨벤션**: FIFO/LRU/prop-fair/max-min 재현 실험은 전부 `W_PREPROCESS_TYPE='lambda-as-w'`로 콘텐츠 가중치 w_i에 도착률 λ_i를 대입한다(논문 Section VI, VIII의 요구사항). 환경이 주는 obs의 weight는 **상수 1.0**이라 그대로 쓰면 안 되는 값이다. 이 컨벤션을 깨면 FIFO/LRU 역설계가 무의미해진다.
5. **γ(LR_GAMMA)=1e-8은 매직넘버**: 현재 α 업데이트가 에피소드당 ~2000번 몰아서 실행되는 구조(BUG-4 참조)에 맞춰 튜닝된 값이다. 배치 구조를 바꾸면 **γ도 함께 재튜닝**해야 한다 (per-request로 바꿀 경우 시작점: 1e-8 × 2000 = 2e-5).
6. **IcarusGym 저장소(`/home/labry/git/IcarusGym`)는 별도 플랫폼 프로젝트**다. 다른 예제들도 의존하므로 관측공간 등 계약 변경은 이 저장소(dehghan-cache) 쪽 수정으로 해결이 안 될 때만, 신중히 할 것. 특히 obs Box가 `low=0`이라 음수 관측을 넣을 수 없다.

---

## 1. 프로젝트 컨텍스트

- **목적**: Dehghan et al., "A Utility Optimization Approach to Network Cache Design" (INFOCOM'16 / IEEE-ACM ToN'19)의 utility-driven TTL 캐싱을 **IcarusGym**(Icarus ICN 시뮬레이터의 Gymnasium/RLlib 포팅) 위에 RLlib `Policy`로 구현.
- **큰 그림**: IcarusGym 플랫폼에 고전/최적화 기반 캐시 알고리즘 3종(현재 Dehghan 포함)을 구현해서, ICN/캐시 연구에서 RL 정책과 고전 정책을 같은 환경·같은 지표로 비교하는 프레임워크를 **IEEE TNSM**에 제출 예정.
- **재현 대상 실험**: 논문의 hit probability vs. file index 곡선(arXiv Fig. 1 계열, ToN Fig. 5/7 계열) — 4개 정책: FIFO, LRU (역설계 유틸리티), proportionally fair (β=1), max-min fair (β=∞). Zipf(z=0.8), aggregate rate 1, N=10⁴, B=1000이 논문 스케일.

## 2. 저장소/실행 환경

### 2.1 세 개의 저장소
| 경로 | 역할 |
|---|---|
| `/home/labry/git/dehghan-cache` | 본 프로젝트 (Dehghan 정책 + 실험) |
| `/home/labry/git/IcarusGym` | 플랫폼: `icarusgym` 패키지 (env, TTL cache model, 전략). `sys.path.insert`로 로드 |
| `/home/labry/git/icarus` | 원본 Icarus 시뮬레이터 (`import icarus`가 여기로 해석됨; venv에 연결되어 있음) |

### 2.2 실행 방법 (검증됨)
```bash
cd /home/labry/git/dehghan-cache
.venv/bin/python experiments/experiment0/dehghan_fifo/main_zipf.py   # 결과 npz는 CWD에 저장됨
```
- venv: Python 3.11.13, **ray 2.8.1**, gymnasium 0.28.1, numpy **1.26.4**(→ `np.int` 사용 코드는 크래시함, BUG-9d), scipy 1.16.2, h5py 3.14.0, torch 2.8.0.
- config 파일(`config_*.py`)은 **이중 용도**: main이 상수로 읽고, 동시에 Icarus 시뮬레이터의 config(`EXPERIMENT_QUEUE`)로도 전달된다. 앞부분 상수와 뒷부분 `experiment[...]` 트리가 **서로 일관돼야** 한다 (예: `IS_RESET`이 agent 설정과 `experiment['cache_policy']['is_reset']` 양쪽에 들어감).

### 2.3 파일 지도 (dehghan-cache)
| 파일 | 역할 |
|---|---|
| `dehghan_cache/dehghan_cache_policy.py` | **핵심.** RLlib `Policy` 구현: dual/primal/primal-dual TTL 제어, α 학습, λ 추정, elastic B* |
| `dehghan_cache/dehghan_cache_agent.py` | RLlib `Algorithm` 래퍼 (`training_step` = sample→learn_on_batch), `DEFAULT_CONFIG`, `validate_config`(※ 호출 안 됨, BUG-4) |
| `dehghan_cache/utility_functions/` | `BetaFairnessUtilityFunction`(β-fair), `FifoUtilityFunction`, `LruUtilityFunction` — U, U′, U′⁻¹ |
| `dehghan_cache/cost_function.py` | elastic 저장 비용 C, C′ (linear/square/cubic/exp), 인자에 `max(0,x)` 적용 |
| `dehghan_cache/dummy_cache_policy.py` | passive 측정용 정책 (self-act LRU/FIFO/LFU 베이스라인 측정; 액션은 무시됨) |
| `dehghan_cache/evaluation/numerical.py` | 수치해(ground truth) 계산: α root-finding, closed-form hit prob |
| `dehghan_cache/evaluation/dehghan_cache_callbacks.py` | 콜백 베이스 (self._policy 바인딩) |
| `experiments/experiment0/` | **논문 Fig.5 재현 세트**: `dehghan_{fifo,lru,prop_fair,max_min_fair}/`, passive `fifo/`, `lru/`, `numerical/`, `plots/`, `experiment0_callbacks.py` |
| `experiments/experiment1~10/` | 파생 실험들 (experiment0과 같은 패턴) |
| 저장소 루트 `results_*.npz/png` | 실행 결과 아카이브 (§8 참조) |

## 3. IcarusGym 환경 계약 (검증 완료 — 이대로 믿고 코딩해도 됨)

관측/액션은 `TtlCache-v0` (= 별칭 `CachingDehghan-v0`), 구현체는 IcarusGym의 `icarusgym/models/cache/policies.py`의 `TtlCache` 캐시 정책 클래스(환경 클래스와 이름 같음, 주의).

### 3.1 관측 (shape (6,), float64로 평탄화, **요청(hit이든 miss든)마다 정확히 1회** 방출)
| idx | 값 | 의미 / 주의 |
|---|---|---|
| 0 | `env_time` | 에피소드-로컬 시각. 에피소드마다 ~0에서 재시작 |
| 1 | `content_id` | **1-based** (1..N) |
| 2 | `weight` | **상수** `default_weight=1.0` (`policies.py:148`). 환경은 per-content weight를 지원하지 않음 |
| 3 | `size` | 콘텐츠 크기 (현재 실험은 전부 1.0) |
| 4 | `remaining_ttl` | **hit: `expiration_time − now` ≥ 0. miss: 정확히 `0.0`** (`policies.py:217`). **절대 음수가 아님** — obs Box가 `low=0` (`envs/ttl_cache.py:59`). BUG-1의 근원 |
| 5 | `hit` | 1.0 / 0.0 |

### 3.2 액션 `(ttl: float, cache_size: int)`
- `ttl`은 per-content로 저장되고 **삽입 시점**에 `expiry = now + ttl`로 적용. miss면 같은 요청의 리턴 경로에서 즉시 삽입되므로 사실상 즉시 적용.
- **reset 모드**(`is_reset=True`): hit 시 새 ttl로 expiry 재연장(`policies.py:256-263`). **non-reset**: hit은 expiry 불변(다음 재삽입 때 새 ttl 적용).
- `cache_size`는 매 get마다 `set_cache_size(int(size × (1 + epsilon_b)))` 적용(`policies.py:243`). `epsilon_b=0.2`는 config의 `experiment['cache_policy']['epsilon_b']` — **논문 Section IV-C의 B(1+ε) 프로비저닝 구현**.
- **용량 제한 있음**: 초과 시 min-remaining-TTL 항목 축출 또는 (새 항목이 더 일찍 만료되면) 삽입 거부 (`policies.py:312-326`). 순수 무한 TTL 캐시가 아님 → 소규모 B에서는 numerical과 오차 발생 요인.
- 보상 = hit(1/0). 정책은 사용 안 함. `get_info()`에 `cache_size`, `cache_used`, hit/miss 카운트 있음(관측에는 없음).
- 토폴로지: PATH(노드 3, 캐시 있는 라우터 1개) → 요청당 관측 1개 보장.

### 3.3 RLlib 흐름 (ray 2.8.1)
- `compute_actions`는 **매 요청(step)마다 obs 배치 크기 1로 호출**됨 → TTL/모델 상태는 per-request로 갱신.
- `main_zipf.py`가 `rollout_fragment_length = WORKLOAD_N_MEASURED`(=N×20), `batch_mode='complete_episodes'`로 설정 → `training_step()`의 `learn_on_batch`(= α 업데이트)는 **에피소드가 끝난 뒤 한꺼번에** 호출됨. 배치 루프 동안 `_hs`가 변하지 않으므로 α는 동일 그래디언트를 ~2000번 반복 적용받는 것과 같음. (§5 BUG-4, §6 D6 참조)
- 정책 내부 상태(`_ts`, `_alpha`, `_taus` 등)는 **에피소드를 넘어 유지**(계속 학습). `_update_arrival_stats`의 `env_time < _prev_env_time` 감지로 에피소드 경계에서 `_last_arrival_times`만 리셋.

## 4. 논문 ↔ 코드 매핑 (수식 단위 검증 완료 — "고치지 말 것" 목록)

| 논문 (arXiv v1) | 코드 | 상태 |
|---|---|---|
| Eq.(1) non-reset `h=1−1/(1+λt)` | `_compute_h` else 분기 (`dehghan_cache_policy.py:654`) | ✅ 일치 |
| Eq.(2) reset `h=1−e^{−λt}` | `_compute_h` if 분기 (`:652`) | ✅ 일치 |
| Eq.(5) `h=U′⁻¹(α)` (크기 일반화: `U′(h)=αs`) | `compute_u_prime_inverse(i, alpha*s)` (`:566`) | ✅ 일관된 일반화 |
| Eq.(7) non-reset dual TTL | `:586` `t=−1/λ·(1−1/(1−h))` | ✅ 일치 |
| Eq.(8) reset dual TTL (=코드 주석 "Eq.15") | `:583` `t=−1/λ·log(1−h)` | ✅ 일치 |
| Eq.(9) soft 목적식 | primal 경로 + `cost_function.py` | ⚠️ BUG-2 |
| Eq.(10) `B*=Σs·U′⁻¹(s·C′(B*−B))` | `_compute_b_star` 고정점 (`:712-717`) | ✅ 일치 (β=0 특수분기는 BUG-8) |
| Eq.(11) dual α 업데이트 `α←max{0,α+γ(B_curr−B)}` | `_learn_one_step` (`:639`) | ✅ 단 B_curr 대신 모델 기대점유 b_c=Σs·h 사용 (D1) |
| Sec.VII-B primal `t←max{0,t+k[U′(h)−C′(B_curr−B)]}` | `_compute_action_primal` (`:546`) | ❌ BUG-2 (penalty 인자) |
| Eq.(12),(13) primal-dual hit/miss 업데이트 | `_compute_action_primal_dual` (`:608-614`) | ✅ 평형 동일한 δ 변형 (D2) |
| Sec.VII-D λ̂ (X̂=t−r) | `_update_arrival_stats` (`:745`) | ❌ BUG-1 (환경 계약 불일치) |
| Table I β-fair: U′=w/h^β, U′⁻¹=(w/u′)^{1/β} | `BetaFairnessUtilityFunction` | ✅ β=0 water-filling(LFU), β=1, β=2, β=∞(h=B/N) 모두 일치 |
| Sec.VI-A FIFO: U=λs(log h−h), U′=λs(1/h−1) | `FifoUtilityFunction` | ✅ (w=λ 필요) |
| Sec.VI-B LRU: U=λs·li(1−h), U′=−λs/log(1−h) | `LruUtilityFunction` (li는 scipy quad) | ✅ (w=λ 필요) |
| Sec.IV-C B(1+ε) 프로비저닝 | IcarusGym `epsilon_b=0.2` | ✅ 구현됨 |
| Sec.VIII 설정 (Zipf z=0.8, aggregate rate 1, N=10⁴, B=10³) | config + `zipf` λ 정규화(Σλ=1) (`:130-131`) | ✅ 정규화가 workload rate=1과 일치 |
| Panigrahy hit-rate 모드: `r=λh`, dual `r=U′⁻¹(αs/λ)` | `_compute_action_dual` (`:568-573`) | ✅ dual은 맞음, primal은 BUG-3 |

**실증 근거**: 저장소 루트의 실행 결과(N=10⁴, B=10³ 스케일)에서 per-content 평균 hit ratio = 0.0987(fifo) / 0.0999(lru) / 0.0996(prop) / 0.0944(max-min) ≈ **B/N = 0.1** — dual 제약 Σh=B가 실제로 충족됨.

---

## 5. 버그 목록 (우선순위순, 수정 방법 포함)

### 🔴 BUG-1 (P0): λ 온라인 추정기가 환경 관측과 계약 불일치 — 논문 Sec.VII-D 주장에 직결
- ✅ **FIXED** (2026-07-12, `9049687`, branch `fix/dehghan-p0-bugs`). timestamp(`_last_arrival_times`) 기반으로 교체, 초기/에피소드 리셋 `-1.0`, 첫 표본 스킵. 세 estimate_type 유지. 테스트: `tests/test_lambda_estimator.py` (total-average τ̂→1/λ 수렴, 첫표본 스킵, miss 비오염, 에피소드 리셋). 통합 A/B는 §11 참조.
- **위치**: `dehghan_cache/dehghan_cache_policy.py:745` (`_update_arrival_stats`, `arrival_stats_type='inter-arrival-time'` 분기)
- **현재 코드**: `tau = self._ts[i] - r if r >= 0 else -r`
- **문제**:
  1. 코드는 miss 시 `r`(obs[4])이 음수라고 가정하지만, **환경은 miss 시 항상 `0.0`을 준다** (§3.1). → `else -r` 분기는 죽은 코드이고, miss마다 `tau = t_i − 0 = 현재 TTL 값`이라는 무의미한 표본이 들어감 → 비인기 콘텐츠 λ 과대추정 → TTL 과대설정 → α가 왜곡 보상.
  2. non-reset 모드에서는 hit이라도 `t−r` = "삽입(마지막 miss) 이후 경과시간"이지 "마지막 요청 이후 경과시간"이 아님. 논문의 unbiased 추정기 X̂=t−r은 reset TTL + 마지막-요청 기준에서만 성립.
- **현재 영향 범위**: 체크인된 실험들은 전부 `ARRIVAL_STATS_TYPE='zipf'`(oracle λ)라 **기존 결과는 오염되지 않음**. 그러나 "online/model-free λ estimation" 주장을 논문에 쓰려면 필수 수정.
- **권장 수정** (정책 쪽에서 해결; 환경 변경 금지 — obs Box low=0이고 다른 예제도 사용):
  이미 매 요청마다 갱신되는 `self._last_arrival_times[i]`(`:764`)를 사용해 timestamp 기반으로 교체. reset-hit 케이스에서 `env_time − last_arrival == t−r`과 수학적으로 동일하고, miss/non-reset까지 자연스럽게 커버함 (`DummyCachePolicy._update_arrival_rate`(`dummy_cache_policy.py:237`)가 이미 이 방식).
  ```python
  # __init__ 및 에피소드 리셋 시: 미관측 표시를 위해 -1로 초기화
  self._last_arrival_times = np.full(self._n, -1.0)
  ...
  # _update_arrival_stats 의 'inter-arrival-time' 분기:
  last = self._last_arrival_times[i]
  if last >= 0.:                       # 두 번째 관측부터 유효 표본
      tau = env_time - last
      self._arrival_nums[i] += 1
      self._tau_sums[i] += tau
      # 이하 moving-average / total-average / unbiased-sampling(=한 표본) 갱신은 기존 그대로
  ```
- **주의**:
  - 에피소드 경계 리셋(`:741-743`)에서 `-1.0`으로 리셋하도록 함께 수정 (에피소드 첫 표본 `env_time−0` 편향 방지).
  - `_estimate_lambda`는 표본 없는 콘텐츠에 `1/ε`(거대값)을 반환함 — 초기 TTL 폭주 방지를 위해 λ̂ 상한(예: aggregate rate)이나 `_taus` 초기값 prior를 고려할 것 (선택).
  - `'unbiased-sampling'` 모드(τ=마지막 한 표본)는 timestamp 기반으로도 그대로 유지 — 논문 Sec.VII-D의 one-sample 추정기와 의미 동일.
- **완료 기준(DoD)**: `dehghan_fifo`를 `ARRIVAL_STATS_TYPE='inter-arrival-time'` + `total-average`로 돌렸을 때 hit prob 곡선이 `'zipf'`(oracle) 결과와 노이즈 수준에서 일치. (논문 Fig.2의 관찰대로 prop-fair는 약간의 편향 허용, max-min/FIFO/LRU는 잘 맞아야 함 — 1/λ만 필요한 정책이므로.)

### 🔴 BUG-2 (P0): primal 경로의 penalty 인자가 논문과 다름 + dead code
- ✅ **FIXED** (2026-07-12, `d47d0b0`). 원식 `c_prime = _compute_c_prime(b_c - _b)` 복원, 미사용 b_star 변형 제거, linear 비용 퇴화 주석 추가. (primal 통합 DoD는 elastic/square 실험 필요 — §10 미해결.)
- **위치**: `dehghan_cache_policy.py:538-546` (`_compute_action_primal`)
- **현재 코드**:
  ```python
  b_c = np.sum(self._ss * self._hs)          # 계산만 하고 사용 안 함 (dead)
  # c_prime = self._compute_c_prime(b_c - self._b)     # ← 논문에 맞는 원래 코드 (주석처리됨)
  c_prime = self._compute_c_prime(self._b_star - self._b)   # ← 현재
  new_ttl = t + k * (u_prime - s * c_prime)
  ```
- **문제**: 논문 Sec.VII-B는 `C′(B_curr − B)` (현재 점유 기반 피드백). 현재 코드는 `C′(B* − B)`를 쓰는데:
  - `is_elastic_b=False`면 `b_star ≡ b` → `C′(0)` 상수 → **점유량 피드백이 완전히 사라져** hard-constraint primal이 성립하지 않음.
  - elastic이면 "B*를 Eq.(10)으로 정확히 풀고 TTL이 그 목표를 따라가는" model-based 변형이 되는데, 실제 시스템 상태로부터의 보정이 없음.
- **권장 수정**: 주석처리된 원래 식 복원 — `c_prime = self._compute_c_prime(b_c - self._b)`. (b_c는 이미 위에서 계산됨. D1과 동일하게 모델 기대점유를 B_curr 프록시로 쓰는 것.)
- **주의**:
  - `cost_function.compute_c_prime`은 인자에 `max(0,x)`를 적용하므로 b_c<B면 C′(0) — linear면 상수 `c_coeff`, square/cubic이면 0. **linear 비용은 primal에서 퇴화**(평형이 `U′(h)=s·c_coeff`로 점유량 무관): primal 실험은 square/cubic/exp 비용으로 할 것. 이는 논문도 C(·) convex 가정이므로 자연스러움.
  - 현재 결과 아카이브는 dual/primal-dual 위주라 이 수정으로 기존 npz가 무효화되지 않음.
- **DoD**: `alg_type='primal'` + `c_type='square'` 실험에서 Σs·h가 B 근방에 수렴하고 hit prob 곡선이 dual 결과와 일치.

### 🔴 BUG-3 (P0, 한 줄): hit rate 정의 불일치
- ✅ **FIXED** (2026-07-12, `010d184`). `self._rs[i] = _estimate_lambda(i) * _hs[i]` (dual 경로와 일치). 실제 위치는 코드 드리프트로 `:552`.
- **위치**: `dehghan_cache_policy.py:550` (`_compute_action_primal`)
- **현재**: `self._rs[i] = self._hs[i] / self._estimate_lambda(i)` → **잘못됨** (h/λ는 시간 단위)
- **수정**: `self._rs[i] = self._hs[i] * self._estimate_lambda(i)` — hit rate 정의 r=λh. dual 경로 `:568`(`r = lambda_ * h`)와 일치시켜야 함.
- **영향**: `utility_input='hit-rate'`(Panigrahy 모드) + primal 조합에서만 실질 영향. hit-probability 모드에서는 로깅 값만 틀림.

### 🟠 BUG-4 (P1): `validate_config`가 어디서도 호출되지 않음
- ✅ **FIXED** (2026-07-12, `0e59192`). 검증·페어링 로직을 `validate_policy_config()`로 추출해 `DehghanCachePolicy.__init__` 시작부에서 호출. batch 강제(rollout_fragment_length/train_batch_size=1)는 agent의 `validate_config`에 그대로 유지(D6). 테스트: `tests/test_config_validation.py`.
- **위치**: `dehghan_cache_agent.py:107-150` (정의만 존재; `grep -rn validate_config` → 정의 2곳뿐, 호출 0곳)
- **영향**:
  1. 안전장치 미작동: `utility_type='fifo'`↔`is_reset=False`, `'lru'`↔`is_reset=True` 강제 페어링(`:145-150`), enum 오타 방어 등이 전부 실행 안 됨. 잘못된 config 조합이 조용히 통과.
  2. `rollout_fragment_length=1`/`train_batch_size=1` 강제도 실행 안 됨 → `main_zipf.py:93-94`의 에피소드 단위 배치 설정이 유효 → α 업데이트가 에피소드당 1회(동일 그래디언트 ~2000회 반복) 구조가 됨.
- **권장 수정**: 검증 로직을 `DehghanCachePolicy.__init__` 시작부에서 호출하도록 이동/복제 (Policy는 plain dict config를 받으므로 단일 관문으로 적합). **단, batch 설정 강제 부분은 옮기지 말 것** — 아래 주의 참조.
- **⚠️ 매우 중요한 주의**: 현재 성공한 결과들(§8)은 "에피소드 단위 α 배치 업데이트 + γ=1e-8" 조합으로 만들어졌다. 논문 원형(per-request α 업데이트)으로 바꾸려면:
  - `rollout_fragment_length=1`, `train_batch_size=1`, `batch_mode='truncate_episodes'`로 설정하고,
  - **γ를 ~2000배 키워서 재튜닝**(시작점 2e-5),
  - 기존 npz와의 비교가 무효화됨을 인지할 것.
  이는 선택 사항이지 버그 수정이 아님 (§6 D6). 기본 동작을 바꾸지 말고, 바꾼다면 별도 config 플래그로.

### 🟠 BUG-5 (P1): 체크포인트 저장/복원 왕복 불가
- ✅ **FIXED** (2026-07-12, `2395190`). (1) `deghghan`→`dehghan` 오타 5곳, (2) `export_model`에 `b_star` 저장 추가, (3) `export_checkpoint`의 numpy 배열 `np.asarray(...).tolist()`. 테스트: `tests/test_checkpoint.py` (h5 왕복 get_weights 동등성 + JSON 직렬화, 3개 arrival type).
- **위치**: `dehghan_cache_policy.py:277-319` (`export_model`), `:369-418` (`import_model_from_h5`), `:321-367` (`export_checkpoint`)
- **문제 3가지**:
  1. `import_model_from_h5`의 `:393-397` 5개 키가 `'/deghghan_cache_policy'` **오타** (dehghan → deghghan) → KeyError.
  2. `export_model`은 `b_star` 데이터셋을 **저장하지 않는데** import는 `f['/dehghan_cache_policy/b_star']`(`:384`)를 읽음 → 오타 수정 후에도 KeyError. export에 `f['/dehghan_cache_policy/b_star'] = self._b_star` 추가 필요.
  3. `export_checkpoint`(JSON)는 `:358, 360, 362, 364-365`에서 **numpy 배열을 dict에 그대로** 넣고 `json.dump` → `TypeError: Object of type ndarray is not JSON serializable`. `arrival_stats_type`이 무엇이든 최소 한 분기는 항상 타므로 사실상 항상 실패. `.tolist()` 변환 필요.
- **DoD**: export → 새 정책 객체에 import → `get_weights()` 동등성 확인하는 단위 테스트.

### 🟠 BUG-7 (P1): β=∞(max-min)의 utility 값이 NaN — 실측 확인됨
- ✅ **FIXED** (2026-07-12, `23174f9`, 옵션 a). `compute_u_`에 `isinf(beta)` 분기(0.0 반환 + 경고), 콜백은 `min_hit_ratio = min_i h_i`(req>1 콘텐츠) 저장. 스모크 npz에서 `total_utility` 유한 확인.
- **위치**: `utility_functions/beta_fairness_utility_function.py:69-76` (`compute_u_`)
- **증상**: β=inf가 `beta > 1` 분기로 떨어져 `ε^{β−1}=0`, `(x+ε)^{1−β}=0 또는 inf` → **NaN**. 실제로 `results_dehghan_max_min_fair_fig_5_zipf_20260425_5100_5000_primal_dual.npz`의 `total_utility=nan`.
- **수정 옵션** (결정 필요, 하나 선택해 문서화):
  - (a) 콜백에서 max-min은 `total_utility` 대신 **`min_i h_i`**를 지표로 저장 (논문의 max-min 목적에 부합, 권장).
  - (b) `compute_u_`에 `beta == np.inf` 분기 추가: 대리 유틸리티 `w·log(x+ε)` (논문 Sec.VIII이 max-min을 unweighted log-utility로 구현한 것과 동일 논리).
- **참고**: hit prob 계산에는 영향 없음 (β=∞의 `compute_u_prime_inverse_`는 이미 별도 분기로 올바름: `min(1, b/(s·(n−1)))`, 정책 컨벤션에서 n−1=N ✓).

### 🟡 BUG-6 (P2, latent): `compute_actions`가 배치의 첫 액션만 반환
- **위치**: `dehghan_cache_policy.py:204-216`
- **현상**: obs 배치 전체를 순회하며 내부 상태는 다 갱신하지만 반환은 `ttl_values[0]`, `cache_size_values[0]`만. 현재는 per-step 호출(배치=1)이라 무해하나, 벡터화 env나 배치 추론 도입 시 조용히 틀림.
- **수정 시**: Tuple action space의 각 Box shape(IcarusGym `envs/ttl_cache.py:81-82`)에 맞춰 (B,·)로 쌓아 반환. 우선순위 낮음 — 주석으로 제약을 명시해두는 것만으로도 충분.

### 🟡 BUG-8 (P2): `_compute_b_star`의 β=0 + 비선형 비용 분기 오류
- **위치**: `dehghan_cache_policy.py:689-709`
- **문제**:
  1. `:694` `for i__ in zip(is_ordered_)` — 1-튜플로 순회 (numpy 튜플 인덱싱 덕에 우연히 동작). → `for i__ in is_ordered_`.
  2. `:699-700` 부분 채움 기준이 `self._b`인데 후보 크기 `b_star_`여야 함: `elif sum_s < b_star_: sum_u += self._ws[i__] * (b_star_ - sum_s) / s`.
  3. `:687` `b_max = float(n-1)` — 단위 크기 가정(캐시 최대 = 콘텐츠 수). 크기 이질화 시 Σs로 바꿔야 함.
- **영향 범위**: `is_elastic_b=True` + `beta==0` + 비선형 비용에서만. 현재 실험 미사용 경로.

### 🟡 BUG-9 (P2): 자잘한 것들
- **(a)** ✅ **FIXED** (2026-07-12, `93d0c76`). `evaluation/numerical.py:116`: `1. - math.exp(-ws[i] * t_c + epsilon)` — ε이 지수 안에 잘못 들어감. `-ws[i] * t_c`로. (영향 ~1e-9, 코스메틱)
- **(b) 인덱스 컨벤션 충돌(함정)**: `BetaFairnessUtilityFunction.compute_u_prime_inverse_`의 β=0 water-filling(`beta_fairness_utility_function.py:116`)은 `range(1, n)`으로 **index 0을 건너뜀** (정책의 더미-0 컨벤션). `numerical.py`가 0-indexed 배열로 이걸 호출하면 **최다 인기 콘텐츠(index 0)가 water-filling에서 제외**됨. 현재 체크인된 스크립트는 β=0 수치해에 `alg_type='lfu'` 분기(0-indexed로 올바름)를 쓰므로 미발현. β=∞ 분기의 `n-1`도 정책 컨벤션(n=N+1)에선 정확, numerical(n=N)에선 1 부족(N=10⁴에서 0.01% — 무시 가능). **수정하려면**: static method에 `index_base` 파라미터를 추가하거나 정책/numerical 중 한쪽 컨벤션으로 통일. 건드릴 때 두 호출처(`dehghan_cache_policy.py`, `numerical.py`) 모두 확인 필수.
- **(c)** `numerical.py`의 min-potential-delay(β=2) closed form `√w·B/(s·Σ√w)`(`:125`)와 max-min `B/(s·n)`(`:127`)은 **s=1 가정**에서만 정확 (s≠1이면 각각 `√(w/s)·B/Σ√(w·s)`, `B/Σs`가 맞음). 현재 s=1이라 무영향 — 크기 이질화 실험 전에 수정.
- **(d)** ✅ **ALREADY FIXED / N/A** (2026-07-12, 코드 기준 재확인). `experiments/experiment0/numerical/compute_alphas.py`는 현 브랜치 베이스(`196a66d`)에서 이미 `dtype=np.int32`(line 16, numpy 1.26 안전). `np.int`(제거된 별칭)는 9481d2d→196a66d 워킹트리 커밋에서 이미 교체됨 → 별도 수정 불필요. ⚠️ 단, **experiment1/4/5/6/10**에는 아직 `np.int`/`np.float`가 다수 남아 numpy 1.26에서 crash함 (범위 밖이라 미수정; §7에 별도 기록).
- **(e)** `dummy_cache_policy.py:211-219`의 `'unbiased-sampling'` λ̂: `1/max(mean−var/mean, ε)` — Poisson 도착(지수 분포, var=mean²)에서 분모→0 → λ̂→1/ε 폭주. **DummyCachePolicy에서 이 모드 사용 금지** (passive 베이스라인 config가 이 모드를 쓰지 않는지 확인) 또는 추정식 제거.
- **(f)** `dehghan_cache_policy.py`의 `'arrival-rate'` 모드 `_total_experience_duration`(`:756`)은 `_prev_env_time`이 learn_on_batch에서만 갱신되는 것에 의존 — 현재 에피소드-배치 구조에서는 rollout 중 stale 값으로 과대 누적됨. `'arrival-rate'` 모드를 실제로 쓸 거면 `_update_arrival_stats` 내부에서 시간 누적을 자체 관리하도록 수정. (현재 실험 미사용 모드)

---

## 6. 의도적/수용 가능한 변형 — **버그 아님. "고치지" 말고 논문에 문서화할 것**

- **D1. α 업데이트의 B_curr → b_c=Σs·h (모델 기대 점유)** (`:636-639`): 관측에 실제 점유량이 없어서 채택된 mean-field 프록시. 평형점 동일, 분산↓. λ̂가 정확할 때 결정론적 dual ascent와 동치. *TNSM 개선 옵션*: IcarusGym obs에 `cache_used` 추가(이미 `get_info()`에 존재)하면 논문 원형도 지원 가능 — 단 obs shape 변경은 파급이 크므로 별도 작업으로.
- **D2. primal-dual의 δ 선택** (`:604-614`): 논문 Eq.(13)은 δ_m=λᵢ, δ_h=α−λᵢ. 코드는 δ_m=h\*=U′⁻¹(αs), δ_h=1−h\* (정규화 변형, step 크기 상수 1). 평형 h\*=δ_m/(δ_m+δ_h)는 동일하고 논문 프레임워크(Eq.12: "δ는 원하는 hit prob을 달성하도록 자유 선택")가 허용. E[Δt per request] = h\*−h로 깔끔한 stochastic approximation. **Eq.(13)으로 "교정"하지 말 것** — 바꾸면 수렴 속도·분산 특성이 달라지고 기존 결과와 어긋남.
- **D3. max-min(β=∞)을 h\*=B/N 직접 지정으로 구현** (`beta_fairness_utility_function.py:128-129`): 논문 Sec.VIII은 log-utility+α 학습으로 구현했지만 코드는 Table I의 h=B/N을 직접 사용(α 무관). dual에서는 λ̂(1/λ)만 필요, primal-dual에서는 λ·α 둘 다 불필요 — 논문 Sec.VII-C의 "max-min은 λ 지식 없이 가능" 성질도 유지됨. 유효한 구현.
- **D4. TTL 하한 `max(0.1, ·)`** (여러 곳): 논문은 `max{0, ·}`. 0.1 하한은 tail 콘텐츠에 h ≥ 1−e^{−0.1λᵢ}의 인위적 바닥을 만듦 — 현재 스케일(λᵢ≤1)에서 무시 가능하나 각주감.
- **D5. 콘텐츠 크기 s_i 일반화**: 논문은 unit-size, 코드는 KKT를 `U′(h)=αs`로 일관 확장. FIFO/LRU 유틸리티에도 s 곱해짐. 올바른 일반화 (단 BUG-9c의 closed-form들과 D3의 B/(s·N)은 s=1 전제).
- **D6. 2-timescale α 업데이트** (BUG-4의 결과): TTL은 per-request, α는 에피소드당 1회(×2000 반복) — γ=1e-8과 세트. 결정론적 배치 dual ascent에 가깝고 실측 수렴 확인됨. 논문 원형과 다름을 서술만 할 것.
- **D7. β>1 utility 값의 ε^{β−1} 스케일링** (`beta_fairness_utility_function.py:74`): U와 U′가 상수배 어긋나 보이지만, 논문 각주 2("aU+b는 동일한 hit prob을 줌")로 정당화되는 affine 변환. hit prob에 무영향. **주의**: 절대 utility 값을 다른 ε 설정의 결과와 비교하지 말 것.
- **D8. `epsilon_b=0.2` (환경)**: 논문 Sec.IV-C의 B(1+ε). B=1000이면 위반확률 무시 가능(Chernoff), **B=10 (dev config)에서는 경계가 무의미해 용량 축출이 잦음** → 소규모 실험이 numerical과 tail에서 어긋나는 주원인. 논문 그림은 반드시 대규모(N=10⁴, B=10³)로.

## 7. 실험/재현성 위생 (제출 전 정리 필요)

1. **스케일 불일치 (현재 체크인 상태)**: 실험 config들은 `N_CONTENTS=100, B=10`(개발용 축소)인데 `experiments/experiment0/numerical/compute_hit_probs.py`는 fifo/prop/max-min을 n=10⁴, B=10³으로 계산. **루트의 좋은 npz들은 과거 N=10⁴ 실행의 산물**이고, 지금 config로 다시 돌리면 plot이 서로 다른 조건의 곡선을 겹치게 됨. → config에서 (N, B, z)를 읽어 α 계산→시뮬→플롯을 한 번에 잇는 스크립트로 정리 권장.
2. **하드코딩 α들** (`compute_hit_probs.py`): fifo 6.058e-4 (n=10⁴,B=10³,z=0.8), prop-fair 1.000e-3 (=Σw/B, 정규화 w — 해석적으로 정확), **lru 6.79e-4는 (n=100, B=10, z=0.01)에서 계산된 값** — 다른 것들과 조건이 다름. 재계산 필요.
3. **측정 시작점**: `EPISODE_MEASUREMENT_BEGIN=1`인데 α는 수십 에피소드에 걸쳐 수렴 → 초기 transient가 누적 통계에 포함됨. 콜백 카운트는 에피소드 간 리셋 없이 누적되고 매 에피소드 끝에 npz 덮어씀(`experiment0_callbacks.py:226`). 수렴 후 측정 시작(예: 총 에피소드의 후반 50%)으로 바꾸면 tail 분산이 줄어듦.
4. **npz 스키마** (콜백 산출물): `is_`, `hit_probs`(=per-content 누적 hit ratio), `hit_probs_utility`, `request_counts`, `hit_counts`, `mean_cache_hit_ratio`(콘텐츠 평균 — B/N 근처여야 정상), `total_utility`. numerical 산출물: `is_`, `hit_probs`(고전 정책 closed-form), `hit_probs_utility`(utility-driven).
5. **파일명 규칙**: 루트의 `*_1500_1300_*`, `*_5100_5000_*` 등은 임시 런 태그 — 컨벤션 정립 필요. 날짜 태그가 `2026xxxx` 형식으로 섞여 있음.
6. **환경 obs weight=1.0 고정**: per-content 이질 가중치 실험은 현재 플랫폼에서 불가(모두 `lambda-as-w`로 우회 중). TNSM에서 "가중 유틸리티" 주장을 하려면 IcarusGym workload/strategy에 per-content weight 전달 경로 추가 필요 (플랫폼 확장 아이템).

## 8. 현재 결과 아카이브 스냅샷 (루트 npz, 신뢰 가능)

| 파일 | 조건 | 평균 hit ratio | 비고 |
|---|---|---|---|
| `results_dehghan_fifo_fig_5_zipf.npz` | N=10⁴, dual, fifo-utility | 0.0987 | ✅ ≈B/N |
| `results_dehghan_lru_fig_5_zipf.npz` | N=10⁴, dual, lru-utility | 0.0999 | ✅ |
| `results_dehghan_prop_fair_fig_5_zipf.npz` | N=10⁴, dual, β=1 | 0.0996 | ✅ |
| `results_dehghan_max_min_fair_..._primal_dual.npz` | N=10⁴, primal-dual, β=∞ | 0.0944 | ✅ (약간 낮음 — 수렴/축출 영향), `total_utility=nan` (BUG-7) |
| `results_numerical_{fifo,lru,prop_fair,max_min_fair}_fig_5*.npz` | n=10⁴ (lru만 재확인 필요, §7-2) | — | ground truth |

## 9. 작업 지침 요약 (Opus 4.8 체크리스트)

**작업 순서 권장**: ① BUG-3/5/7/9d (안전·국소적) → ② BUG-1 (λ 추정기, +단위테스트) → ③ BUG-2 (primal) → ④ BUG-4 (검증 로직 이동; batch 강제는 옮기지 말 것) → ⑤ §7 재현성 파이프라인 → ⑥ TNSM 확장(occupancy obs 옵션화, per-content weight, RL(PPO) 베이스라인 데모).

**하지 말 것**:
- IcarusGym obs 의미/shape 변경 (BUG-1은 정책 쪽에서 해결)
- `lambda-as-w` 컨벤션 제거, zipf λ 정규화(Σ=1) 변경
- 더미 index 0 컨벤션 제거 (모든 `range(1, n)` 루프와 콜백이 의존)
- validate_config의 batch=1 강제를 부활시키면서 γ 그대로 두기 (D6/BUG-4 주의 참조)
- primal-dual δ를 Eq.(13)으로 "교정" (D2)
- β>1 utility 절대값을 ε 설정이 다른 결과와 비교 (D7)

**수정 후 검증 루틴**:
1. 단위 수준: 각 utility 클래스에서 `U′(U′⁻¹(y)) ≈ y` (y 그리드), dual TTL 공식 ↔ `_compute_h` 역함수 왕복 일치, `compute_alpha`로 구한 α에서 `Σ s·U′⁻¹(αs) ≈ B`.
2. 통합(소규모 스모크): `.venv/bin/python experiments/experiment0/dehghan_fifo/main_zipf.py` (N=100, ~수 분) → 생성된 npz의 `mean_cache_hit_ratio` ≈ 0.1(±소규모 축출 오차) 확인.
3. 회귀(논문 그림): N=10⁴/B=10³ config로 4개 정책 재실행 → numerical 곡선과 log-log에서 겹치는지, §8 스냅샷과 유사한지.
4. BUG-1 검증: 같은 실험을 `zipf` vs `inter-arrival-time`으로 두 번 돌려 곡선 비교 (§5 BUG-1 DoD).

## 10. 미해결 질문 (사용자와 논의 필요)

- primal 알고리즘을 논문 그림에 포함할 것인지 (BUG-2 수정 후 elastic/soft-constraint 실험 설계 필요 — 논문 Fig.3/4 계열 재현?).
- max-min 지표를 min hᵢ로 바꿀지, log-utility 대리값으로 갈지 (BUG-7).
- α 업데이트를 논문 원형(per-request)으로 바꾸는 옵션을 만들지, 현행 에피소드-배치(D6)를 기본으로 유지하며 서술만 할지.
- TNSM용 세 번째 비교축: "3개의 cache 알고리즘"의 최종 목록 확정 (현재 이 저장소에는 Dehghan 계열 + passive LRU/FIFO/LFU 베이스라인이 있음).

---

## 11. P0/P1 수정 세션 요약 (2026-07-12, branch `fix/dehghan-p0-bugs`, base `196a66d`)

> ⚠️ 이 브랜치는 `master`가 아니라 **`run` tip(`196a66d`)에서 분기**했다. `master`는 코드가 없는 상태(README만, run보다 226커밋 뒤)라 "master에서 분기"가 불가능했음. status.md·대상 코드·결과 npz는 전부 `run`에만 존재.

### 11.1 커밋 (버그당 1커밋)
| 커밋 | 내용 |
|---|---|
| `e352e42` | Step 0: sys.path/config_path 하드코딩 → `__file__` 기반 (experiment0 main*.py 14개 + numerical 2개; IcarusGym 경로는 유지) |
| `010d184` | BUG-3: primal hit rate `r = λ·h` |
| `2395190` | BUG-5: checkpoint 왕복 (오타·b_star·tolist) |
| `23174f9` | BUG-7: max-min NaN 방어 + `min_hit_ratio` 저장 (옵션 a) |
| `93d0c76` | BUG-9a: numerical.py exp 인자 `+epsilon` 제거 |
| `9049687` | BUG-1: timestamp 기반 λ 추정기 |
| `d47d0b0` | BUG-2: primal penalty `C′(b_c − b)` 복원 |
| `0e59192` | BUG-4: `validate_policy_config`를 `Policy.__init__`에서 호출 (batch 강제는 agent에 유지) |
| `10d0652` | pytest 단위 테스트 20개 (`tests/`) + `requirements-dev.txt` |
- BUG-9d: 코드가 이미 `np.int32`(안전) → 수정 불필요(§5 참조).

### 11.2 검증 결과
- **단위 테스트**: `.venv/bin/python -m pytest tests/` → **20 passed** (utility 왕복, checkpoint 왕복, BUG-1 τ̂ 수렴, BUG-4 검증).
- **스모크(통합)**: dehghan_fifo, N=100, dual, γ=1e-8 → npz `mean_cache_hit_ratio ≈ 0.098–0.102` (**≈ B/N=0.1**), `total_utility` 유한(NaN 해소), `min_hit_ratio` 필드 생성 확인. (CWD=저장소 밖에서 실행 → Step 0 경로 수정도 end-to-end 검증됨.)
- **BUG-1 A/B** (dehghan_fifo, N=100, 25 에피소드, 동일 γ): `zipf`(oracle)=0.1018 vs `inter-arrival-time`+`total-average`=0.0982 → **|mean 차| = 0.0036 < 0.01 (DoD 충족)**. per-content 곡선 Pearson corr=0.82 (소규모/단기라 tail 노이즈 있음; 대규모에서 개선 기대).
- 스모크는 커밋된 config를 건드리지 않기 위해 환경변수로 파라미터화한 임시 사본으로 실행했고, 검증 후 삭제함. 기존 결과 npz/png는 미변경.

### 11.3 전체 회귀(N=10⁴) — 이번 범위 밖, 커맨드만 기록 (장시간)
현재 `experiments/experiment0/*/config_fig_5*.py`는 `N_CONTENTS=10000, NUM_EPISODES=600, WORKLOAD_N_MEASURED=N*50`로 되어 있음(status.md 초안의 N=100에서 드리프트). 논문 그림 재현은 그대로:
```bash
cd /home/labry/git/dehghan-cache
for d in dehghan_fifo dehghan_lru dehghan_prop_fair dehghan_max_min_fair; do
  .venv/bin/python experiments/experiment0/$d/main_zipf.py   # (prop_fair는 main_fig_5_zipf.py)
done
.venv/bin/python experiments/experiment0/numerical/compute_alphas.py
.venv/bin/python experiments/experiment0/numerical/compute_hit_probs.py
.venv/bin/python experiments/experiment0/plots/plot_results2.py
```
BUG-1 A/B(대규모): 같은 dehghan_fifo를 `ARRIVAL_STATS_TYPE='zipf'` 1회, `'inter-arrival-time'`+`ARRIVAL_STATS_ESTIMATE_TYPE='total-average'` 1회 실행하되 `RESULT_OUTPUT_FILE_NAME`을 **새 파일명**으로 두 번 저장 후 곡선 비교.

### 11.4 범위 밖으로 남긴 것 (미수정)
- **`np.int`/`np.float` crash (범위 밖 디렉토리)**: `experiments/experiment1,4,5,6,10`의 콜백/numerical에 numpy 1.26에서 `AttributeError`를 내는 제거된 별칭이 다수 남아있음. task가 experiment0 외 수정을 금지해 손대지 않음. 이 실험들을 돌리려면 일괄 `np.int→int`, `np.float→float` 필요.
- BUG-6, BUG-8, BUG-9b/c/e/f, §7 재현성 파이프라인 정리, config N 스케일 통일(§7-1), TNSM 확장.

### 11.5 §10 미해결 질문 (사용자 결정 필요 — 재정리)
1. **primal 그림 포함 여부** (BUG-2 수정 완료): 포함한다면 `alg_type='primal'` + `c_type='square'`(linear은 primal에서 퇴화) + elastic/soft-constraint 실험 설계 필요 (논문 Fig.3/4 계열?).
2. **max-min 지표** (BUG-7): `min_hit_ratio`(현재 저장 중)를 공식 지표로 쓸지, log-utility 대리값(옵션 b)도 병기할지.
3. **α 업데이트 구조** (D6/BUG-4): per-request 원형 옵션을 만들지(그럴 경우 γ 재튜닝 ~2e-5), 현행 에피소드-배치를 기본 유지하고 논문에 서술만 할지.
4. **config N 스케일 통일**(§7-1): 개발용(N=100)과 논문용(N=10⁴)을 플래그/별도 config로 분리할지.
5. **TNSM 3-알고리즘 최종 목록** 확정.
