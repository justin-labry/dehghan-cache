# PF (Proportional Fair) 시뮬레이션 vs 수치 해 로직 검토

`main_fig_5_mu.py` 실행 시 수치 해와 시뮬레이션 곡선이 다르게 나오는 원인을 로직 관점에서 정리한 문서입니다.

---

## 1. 전체 흐름 요약

```
main_fig_5_mu.py
  → DehghanCacheAgent(config)  # alg_type='dual', utility_type='beta-fairness', beta=1
  → env: TtlCache-v0 (IcarusGym), config from config_fig_5_mu.py
  → 매 요청마다: policy.compute_actions(obs) → (TTL, b_star) 반환
  → 에피소드 끝: policy.learn_on_batch(batch) → alpha 등 업데이트
  → 콜백: on_episode_step에서 (content_id, hit) 수집 → on_episode_end에서 hit_probs 저장
```

- **수치 해**: `compute_hit_probs(alg_type='proportionally-fair')` → h_i = min(1, w_i * b / (s_i * sum(w))), 고정 alpha 불필요.
- **시뮬레이션**: 정책이 **dual**로 동작 → 매 요청마다 target h_i = u'(·)^(-1)(alpha*s_i) 계산 후, TTL을 그 h_i에 맞춰 설정하고, `learn_on_batch`에서 alpha를 gradient ascent로 조정.

---

## 2. 정책 쪽 PF 로직 (dehghan_cache_policy.py)

### 2.1 Dual 액션 (`_compute_action_dual`)

- `h = self._u.compute_u_prime_inverse(i, alpha * s)`  
  Beta=1(로그 유틸리티)이면 **h = w / (alpha * s)** (beta_fairness_utility_function.py 129행 근처).
- 정책은 **w = lambda** (config: `w_preprocess_type = 'lambda-as-w'`).  
  즉 target h_i = lambda_i / (alpha * s_i).
- TTL 설정 (reset 캐시 가정):
  - `new_ttl = -1/lambda * log(1 - h)`  
  - 이론상 **h = 1 - exp(-lambda * t)** 관계를 만족시키도록 t 설정.

수치 해와의 대응:

- 수치: h_i = min(1, w_i * b / (s_i * sum(w))), sum(w)=1이면 h_i = min(1, w_i * b / s_i).
- 정책이 alpha를 **sum(s_i * h_i) = b** 가 되도록 맞추면, alpha = sum(lambda)/b 이고  
  h_i = lambda_i / (alpha * s_i) = lambda_i * b / (s_i * sum(lambda))  
  → 수치 해와 **형식적으로 동일** (w_i ∝ lambda_i, sum(w)=1이면 동일).

즉, **정책 수식 자체는 수치 해(비례 공정)와 일치**합니다.

### 2.2 Alpha 업데이트 (`_learn_one_step`)

- `b_c = np.sum(self._ss * self._hs)`  
  여기서 `_hs`는 **직전에 compute_actions에서 넣은 target h** (u'^(-1)로 구한 값).
- `self._alpha = max(0, alpha + gamma * (b_c - b))`  
  → sum(s_i * h_i)가 b보다 크면 alpha 증가, 작으면 감소.  
  제약 sum(s*h)=b에 맞추는 gradient ascent로 적절함.

### 2.3 Hit 확률 해석 (`_compute_h`)

- 정책 내부에서 쓰는 h: `h = 1 - exp(-lambda * t)` (reset TTL 캐시).
- 이건 **수치 해의 “비례 공정 h_i”와 같은 대상**을 가리키는 이론식입니다.  
  차이는 “실제 캐시가 이 식대로 동작하는가”입니다.

---

## 3. 수치 해와의 차이가 날 수 있는 지점

### 3.1 환경(IcarusGym / TtlCache) 쪽 (가장 의심)

- **정책이 준 TTL이 시뮬레이션 캐시에 그대로 반영되는지**  
  - 액션 (TTL, b_star)이 env에서 어떻게 저장·사용되는지 확인 필요.
- **“hit” 정의**  
  - 수치: “요청 시점에 해당 객체가 캐시에 있을 확률 = h”.
  - 시뮬: env가 반환하는 `obs[5]`(hit)가 “이번 요청이 캐시에 있었는가” 한 번의 결과인지,  
    혹은 구간 통계/다른 정의인지 확인 필요.  
  - 한 번의 요청 결과(0/1)를 모으면 이론상 h로 수렴해야 함.
- **캐시 모델**  
  - 수치/정책은 **reset TTL**: h = 1 - exp(-λt).  
  - 시뮬레이션 캐시가 eviction/만료 정책으로 이 모델을 얼마나 잘 구현하는지 (특히 reset on hit 여부) 확인 필요.

→ **IcarusGym 쪽에서 TTL 적용 방식과 hit 판정 로직을 확인하는 것이 우선**입니다.

### 3.2 Lambda(가중치) 추정

- 정책: `_estimate_lambda(i)` → inter-arrival 기반 `1/tau` 등.
- 수치: Zipf 정규화 가중치 w, sum(w)=1.
- **비율** lambda_i / sum(lambda) 가 Zipf 비율과 맞으면 수식은 동일.  
  단, 추정 초기·에피소드 초반에는 lambda가 어긋나서 target h가 흔들릴 수 있음.
- `ARRIVAL_STATS_ESTIMATE_TYPE = 'total-average'` 등으로 장기 추정을 쓰고 있어서, 에피소드가 길고 측정 구간이 뒤로 갈수록 수치 해에 가까워질 여지는 있음.

### 3.3 Alpha 수렴 (수정 반영)

- **원인**: `learn_on_batch`에서 관측마다 alpha를 갱신해, 에피소드당 약 20만 번 동일 업데이트가 적용됨.  
  `alpha += 200000 * gamma * (b_c - b)` → gamma를 키우면 alpha 폭발/진동, 1e-5/1e-6이 효과 없어 보였던 이유.
- **수정**: alpha는 **배치당 1회만** 갱신하도록 변경. `LR_GAMMA`는 이제 “배치당” 계수 (권장 1e-3 ~ 1e-2).
- 수치 해는 “이미 수렴한 alpha”로 한 번에 h를 구하고,  
  시뮬은 같은 alpha로 수렴하기 전의 중간 단계를 평균해서 보여주므로,  
  **에피소드 수를 늘리거나, 측정 시작 에피소드를 뒤로 미루면** 수치 해에 더 가까워질 수 있음.  
  (이미 25 에피소드, 8부터 측정 등으로 조정한 상태.)

### 3.4 에피소드 리셋(IS_RESET=True)과 초기 구간

- 에피소드마다 캐시/상태가 리셋되면, 매 에피소드 초반은 “캐시 비어 있음” 구간.
- 워밍업으로 일부 스텝을 빼더라도, **초반 요청은 hit이 적게 나오는 쪽으로 기여**할 수 있음.  
  에피소드가 짧거나 측정 구간이 짧으면 전체 평균 hit이 수치 해보다 낮게 나올 수 있음.

---

## 4. 검토 시 권장 확인 순서

1. **IcarusGym (TtlCache-v0)**  
   - 액션 (TTL, b_star) 수신 후 어디에 저장·적용하는지.  
   - 한 요청에 대해 “hit”을 어떻게 결정해 obs에 넣는지.  
   - TTL 캐시 모델이 reset 가정과 맞는지(만료/갱신 규칙).
2. **콜백**  
   - `on_episode_step`에서 obs의 (content_id, hit)를 한 요청당 한 번만 세는지,  
   - 에피소드/스텝과 요청 수가 1:1 대응하는지.
3. **정책**  
   - (선택) `_learn_one_step` 직전에 `_hs[i] = _compute_h(i)`로 현재 TTL 기준 h를 다시 채운 뒤 b_c를 쓰면,  
     “현재 TTL 할당” 기준으로 alpha를 맞추게 되어, 수렴이 더 안정적일 수 있음.  
     지금은 “마지막으로 요청된 content에 대해 설정한 target h”만 반영되므로,  
     배치 내 다른 content의 최신 TTL 변화는 b_c에 바로 반영되지 않을 수 있음 (미세한 차이).

---

## 5. 요약

- **수식/로직**: PF 수치 해(h_i = min(1, w_i*b/(s_i*sum(w))))와 dual 정책의 target h 및 alpha 업데이트는 **일치**합니다.
- **차이의 주요 후보**:
  1. **환경**: TTL 적용 방식과 “hit” 정의가 수치/정책 가정과 같은지 (IcarusGym 검토).
  2. **수렴/초기 구간**: alpha 수렴 속도, 에피소드 리셋·워밍업으로 인한 초반 편향.
  3. **lambda 추정**: 초반·노이즈로 인한 target h 왜곡 가능성.

따라서 **본격적인 로직 검토는 IcarusGym의 TTL 적용 및 hit 판정부터** 하는 것을 권장합니다.
