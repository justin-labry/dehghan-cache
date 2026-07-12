# Sequence Diagram (Mermaid): `env.step(action)`

검증: 2026-07-12, 소스 대조 + 실행 trace. `compute_actions()`와 `env.step()`은
RLlib RolloutWorker의 sampler가 매 요청(step)마다 batch size 1로 호출·중개.

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 16, 'messageFontSize': 16, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    participant DP as DehghanCachePolicy
    participant TC as TtlCache<br/>(GymEnv.step)
    participant EP as EnvProxy
    participant IS as Icarus Simulation

    Note over DP: [1] RLlib sampler가 policy에서 action 산출
    DP->>DP: compute_actions(obs_batch)<br/>obs 파싱: [env_time, content_id(i),<br/>weight, size, remaining_ttl, hit]
    DP->>DP: _update_arrival_stats(env_time, i, r)<br/>_estimate_lambda(i)
    DP->>DP: weight 전처리 (none /<br/>lambda-as-w / lambda-weighted)<br/>→ ws[i], ss[i] 갱신
    DP->>DP: _compute_action[alg_type]<br/>(primal / dual / primal-dual)
    DP-->>DP: action = (ttl_i, cache_size=B*)

    Note over DP,TC: [2] env.step(action) — sampler가 전달
    DP->>TC: env.step(action)

    Note over TC,EP: [3] set_action()
    TC->>EP: set_action(action)
    EP->>EP: _action = action

    Note over TC,EP: [4] get_obs_and_reward()
    TC->>EP: get_obs_and_reward()

    Note over EP: [4a] _sync_gym_env()
    EP->>EP: _gym_env_event.clear()
    EP->>EP: _actual_env_event.set()<br/>(new thread RESUME)
    EP->>EP: _gym_env_event.wait()<br/>(main thread BLOCKED)

    rect rgb(220, 235, 250)
        Note over EP: New Thread Resumed

        Note over EP,IS: [5] get_action() 반환
        EP-->>IS: return (action, closing)<br/>closing이면 TerminateGymProxy 예외<br/>정상이면 TtlCache.get() 복귀

        Note over IS: [6] Action 적용 (매 get마다)
        IS->>IS: ttl = action[0], cache_size = action[1]<br/>_ttls[content] = ttl<br/>_last_req_times[content] = now
        IS->>IS: set_cache_size(int(cache_size × (1+ε)))<br/>ε = extra_cache_size_ratio<br/>초과 시 min-remaining-TTL evict

        alt Cache Hit (hit == True)
            IS->>IS: popularity += 1
            IS->>IS: if is_reset: TTL 갱신<br/>(expiration_time = now + ttl 재설정)
        else Cache Miss (hit == False)
            Note over IS: [6a] 소스에서 fetch 후 반환 경로에서 put()
            IS->>IS: strategy: controller.put_content(v)<br/>→ TtlCache.put(content)
            IS->>IS: CacheInfo 생성 (ttl=_ttls[content],<br/>expiry = now + ttl)
            IS->>IS: cache full이면 min-expiry 항목 evict<br/>(단, 신규가 더 일찍 만료되면 삽입 스킵)
        end

        IS->>IS: strategy: controller.end_session()

        Note over IS: [7] 다음 workload event 처리
        IS->>IS: for time_, event in workload:<br/>strategy.process_event(time_, **event)
        IS->>IS: _update(time, content)<br/>(만료 콘텐츠 evict)
        IS->>IS: source 탐색 → path 라우팅<br/>→ controller.get_content(v)

        Note over IS: [8] 다음 TtlCache.get(content)
        IS->>IS: TtlCache.get(next_content)
        IS->>IS: obs 생성:<br/>[env_time, content_id, weight,<br/>size, remaining_ttl, hit]
        IS->>IS: reward = float(hit)<br/>(1.0=hit / 0.0=miss)

        Note over EP,IS: [9] get_action() → set_obs_and_reward()
        IS->>EP: get_action(obs, reward,<br/>terminated=False, truncated, info)
        EP->>EP: set_obs_and_reward(obs, reward, ...)<br/>obs 튜플 → (6,) ndarray 평탄화

        Note over EP: [9a] _sync_actual_env()
        EP->>EP: _actual_env_event.clear()
        EP->>EP: _gym_env_event.set()<br/>(main thread RESUME)
        EP->>EP: _actual_env_event.wait()<br/>(new thread BLOCKED)

        opt Episode 종료 (workload 소진)
            IS->>IS: cache.finish()
            IS->>EP: set_obs_and_reward(dummy obs, 0.0,<br/>terminated=True, ...)
            Note over EP: terminated=True면 워커는 wait 없이<br/>run() 종료 → 결과 수집 (collector.results)
        end
    end

    Note over EP: [4b] Main thread resumed
    EP->>EP: _gym_env_event.wait() 완료
    EP-->>TC: (obs, reward, terminated,<br/>truncated, info)
    TC-->>DP: (obs, reward, terminated,<br/>truncated, info)

    Note over DP: [DONE] 다음 observation 수신<br/>→ compute_actions() → step() 반복

    Note right of EP: New thread는<br/>_actual_env_event.wait()에서<br/>BLOCKED → 다음 step()이 깨워줌

    Note over DP: batch(complete_episodes) 수집 후 training_step:<br/>learn_on_batch → alpha 업데이트 1회/batch<br/>(+ is_elastic_b면 B* 재계산)
```
