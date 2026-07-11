# Sequence Diagram (Mermaid): `env.step(action)`

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 16, 'messageFontSize': 16, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    participant DP as DehghanCachePolicy
    participant TC as TtlCache (GymEnv)
    participant GP as GymProxy
    participant IS as Icarus Simulation

    Note over DP: [1] RLlib worker가 policy에서 action 산출
    DP->>DP: compute_actions(obs_batch)<br/>obs 파싱: [env_time, content_id,<br/>weight, size, remaining_ttl, hit]
    DP->>DP: _update_arrival_stats(env_time, i)<br/>_estimate_lambda(i)
    DP->>DP: _compute_action(alg_type)<br/>(primal / dual / primal-dual)
    DP-->>DP: action = (ttl, cache_size)

    Note over DP,TC: [2] env.step(action)
    DP->>TC: env.step(action)

    Note over TC,GP: [3] set_action()
    TC->>GP: set_action(action)
    GP->>GP: _action = action

    Note over TC,GP: [4] get_obs_and_reward()
    TC->>GP: get_obs_and_reward()

    Note over GP: [4a] _sync_gym_env()
    GP->>GP: _gym_env_event.clear()
    GP->>GP: _actual_env_event.set()<br/>(new thread RESUME)
    GP->>GP: _gym_env_event.wait()<br/>(main thread BLOCKED)

    rect rgb(220, 235, 250)
        Note over GP: New Thread Resumed

        Note over GP,IS: [5] get_action() 반환
        GP-->>IS: return (action, closing)<br/>→ TtlCache.get() 복귀

        Note over IS: [6] Action 적용
        IS->>IS: ttl = action[0]<br/>cache_size = action[1]
        IS->>IS: _ttls[content] = ttl
        IS->>IS: set_cache_size(cache_size)

        alt Cache Hit (hit == True)
            IS->>IS: popularity += 1
            IS->>IS: if is_reset: TTL 갱신<br/>(expiration_time 재설정)
        else Cache Miss (hit == False)
            Note over IS: [6a] put() → 캐시에 콘텐츠 삽입
            IS->>IS: strategy: controller.put_content(v)<br/>→ TtlCache.put(content)
            IS->>IS: 만료된 콘텐츠 evict<br/>cache full이면 lowest TTL evict
        end

        IS->>IS: strategy: controller.end_session()

        Note over IS: [7] 다음 workload event 처리
        IS->>IS: for time_, event in workload:<br/>strategy.process_event(time_, **event)
        IS->>IS: _update(time, content)
        IS->>IS: source 탐색 → path 라우팅<br/>→ controller.get_content(v)

        Note over IS: [8] 다음 TtlCache.get(content)
        IS->>IS: TtlCache.get(next_content)
        IS->>IS: obs 생성:<br/>[env_time, content_id, weight,<br/>size, remaining_ttl, hit]
        IS->>IS: reward (1.0=hit / 0.0=miss)

        Note over GP,IS: [9] get_action() → set_obs_and_reward()
        IS->>GP: get_action(obs, reward,<br/>terminated, truncated, info)
        GP->>GP: set_obs_and_reward(obs, reward, ...)

        Note over GP: [9a] _sync_actual_env()
        GP->>GP: _actual_env_event.clear()<br/>(new thread BLOCKED)
        GP->>GP: _gym_env_event.set()<br/>(main thread RESUME)
    end

    Note over GP: [4b] Main thread resumed
    GP->>GP: _gym_env_event.wait() 완료
    GP-->>TC: (obs, reward, terminated,<br/>truncated, info)
    TC-->>DP: (obs, reward, terminated,<br/>truncated, info)

    Note over DP: [DONE] 다음 observation 수신<br/>→ compute_actions() → step() 반복

    Note right of GP: New thread는<br/>_actual_env_event.wait()에서<br/>BLOCKED → 다음 step()이 깨워줌
```
