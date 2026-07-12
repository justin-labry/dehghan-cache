# Sequence Diagram (Mermaid): `env.reset()`

검증: 2026-07-12, 소스 대조 + 실행 trace. `TtlCache`의 `reset()`은 상속받은
`GymEnv.reset()`(GymProxy)이고, 동기화는 별도 객체 `EnvProxy`가 수행.

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 16, 'messageFontSize': 16, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    participant RL as RLlib (main.py)
    participant TC as TtlCache<br/>(GymEnv.reset)
    participant EP as EnvProxy
    participant IA as IcarusActualEnv
    participant IS as Icarus Simulation<br/>(run_scenario/exec_experiment)

    Note over RL: [1] agent.train() → env.reset()
    RL->>TC: env.reset(seed, options)

    Note over TC,EP: [2] reset_actual_env()
    TC->>EP: reset_actual_env(seed, options)

    Note over EP: [2a] New thread 생성 (ThreadPoolExecutor)
    EP->>EP: pool.submit(reset_actual_env_) → 즉시 반환

    rect rgb(220, 235, 250)
        Note over EP: New Thread
        EP->>EP: _actual_env_event.wait()<br/>(new thread BLOCKED)
    end

    Note over TC,EP: [3] get_obs_and_info()
    TC->>EP: get_obs_and_info()

    Note over EP: [3a] _sync_gym_env()
    EP->>EP: _gym_env_event.clear()
    EP->>EP: _actual_env_event.set()<br/>(new thread RESUME)
    EP->>EP: _gym_env_event.wait()<br/>(main thread BLOCKED)

    rect rgb(220, 235, 250)
        Note over EP: New Thread Resumed
        Note over EP,IA: [4] IcarusActualEnv.run()
        EP->>IA: actual_env.run(seed, options)

        Note over IA,IS: [5] run_scenario() — 실험 선택 후 시나리오 구성
        IA->>IS: run_scenario(settings, experiment)
        IS->>IS: Topology 생성 (PATH, FNSS)
        IS->>IS: Workload 생성 (STATIONARY, Zipf)
        IS->>IS: Cache placement (UNIFORM)<br/>cache_budget = n_contents × network_cache
        IS->>IS: Content placement (UNIFORM)
        IS->>IS: exec_experiment:<br/>NetworkModel(ICARUSGYM_TTL 캐시 생성),<br/>View, Controller, CollectorProxy
        IS->>IS: Strategy 인스턴스 생성 (IcarusGymLce)<br/>내부 stats collector 등록, cache.node 지정

        Note over IS: [6] Workload event loop 시작
        IS->>IS: for time_, event in workload:
        IS->>IS: strategy_inst.process_event(time_, **event)

        Note over IS: [7] 첫 번째 content 요청 처리
        IS->>IS: _update(time, content)<br/>(만료 콘텐츠 제거)
        IS->>IS: 경로 라우팅 → controller.get_content(v)<br/>→ TtlCache.get(content)
        IS->>IS: obs 생성:<br/>[env_time, content_id, weight,<br/>size, remaining_ttl, hit]
        IS->>IS: reward = float(hit) = 0.0<br/>(첫 요청은 cache miss)

        Note over EP,IS: [8] get_action() → set_obs_and_reward()
        IS->>EP: IcarusActualEnv.get_action(obs, reward,<br/>terminated=False, truncated=False, info)
        EP->>EP: set_obs_and_reward:<br/>obs 튜플 → (6,) ndarray 평탄화 후 저장

        Note over EP: [8a] _sync_actual_env()
        EP->>EP: _actual_env_event.clear()
        EP->>EP: _gym_env_event.set()<br/>(main thread RESUME)
        EP->>EP: _actual_env_event.wait()<br/>(new thread BLOCKED — get_action 내부)
    end

    Note over EP: [3b] Main thread resumed
    EP->>EP: _gym_env_event.wait() 완료

    EP-->>TC: (obs, info)<br/>※ 첫 요청의 reward는 폐기됨
    TC-->>RL: (obs, info)

    Note over RL: [DONE] 첫 번째 observation 수신 완료<br/>→ step() 호출 대기

    Note right of EP: New thread는 get_action() 안의<br/>_actual_env_event.wait()에서<br/>BLOCKED 상태 → step()이 깨워줌
```
