# Sequence Diagram (Mermaid): `env.reset()`

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 16, 'messageFontSize': 16, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    participant RL as RLlib (main.py)
    participant TC as TtlCache (GymEnv)
    participant GP as GymProxy
    participant IA as IcarusActualEnv
    participant IS as Icarus Simulation

    Note over RL: [1] agent.train() → env.reset()
    RL->>TC: env.reset(seed, options)

    Note over TC,GP: [2] reset_actual_env()
    TC->>GP: reset_actual_env(seed, options)

    Note over GP: [2a] New thread 생성 (ThreadPoolExecutor)
    GP->>GP: pool.submit(reset_actual_env_)

    rect rgb(220, 235, 250)
        Note over GP: New Thread
        GP->>GP: _actual_env_event.wait()<br/>(new thread BLOCKED)
    end

    Note over TC,GP: [3] get_obs_and_info()
    TC->>GP: get_obs_and_info()

    Note over GP: [3a] _sync_gym_env()
    GP->>GP: _gym_env_event.clear()
    GP->>GP: _actual_env_event.set()<br/>(new thread RESUME)

    rect rgb(220, 235, 250)
        Note over GP: New Thread Resumed
        Note over GP,IA: [4] IcarusActualEnv.run()
        GP->>IA: actual_env.run(seed, options)

        Note over IA,IS: [5] run_scenario()
        IA->>IS: run_scenario(settings, experiment)
        IS->>IS: Topology 생성 (FNSS)
        IS->>IS: Workload 생성 (Zipf/Stationary)
        IS->>IS: Cache placement (LCE)
        IS->>IS: NetworkModel, View, Controller
        IS->>IS: Strategy 인스턴스 생성<br/>(IcarusGymLce)

        Note over IS: [6] Workload event loop 시작
        IS->>IS: for time_, event in workload:
        IS->>IS: strategy_inst.process_event(time_, **event)

        Note over IS: [7] 첫 번째 content 요청 처리
        IS->>IS: TtlCache.get(content)
        IS->>IS: obs 생성:<br/>[env_time, content_id, weight,<br/>size, remaining_ttl, hit]
        IS->>IS: reward = 0.0 (첫 요청, cache miss)

        Note over GP,IS: [8] get_action() → set_obs_and_reward()
        IS->>GP: get_action(obs, reward,<br/>terminated=False, truncated=False, info)
        GP->>GP: set_obs_and_reward(obs, reward, ...)

        Note over GP: [8a] _sync_actual_env()
        GP->>GP: _actual_env_event.clear()<br/>(new thread BLOCKED)
        GP->>GP: _gym_env_event.set()<br/>(main thread RESUME)
    end

    Note over GP: [3b] Main thread resumed
    GP->>GP: _gym_env_event.wait() 완료

    GP-->>TC: (obs, info)
    TC-->>RL: (obs, info)

    Note over RL: [DONE] 첫 번째 observation 수신 완료<br/>→ step() 호출 대기

    Note right of GP: New thread는 _actual_env_event.wait()에서<br/>BLOCKED 상태 → step()이 깨워줌
```
