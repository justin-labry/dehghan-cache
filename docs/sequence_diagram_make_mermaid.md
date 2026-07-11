# Sequence Diagram (Mermaid): `gym.make('TtlCache-v0', config=env_config)`

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 16, 'messageFontSize': 16, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    participant RL as RLlib (main.py)
    participant TC as TtlCache
    participant GB as GymEnvBase
    participant GP as GymProxy
    participant IA as IcarusActualEnv

    Note over RL: [1] Environment Creation
    RL->>TC: gym.make('TtlCache-v0', config=env_config)

    Note over TC: [2] __init__(config)
    TC->>TC: config defaults<br/>(content_max, ttl_max, cache_size_max)

    Note over TC,GB: [3] super().__init__(config)
    TC->>GB: GymEnvBase.__init__(config)

    Note over GB: [4] Bind actual env class
    GB->>GB: actual_env_class = IcarusActualEnv

    Note over GB,GP: [5] super().__init__(config) → GymEnv.__init__()
    GB->>GP: GymEnv.__init__(config)

    Note over TC,GP: [5a] build_obs_space(config)
    GP->>TC: build_obs_space(config)
    TC-->>GP: Box(shape=(6,))<br/>[env_time, content_id,<br/>weight, size, remaining_ttl, hit]

    Note over TC,GP: [5b] build_action_space(config)
    GP->>TC: build_action_space(config)
    TC-->>GP: Tuple(Box(ttl), Box(cache_size))

    Note over GP: [6] EnvProxy 생성
    GP->>GP: EnvProxy(IcarusActualEnv, **config)

    Note over GP: [6a] 동기화 메커니즘 초기화
    GP->>GP: ThreadPoolExecutor(max_workers=1)<br/>Event: _actual_env_event<br/>Event: _gym_env_event

    Note over GP,IA: [7] IcarusActualEnv 인스턴스 생성
    GP->>IA: IcarusActualEnv(config)

    Note over IA: [7a] Icarus 시뮬레이션 설정 준비
    IA->>IA: Settings.read_from(config_path)
    IA->>IA: _validate_settings()
    IA->>IA: Experiment queue 생성<br/>(topology, workload,<br/>cache policy, strategy)

    Note right of IA: 시뮬레이션은 아직 시작 안 함<br/>→ reset() 호출 대기

    IA-->>GP: IcarusActualEnv instance
    GP-->>GB: EnvProxy instance
    GB-->>TC: GymEnvBase initialized
    TC-->>RL: env object (TtlCache-v0)

    Note over RL: [DONE] env 객체 반환 완료
```
