# Sequence Diagram (Mermaid): `gym.make('TtlCache-v0', config=env_config)`

검증: 2026-07-12, 소스 대조 + 실행 trace. `GymProxy` 내부를 `GymEnv`(base class)와
`EnvProxy`(동기화 객체)로 분리해 표기 (실제로 별개 객체).

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 16, 'messageFontSize': 16, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    participant RL as RLlib RolloutWorker<br/>(main.py env_creator)
    participant TC as TtlCache
    participant GB as GymEnvBase
    participant GE as GymEnv (GymProxy)
    participant EP as EnvProxy (GymProxy)
    participant IA as IcarusActualEnv

    Note over RL: [1] Environment Creation
    RL->>TC: gym.make('TtlCache-v0', config=env_config)

    Note over TC: [2] __init__(config)
    TC->>TC: config가 None이면 기본값<br/>(content_max, ttl_max, cache_size_max)

    Note over TC,GB: [3] super().__init__(config)
    TC->>GB: GymEnvBase.__init__(config)

    Note over GB: [4] Bind actual env class
    GB->>GB: GymEnv.actual_env_class = IcarusActualEnv<br/>(class attribute)

    Note over GB,GE: [5] super().__init__(config) → GymEnv.__init__()
    GB->>GE: GymEnv.__init__(config)

    Note over TC,GE: [5a] build_obs_space(config) — EnvProxy 생성 전
    GE->>TC: build_obs_space(config)
    TC-->>GE: Box(low=0, high=inf, shape=(6,))<br/>[env_time, content_id,<br/>weight, size, remaining_ttl, hit]

    Note over TC,GE: [5b] build_action_space(config)
    GE->>TC: build_action_space(config)
    TC-->>GE: Tuple(Box(ttl), Box(cache_size))

    Note over GE,EP: [6] EnvProxy 생성 (@singleton — 프로세스당 1개)
    GE->>EP: EnvProxy(IcarusActualEnv, **config)

    Note over EP: [6a] 동기화 메커니즘 초기화
    EP->>EP: ThreadPoolExecutor(max_workers=1)<br/>Event 2개 생성 후 clear:<br/>_actual_env_event, _gym_env_event
    EP->>EP: config['env_proxy'] = self<br/>(자기 참조 주입)

    Note over EP,IA: [7] IcarusActualEnv 인스턴스 생성
    EP->>IA: IcarusActualEnv(config)

    Note over IA: [7a] Icarus 시뮬레이션 설정 준비
    IA->>IA: ActualEnv.env_proxy = env_proxy<br/>(class attribute — 이후 static 호출 경로)
    IA->>IA: Settings.read_from(config_path)
    IA->>IA: _validate_settings(freeze=True)<br/>signal handler 등록
    IA->>IA: Orchestrator.__init__(settings)
    IA->>IA: Experiment queue 생성<br/>(EXPERIMENT_QUEUE: topology, workload,<br/>cache policy, strategy)

    Note right of IA: 시뮬레이션은 아직 시작 안 함<br/>→ reset() 호출 대기

    IA-->>EP: IcarusActualEnv instance
    EP-->>GE: EnvProxy instance
    GE->>GE: observation_space / action_space 속성 할당
    GE-->>GB: GymEnv initialized
    GB-->>TC: GymEnvBase initialized
    TC-->>RL: env 반환 (OrderEnforcing wrapper)

    Note over RL: [DONE] env 객체 반환 완료<br/>(전 과정 메인 스레드에서 실행)
```
