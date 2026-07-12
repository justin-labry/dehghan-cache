# Sequence Diagram: `gym.make('TtlCache-v0', config=env_config)`

GymProxy 논문 Figure 5 형식을 따르되, dehghan-cache/IcarusGym에 맞게 구체화한 diagram.
GymProxy 내부 detail은 다루지 않고, 중간 개체 block으로만 표시.

검증: 2026-07-12, 소스 대조(`gymproxy/gym_env.py`, `gymproxy/env_proxy.py`,
`icarusgym/envs/*`, `icarusgym/actual_env.py`) + 실행 trace로 호출 순서 확인.

## Participants (Lifelines)

```
  RLlib(main.py)       TtlCache         GymEnvBase        GymProxy         IcarusActualEnv
       |                  |                 |                 |                    |
```

- `RLlib(main.py)`: main.py는 `register_env('TtlCache-v0', env_creator)`로 등록만 하고,
  실제 `gym.make()` 호출은 `DehghanCacheAgent(config)` 생성 시 RLlib RolloutWorker가
  `env_creator(env_config)`를 통해 수행.
- `GymProxy`: GymProxy 패키지의 `GymEnv`(base class) + `EnvProxy`(동기화 객체)를 묶어 표기.

## Sequence Diagram

```
  RLlib(main.py)       TtlCache         GymEnvBase        GymProxy         IcarusActualEnv
       |                  |                 |                 |                    |
       |                  |                 |                 |                    |
  [1] gym.make('TtlCache-v0', config=env_config)            |                    |
       |----------------->|                 |                 |                    |
       |                  |                 |                 |                    |
  [2]  |          __init__(config)          |                 |                    |
       |                  |----.            |                 |                    |
       |                  |    | config가 None이면            |                    |
       |                  |    | 기본값 설정 (RLlib env       |                    |
       |                  |    | check 대비: content_max,     |                    |
       |                  |    |  ttl_max, cache_size_max)    |                    |
       |                  |<---'            |                 |                    |
       |                  |                 |                 |                    |
  [3]  |          super().__init__(config)  |                 |                    |
       |                  |---------------->|                 |                    |
       |                  |                 |                 |                    |
  [4]  |                  |  GymEnv.actual_env_class = IcarusActualEnv            |
       |                  |                 |----.  (class attribute 바인딩)      |
       |                  |                 |<---'            |                    |
       |                  |                 |                 |                    |
  [5]  |                  |       super().__init__(config)    |                    |
       |                  |                 |---------------->|                    |
       |                  |                 |    (GymEnv.__init__)                 |
       |                  |                 |                 |                    |
  [5a] |                  |            build_obs_space(config)|                    |
       |<- - - - - - - - -|<----------------------------------|                    |
       |                  |----.            |                 |                    |
       |                  |    | Box(low=0, high=inf,         |                    |
       |                  |    |     shape=(6,))              |                    |
       |                  |    | [env_time, content_id,       |                    |
       |                  |    |  weight, size,               |                    |
       |                  |    |  remaining_ttl, hit]         |                    |
       |                  |<---'            |                 |                    |
       |                  |---------------------------------->|                    |
       |                  |                 |                 |                    |
  [5b] |                  |          build_action_space(config)                    |
       |                  |<----------------------------------|                    |
       |                  |----.            |                 |                    |
       |                  |    | Tuple(                       |                    |
       |                  |    |   Box(ttl),                  |                    |
       |                  |    |   Box(cache_size))           |                    |
       |                  |<---'            |                 |                    |
       |                  |---------------------------------->|                    |
       |                  |                 |                 |                    |
  [6]  |                  |                 |                 | EnvProxy(IcarusActualEnv, **config)
       |                  |                 |                 |----.               |
       |                  |                 |                 |    | (@singleton:  |
       |                  |                 |                 |    |  프로세스당 1개)
       |                  |                 |                 |                    |
  [6a] |                  |                 |                 |----.               |
       |                  |                 |                 |    | ThreadPoolExecutor(1)
       |                  |                 |                 |    | Event() x 2   |
       |                  |                 |                 |    | (_actual_env_event,
       |                  |                 |                 |    |  _gym_env_event,
       |                  |                 |                 |    |  둘 다 clear) |
       |                  |                 |                 |    | config['env_proxy'] = self
       |                  |                 |                 |<---'               |
       |                  |                 |                 |                    |
  [7]  |                  |                 |                 | IcarusActualEnv(config)
       |                  |                 |                 |------------------->|
       |                  |                 |                 |                    |
  [7a] |                  |                 |                 |                    |----.
       |                  |                 |                 |                    |    | ActualEnv.env_proxy
       |                  |                 |                 |                    |    |  = env_proxy (class attr)
       |                  |                 |                 |                    |    |
       |                  |                 |                 |                    |    | Settings 로드
       |                  |                 |                 |                    |    | (config_path →
       |                  |                 |                 |                    |    |  Icarus 설정파일)
       |                  |                 |                 |                    |    |
       |                  |                 |                 |                    |    | _validate_settings(freeze)
       |                  |                 |                 |                    |    | signal handler 등록
       |                  |                 |                 |                    |    | Orchestrator.__init__
       |                  |                 |                 |                    |    |
       |                  |                 |                 |                    |    | Experiment queue 생성
       |                  |                 |                 |                    |    | (EXPERIMENT_QUEUE:
       |                  |                 |                 |                    |    |  topology, workload,
       |                  |                 |                 |                    |    |  cache policy, strategy)
       |                  |                 |                 |                    |    |
       |                  |                 |                 |                    |    | ** 시뮬레이션은
       |                  |                 |                 |                    |    |    아직 시작 안 함 **
       |                  |                 |                 |                    |    |    (reset() 대기)
       |                  |                 |                 |                    |<---'
       |                  |                 |                 |                    |
       |                  |                 |                 |<-------------------|
       |                  |                 |<----------------|                    |
       |                  |   (obs/action space 속성 할당)    |                    |
       |                  |<----------------|                 |                    |
       |<-----------------|                 |                 |                    |
       |                  |                 |                 |                    |
  [DONE] env 객체 반환 (gym.make wrapper: OrderEnforcing[TtlCache])               |
       |                  |                 |                 |                    |
```

## 각 단계 설명

### [1] `gym.make('TtlCache-v0', config=env_config)`

main.py는 Ray에 `register_env("TtlCache-v0", env_creator)`로 환경 팩토리를 등록하고,
`DehghanCacheAgent(config)` 생성 과정에서 RLlib RolloutWorker(local worker,
`num_workers=0`)가 `env_creator(env_config)` → `gym.make(id='TtlCache-v0',
config=env_config)`를 호출한다. `TtlCache-v0`는 `icarusgym/envs/__init__.py`에서
gymnasium registry에 등록되어 있다(별칭 `CachingDehghan-v0`). `env_config`는 다음을 포함:

```python
env_config = {
    'config_path': '.../config_fig_5_*.py',  # Icarus 시뮬레이션 설정 파일
    'output_path': '...',                    # 결과 출력 경로
    'ttl_max': ...,                          # TTL 최대값
    'content_max': ...,                      # 콘텐츠 최대 수
    'cache_size_max': ...                    # 캐시 크기 최대값
}
```

### [2] `TtlCache.__init__(config)`

`TtlCache`는 IcarusGym이 제공하는 Gymnasium 환경 클래스. config가 None이면 기본값 사용
(RLlib 환경 체크 시). None이 아니면 받은 config를 그대로 사용.

### [3] `super().__init__(config)` → `GymEnvBase.__init__()`

IcarusGym의 base 클래스로 제어 이동.

### [4] `GymEnv.actual_env_class = IcarusActualEnv`

GymProxy가 사용할 실제 환경 클래스를 `IcarusActualEnv`로 지정. **class attribute**에
바인딩되며, 이것이 IcarusGym이 GymProxy에 Icarus 시뮬레이터를 연결하는 핵심 바인딩.

### [5] `super().__init__(config)` → `GymEnv.__init__()` (GymProxy)

GymProxy의 `GymEnv` 생성자 호출. 내부에서 (EnvProxy 생성 **전에**) 공간을 먼저 만든다:

- **[5a]** `build_obs_space()`: TtlCache가 정의한 관측 공간 생성
  - 6차원 Box: `[env_time, content_id, weight, size, remaining_ttl, hit]`
    (low=0, high=inf — 음수 관측 불가)
- **[5b]** `build_action_space()`: TtlCache가 정의한 행동 공간 생성
  - Tuple: `(Box(ttl: float64, shape=(1,)), Box(cache_size: int, shape=(1,)))`
- 생성된 공간은 [6]~[7]이 끝난 뒤 `observation_space`/`action_space` 속성에 할당됨.

### [6] `EnvProxy(IcarusActualEnv, **config)` (GymProxy 내부)

GymProxy가 EnvProxy를 생성. GymProxy 내부 detail은 생략하되, 핵심만:

- `EnvProxy`는 `@singleton`: **프로세스당 인스턴스 1개** (env를 두 번 만들어도 재사용됨)
- **[6a]** `ThreadPoolExecutor(1)` 생성 (시뮬레이터 실행용 별도 스레드)
- 동기화용 `Event` 2개 생성 후 둘 다 clear (`_actual_env_event`, `_gym_env_event`)
- `config['env_proxy'] = self` — 자기 참조를 config에 주입 (IcarusActualEnv가 받아감)

### [7] `IcarusActualEnv(config)`

EnvProxy가 IcarusActualEnv 인스턴스를 생성:

- **[7a]** `ActualEnv.__init__(env_proxy)` → **`ActualEnv.env_proxy` class attribute에
  proxy 저장**. 이후 시뮬레이터 쪽 코드(TtlCache 캐시 정책)가 static 호출
  `IcarusActualEnv.get_action(...)`으로 proxy에 도달하는 경로가 이것.
- Icarus 시뮬레이션 설정 파일(config_path)을 읽어 `Settings` 객체 로드
- 설정 검증 (`_validate_settings(settings, freeze=True)`), signal handler 등록
- `Orchestrator.__init__(settings)` (IcarusActualEnv는 ActualEnv + Orchestrator 다중 상속)
- Experiment queue 생성: `deque(settings.EXPERIMENT_QUEUE)`,
  `n_exp = len(queue) × N_REPLICATIONS`
- **시뮬레이션은 아직 시작하지 않음** → `reset()` 호출을 대기

## 핵심 포인트

- `make()` 단계에서는 **환경 설정과 초기화만** 수행 (전 과정이 메인 스레드에서 실행됨)
- Icarus 시뮬레이션(workload 이벤트 루프)은 **아직 시작되지 않음**
- 실제 시뮬레이션은 `reset()` 호출 시 별도 스레드에서 시작됨
- GymProxy의 `EnvProxy`가 RLlib 메인 스레드와 Icarus 시뮬레이션 스레드 간의
  **동기화 브릿지** 역할
- `gym.make()`는 기본 wrapper(`OrderEnforcing`, env checker 미비활성화 시
  `PassiveEnvChecker`)로 감싼 env를 반환
