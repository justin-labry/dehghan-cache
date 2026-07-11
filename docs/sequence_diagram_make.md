# Sequence Diagram: `gym.make('TtlCache-v0', config=env_config)`

GymProxy 논문 Figure 5 형식을 따르되, dehghan-cache/IcarusGym에 맞게 구체화한 diagram.
GymProxy 내부 detail은 다루지 않고, 중간 개체 block으로만 표시.

## Participants (Lifelines)

```
  RLlib(main.py)       TtlCache         GymEnvBase        GymProxy         IcarusActualEnv
       |                  |                 |                 |                    |
```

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
       |                  |    | config 기본값 설정            |                    |
       |                  |    | (content_max,                |                    |
       |                  |    |  ttl_max,                    |                    |
       |                  |    |  cache_size_max)             |                    |
       |                  |<---'            |                 |                    |
       |                  |                 |                 |                    |
  [3]  |          super().__init__(config)  |                 |                    |
       |                  |---------------->|                 |                    |
       |                  |                 |                 |                    |
  [4]  |                  |  actual_env_class = IcarusActualEnv                   |
       |                  |                 |----.            |                    |
       |                  |                 |<---'            |                    |
       |                  |                 |                 |                    |
  [5]  |                  |       super().__init__(config)    |                    |
       |                  |                 |----.            |                    |
       |                  |                 |    |            |                    |
       |                  |                 |    |            |                    |
  [5a] |                  |                 | build_obs_space(config)              |
       |                  |<----------------|    |            |                    |
       |                  |----.            |    |            |                    |
       |                  |    | Box(low=0, high=inf,         |                    |
       |                  |    |     shape=(6,))              |                    |
       |                  |    | [env_time, content_id,       |                    |
       |                  |    |  weight, size,               |                    |
       |                  |    |  remaining_ttl, hit]         |                    |
       |                  |<---'            |    |            |                    |
       |                  |---------------->|    |            |                    |
       |                  |                 |    |            |                    |
  [5b] |                  |                 | build_action_space(config)           |
       |                  |<----------------|    |            |                    |
       |                  |----.            |    |            |                    |
       |                  |    | Tuple(                       |                    |
       |                  |    |   Box(ttl),                  |                    |
       |                  |    |   Box(cache_size))           |                    |
       |                  |<---'            |    |            |                    |
       |                  |---------------->|    |            |                    |
       |                  |                 |    |            |                    |
  [6]  |                  |                 |    | EnvProxy(IcarusActualEnv, **config)
       |                  |                 |    |----------->|                    |
       |                  |                 |    |            |                    |
  [6a] |                  |                 |    |            |----.               |
       |                  |                 |    |            |    | ThreadPoolExecutor(1)
       |                  |                 |    |            |    | Event() x 2   |
       |                  |                 |    |            |    | (_actual_env_event,
       |                  |                 |    |            |    |  _gym_env_event)
       |                  |                 |    |            |<---'               |
       |                  |                 |    |            |                    |
  [7]  |                  |                 |    |            | IcarusActualEnv(config)
       |                  |                 |    |            |------------------->|
       |                  |                 |    |            |                    |
  [7a] |                  |                 |    |            |                    |----.
       |                  |                 |    |            |                    |    |
       |                  |                 |    |            |                    |    | Settings 로드
       |                  |                 |    |            |                    |    | (config_path →
       |                  |                 |    |            |                    |    |  Icarus 설정파일)
       |                  |                 |    |            |                    |    |
       |                  |                 |    |            |                    |    | _validate_settings()
       |                  |                 |    |            |                    |    |
       |                  |                 |    |            |                    |    | Experiment queue 생성
       |                  |                 |    |            |                    |    | (topology, workload,
       |                  |                 |    |            |                    |    |  cache policy, strategy
       |                  |                 |    |            |                    |    |  등의 설정 준비)
       |                  |                 |    |            |                    |    |
       |                  |                 |    |            |                    |    | ** 시뮬레이션은
       |                  |                 |    |            |                    |    |    아직 시작 안 함 **
       |                  |                 |    |            |                    |    |    (reset() 대기)
       |                  |                 |    |            |                    |<---'
       |                  |                 |    |            |                    |
       |                  |                 |    |            |<-------------------|
       |                  |                 |    |<-----------|                    |
       |                  |                 |<---'            |                    |
       |                  |<----------------|                 |                    |
       |<-----------------|                 |                 |                    |
       |                  |                 |                 |                    |
  [DONE] env 객체 반환    |                 |                 |                    |
       |                  |                 |                 |                    |
```

## 각 단계 설명

### [1] `gym.make('TtlCache-v0', config=env_config)`

RLlib의 `main.py`에서 환경을 생성. `env_config`는 다음을 포함:

```python
env_config = {
    'config_path': '.../config_fig_7_lambda.py',  # Icarus 시뮬레이션 설정 파일
    'output_path': '...',                          # 결과 출력 경로
    'ttl_max': ...,                                # TTL 최대값
    'content_max': ...,                            # 콘텐츠 최대 수
    'cache_size_max': ...                          # 캐시 크기 최대값
}
```

### [2] `TtlCache.__init__(config)`

`TtlCache`는 IcarusGym이 제공하는 Gymnasium 환경 클래스. config가 None이면 기본값 사용 (RLlib 환경 체크 시).

### [3] `super().__init__(config)` → `GymEnvBase.__init__()`

IcarusGym의 base 클래스로 제어 이동.

### [4] `actual_env_class = IcarusActualEnv`

GymProxy가 사용할 실제 환경 클래스를 `IcarusActualEnv`로 지정. 이것이 IcarusGym이 GymProxy에 Icarus 시뮬레이터를 연결하는 핵심 바인딩.

### [5] `super().__init__(config)` → `GymEnv.__init__()` (GymProxy)

GymProxy의 `GymEnv` 생성자 호출. 내부에서:

- **[5a]** `build_obs_space()`: TtlCache가 정의한 관측 공간 생성
  - 6차원 Box: `[env_time, content_id, weight, size, remaining_ttl, hit]`
- **[5b]** `build_action_space()`: TtlCache가 정의한 행동 공간 생성
  - Tuple: `(Box(ttl), Box(cache_size))`

### [6] `EnvProxy(IcarusActualEnv, **config)` (GymProxy 내부)

GymProxy가 EnvProxy를 생성. GymProxy 내부 detail은 생략하되, 핵심만:

- **[6a]** `ThreadPoolExecutor(1)` 생성 (시뮬레이터 실행용 별도 스레드)
- 동기화용 `Event` 2개 생성 (`_actual_env_event`, `_gym_env_event`)

### [7] `IcarusActualEnv(config)`

EnvProxy가 IcarusActualEnv 인스턴스를 생성:

- **[7a]** Icarus 시뮬레이션 설정 파일(config_path)을 읽어 `Settings` 객체 로드
- 설정 검증 (`_validate_settings()`)
- Experiment queue 생성 (topology, workload, cache policy, strategy 등의 설정 준비)
- **시뮬레이션은 아직 시작하지 않음** → `reset()` 호출을 대기

## 핵심 포인트

- `make()` 단계에서는 **환경 설정과 초기화만** 수행
- Icarus 시뮬레이션(workload 이벤트 루프)은 **아직 시작되지 않음**
- 실제 시뮬레이션은 `reset()` 호출 시 별도 스레드에서 시작됨
- GymProxy의 `EnvProxy`가 RLlib 메인 스레드와 Icarus 시뮬레이션 스레드 간의 **동기화 브릿지** 역할
