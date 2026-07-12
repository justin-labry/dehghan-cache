# [Human-easy] Environment Creation — RLlib View (`gym.make`)

논문용 단순화 버전: RLlib이 학습을 시작하기 위해 환경을 만드는 큰 그림.
클래스 단위 상세는 [sequence_diagram_make.md](sequence_diagram_make.md),
환경 내부 생성 체인은
[human-easy-sequence_diagram_make_mermaid.md](human-easy-sequence_diagram_make_mermaid.md) 참조.

**핵심 메시지**: `make`는 준비만 한다 — 관측/행동 공간과 스레드 동기화 브릿지를
만들고 시뮬레이터 설정을 읽어둘 뿐, 시뮬레이션은 `reset()` 전까지 시작되지 않는다.

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 15, 'messageFontSize': 15, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    autonumber
    participant APP as RLlib Trainer<br/>(main.py)
    participant ENV as Gym Environment<br/>(TtlCache-v0)
    participant BR as GymProxy Bridge
    participant SIM as Icarus Simulator

    Note over APP: DehghanCacheAgent(config)
    APP->>ENV: create environment<br/>gym.make('TtlCache-v0', config)

    ENV->>ENV: define observation space<br/>(time, content id, weight, size,<br/>remaining TTL, hit flag)
    ENV->>ENV: define action space<br/>(TTL value, cache size)

    ENV->>BR: create synchronization bridge
    BR->>BR: prepare worker thread<br/>+ two wake-up signals

    BR->>SIM: create simulator instance
    SIM->>SIM: load experiment settings<br/>(topology, workload, cache policy)

    Note right of SIM: Simulation NOT started yet<br/>(waits for reset)

    SIM-->>BR: ready
    BR-->>ENV: ready
    ENV-->>APP: environment handle

    Note over APP: Training loop can begin:<br/>reset() → step() → step() → ...
```

## 읽는 법

1. **①–②** RLlib 에이전트 생성 시 내부적으로 `gym.make`가 호출된다.
2. **③–④** 환경은 관측 공간(요청 1건의 6가지 정보)과 행동 공간(TTL, 캐시 크기)을 정의한다.
3. **⑤–⑥** GymProxy 브릿지가 시뮬레이터 전용 워커 스레드와 두 개의 wake-up
   신호(양방향 turn-taking)를 준비한다 — RL 에이전트와 시뮬레이터가 한 번에
   하나씩 번갈아 실행되게 하는 장치.
4. **⑦–⑧** Icarus 시뮬레이터는 실험 설정(토폴로지, 워크로드, 캐시 정책)만 읽어둔다.
5. **⑨–⑪** 준비 완료 — 시뮬레이션은 아직 돌지 않으며 `reset()`이 시작 신호다.
