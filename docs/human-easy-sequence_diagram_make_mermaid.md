# [Human-easy] Environment Creation — Inside `TtlCache-v0`

논문용 단순화 버전: 환경 객체가 만들어질 때 내부에서 무엇이 조립되는지.
클래스/메서드 단위 상세는 [sequence_diagram_make_mermaid.md](sequence_diagram_make_mermaid.md) 참조.

**핵심 메시지**: 환경(TtlCache-v0)은 3개 층으로 조립된다 —
Gym 인터페이스(관측·행동 공간) / 동기화 브릿지(워커 스레드 + wake-up 신호) /
Icarus 시뮬레이터(실험 설정). 생성 순서대로 위에서 아래로 내려간다.

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 15, 'messageFontSize': 15, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    autonumber
    participant GYM as Gym Interface<br/>(TtlCache env)
    participant BR as Sync Bridge<br/>(EnvProxy)
    participant SIM as Icarus Simulator<br/>(actual environment)

    Note over GYM: gym.make('TtlCache-v0', config)

    GYM->>GYM: build observation space — 6 values:<br/>time, content id, weight, size,<br/>remaining TTL, hit flag
    GYM->>GYM: build action space — 2 values:<br/>TTL for requested content, cache size
    GYM->>GYM: bind simulator class to bridge

    GYM->>BR: create bridge (one per process)
    BR->>BR: worker thread pool (size 1)
    BR->>BR: two wake-up signals:<br/>one for simulator, one for agent side<br/>(strict turn-taking)

    BR->>SIM: create simulator with config
    SIM->>SIM: read experiment file:<br/>topology, workload, cache policy, strategy
    SIM->>SIM: validate settings,<br/>queue the experiment

    Note right of SIM: Event loop NOT running<br/>— starts on reset()

    SIM-->>BR: instance ready
    BR-->>GYM: bridge ready
    Note over GYM: env returned to RLlib
```

## 읽는 법

- **①–③ Gym 층**: RL 에이전트가 보게 될 관측(6개 값)과 행동(TTL, 캐시 크기)의
  형식을 먼저 확정한다.
- **④–⑥ 브릿지 층**: 시뮬레이터를 돌릴 워커 스레드 1개와 wake-up 신호 2개를
  만든다. 이 신호 쌍이 에이전트↔시뮬레이터의 엄격한 turn-taking을 구현한다
  (동시 실행 없음). 브릿지는 프로세스당 1개만 생성된다.
- **⑦–⑨ 시뮬레이터 층**: Icarus 실험 설정(토폴로지, 워크로드, 캐시 정책)을 읽고
  검증해 대기열에 올린다. 요청 이벤트 루프는 아직 돌지 않는다.
