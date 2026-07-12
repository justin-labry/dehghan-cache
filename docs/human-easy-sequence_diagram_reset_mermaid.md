# [Human-easy] `env.reset()` — Starting an Episode

논문용 단순화 버전. 내부 이벤트/변수 단위 상세는
[sequence_diagram_reset_mermaid.md](sequence_diagram_reset_mermaid.md) 참조.

**핵심 메시지**: 제어 역전(inversion of control) — 시뮬레이터가 별도 스레드에서
스스로 요청을 처리하다가, 캐시가 에이전트의 결정이 필요한 순간마다 멈춰서
관측을 넘긴다. `reset()`은 시뮬레이션을 시작시키고 **첫 관측**을 받아 돌아온다.

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 15, 'messageFontSize': 15, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    autonumber
    participant AG as RL Agent<br/>(RLlib)
    participant ENV as Gym Environment
    participant BR as Sync Bridge
    participant SIM as Icarus Simulator<br/>(worker thread)

    AG->>ENV: reset()
    ENV->>BR: start the simulator

    BR->>SIM: launch worker thread
    Note over SIM: thread starts paused,<br/>waiting for permission

    BR->>SIM: wake up simulator
    Note over BR: agent side now waits

    rect rgb(220, 235, 250)
        Note over SIM: Simulator thread runs
        SIM->>SIM: build scenario:<br/>topology, request workload,<br/>TTL cache
        SIM->>SIM: start request event loop
        SIM->>SIM: first content request arrives<br/>→ cache lookup (miss)
        SIM->>BR: report first observation,<br/>then pause
    end

    BR-->>ENV: first observation
    ENV-->>AG: observation, info

    Note over AG: episode started —<br/>agent now decides the first action (step)
    Note right of SIM: simulator stays paused<br/>until the next step()
```

## 읽는 법

1. **①–③** `reset()`이 시뮬레이터 전용 워커 스레드를 띄운다. 스레드는 일단
   멈춘 채 허가를 기다린다.
2. **④** 브릿지가 시뮬레이터를 깨우고, 에이전트 쪽은 관측이 올 때까지 기다린다
   — 항상 **한쪽만 실행**되는 turn-taking.
3. **⑤–⑧ (파란 구간 = 시뮬레이터 차례)** 시나리오(토폴로지·워크로드·TTL 캐시)를
   구성하고 요청 이벤트 루프를 시작한다. 첫 요청이 캐시에 도달하면(항상 miss)
   관측을 브릿지에 넘기고 멈춘다.
4. **⑨–⑩** 그 관측이 `reset()`의 반환값이 된다. 시뮬레이터는 다음 `step()`이
   깨울 때까지 정지 상태로 대기한다.
