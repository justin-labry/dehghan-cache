# [Human-easy] Dehghan-Cache on IcarusGym — Architecture

논문용 단순화 버전. 기술 세부(클래스명, 내부 변수)는 [architecture_mermaid.md](architecture_mermaid.md) 참조.

**핵심 메시지**: 요청이 흐르는 동안 정책이 콘텐츠별 TTL을 온라인으로 조정하고(왼쪽),
같은 설정에 대한 해석적 최적해(오른쪽)와 수렴 여부를 비교한다.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '16px'}}}%%
flowchart TB
    WL[("Content request stream<br/>(Zipf popularity)")]

    subgraph SIM["Online simulation (IcarusGym)"]
        direction TB
        CACHE["TTL cache<br/>(Icarus network simulator)"]
        POLICY["Utility-driven TTL controller<br/>(Dehghan policy, RLlib)"]
        LEARN["Per-episode update:<br/>Lagrange multiplier α,<br/>elastic cache size B*"]
        CACHE -->|"observation per request:<br/>time, content, size, TTL left, hit/miss"| POLICY
        POLICY -->|"action: TTL for content,<br/>cache size"| CACHE
        POLICY -.-> LEARN -.-> POLICY
    end

    subgraph NUM["Analytical solver (ground truth)"]
        direction TB
        SOLVE["Solve utility optimization:<br/>optimal hit probability per content<br/>(+ LFU / LRU / FIFO / fairness baselines)"]
    end

    RES1[("Simulated<br/>hit probabilities")]
    RES2[("Optimal<br/>hit probabilities")]
    PLOT["Comparison plot:<br/>simulation vs. analytical optimum"]

    WL --> CACHE
    CACHE --> RES1
    SOLVE --> RES2
    RES1 --> PLOT
    RES2 --> PLOT
    RES1 -. "should converge" .- RES2

    classDef store fill:#eef,stroke:#88a,color:#000;
    class WL,RES1,RES2 store;
```

## 읽는 법

- **왼쪽(Online simulation)**: 요청 1건마다 시뮬레이터가 관측을 내보내고, 정책이
  그 콘텐츠의 TTL(캐시 보관 시간)과 캐시 크기를 응답한다. 에피소드가 끝나면
  Lagrange multiplier α(용량 제약의 가격)와 탄력 캐시 크기 B*를 갱신한다.
- **오른쪽(Analytical solver)**: 같은 가중치/크기/용량에 대해 utility 최적
  hit probability를 수치적으로 계산한 이론값(ground truth).
- **아래(Comparison)**: 온라인 제어가 이론 최적에 수렴하는지 콘텐츠별 hit
  probability 곡선으로 비교 — 논문의 핵심 검증 그림.
