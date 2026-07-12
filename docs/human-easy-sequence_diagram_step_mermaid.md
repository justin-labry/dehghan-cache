# [Human-easy] `env.step(action)` — One Request, One Decision

논문용 단순화 버전. 내부 이벤트/변수 단위 상세는
[sequence_diagram_step_mermaid.md](sequence_diagram_step_mermaid.md) 참조.

**핵심 메시지**: step 1회 = 요청 1건. 에이전트의 TTL 결정이 멈춰 있던 시뮬레이터에
전달되고, 시뮬레이터는 그 결정을 캐시에 적용한 뒤 **다음 요청**까지 진행하고 다시
멈춘다. 그 다음 요청의 관측·보상이 step의 반환값이다.

```mermaid
%%{init: {'theme': 'base', 'sequence': {'mirrorActors': false, 'actorFontSize': 18, 'noteFontSize': 15, 'messageFontSize': 15, 'actorFontWeight': 'bold'}, 'themeVariables': {'actorTextColor': '#000000', 'noteBkgColor': '#fff5ad', 'noteTextColor': '#000000', 'signalTextColor': '#000000'}}}%%
sequenceDiagram
    autonumber
    participant PO as Dehghan Policy<br/>(TTL controller)
    participant ENV as Gym Environment
    participant BR as Sync Bridge
    participant SIM as Icarus Simulator<br/>(worker thread, paused)

    Note over PO: from observation:<br/>estimate arrival rate λ of content,<br/>update TTL by utility gradient
    PO->>ENV: step(action = TTL, cache size)

    ENV->>BR: hand action to simulator
    BR->>SIM: wake up with action
    Note over BR: agent side now waits

    rect rgb(220, 235, 250)
        Note over SIM: Simulator thread runs
        SIM->>SIM: apply action:<br/>set TTL of requested content,<br/>adjust cache capacity

        alt cache hit
            SIM->>SIM: serve from cache<br/>(reset mode: extend expiry to new TTL)
        else cache miss
            SIM->>SIM: fetch from origin,<br/>insert with expiry = now + TTL<br/>(evict earliest-expiring if full)
        end

        SIM->>SIM: advance to next request<br/>(drop expired contents)
        SIM->>BR: report next observation +<br/>reward (1 = hit, 0 = miss),<br/>then pause
    end

    BR-->>ENV: observation, reward
    ENV-->>PO: observation, reward, done flags

    Note over PO: repeat per request —<br/>at episode end update multiplier α<br/>(and elastic cache size B*)
```

## 읽는 법

1. **①** 정책은 직전 관측으로 콘텐츠의 도착률 λ를 추정하고, utility gradient로
   그 콘텐츠의 TTL을 조정해 action을 만든다.
2. **②–④** action이 브릿지를 거쳐 멈춰 있던 시뮬레이터에 전달되고, 에이전트
   쪽은 기다린다 (turn-taking).
3. **⑤–⑧ (파란 구간 = 시뮬레이터 차례)** 캐시가 TTL·용량을 적용한다.
   hit이면 캐시에서 응답(reset 모드면 만료시각 연장), miss면 원 서버에서 가져와
   `만료시각 = 현재 + TTL`로 삽입한다(가득 차면 가장 빨리 만료될 항목 축출).
   이어서 다음 요청까지 진행하고(만료 항목 정리) 그 요청의 관측·보상을 남기고 멈춘다.
4. **⑨–⑩** step이 (관측, 보상)을 반환한다. 보상은 hit=1 / miss=0.
5. 이 과정이 요청마다 반복되고, 에피소드(워크로드)가 끝나면 종료 신호와 함께
   정책이 Lagrange multiplier α(및 탄력 캐시 크기 B*)를 갱신한다.
