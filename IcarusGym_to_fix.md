# IcarusGym teardown 버그: EnvProxy 종료 동기화 실패로 인한 경고/행(hang)

- **작성**: 2026-07-12 (dehghan-cache P0/P1 수정 세션 중 관찰)
- **상태**: ✅ **FIXED** (2026-07-12) — IcarusGym 저장소 branch **`teardown_bugfix`**, commit **`7190f41`** (그 위의 `229278a`는 사용자 WIP 스냅샷). §4의 최소 수정(`terminate_sync()`로 교체)을 적용했고, dehghan_fifo(N=100, 25 ep) 2회 재실행에서 **경고 소멸 + hang 없이 정상 종료(exit 0, ~20s)** 확인. push 안 함. GymProxy 저장소는 미변경(최소 범위). 아래는 원인 분석 원문.
- **영향 저장소**: `/home/labry/git/IcarusGym` (caller), `/home/labry/git/GymProxy` (런타임 gymproxy)
- **dehghan-cache 영향**: 실험 결과 npz는 정상 생성됨(수치 무해). 다만 실험 프로세스가 **종료 단계에서 매달려**(hang) 다음 실행으로 자동 진행되지 못함 → 배치 실행/스크립트에 지장.

---

## 1. 증상 (로그)

실험이 끝나는 시점(마지막 에피소드 teardown)에서 다음 경고가 뜬다:

```
INFO:icarusgym_actual_env:Terminating IcarusGym.
INFO:icarusgym_actual_env:Releasing lock and setting event...
WARNING:icarusgym_actual_env:Error releasing lock: 'EnvProxy' object has no attribute 'release_lock'
WARNING:icarusgym_actual_env:Error setting event: 'EnvProxy' object has no attribute 'set_gym_env_event'
INFO:icarusgym_actual_env:Returning results...
```

그 뒤 driver(python) 프로세스가 `Returning results...`에서 **더 진행하지 않고 매달린다**(간헐적).

- 관찰: dehghan_fifo N=100 **25 에피소드** 런은 이 지점에서 hang (npz는 이미 저장됨). **3 에피소드** 짧은 프로브는 정상 종료(exit 0). → **간헐적**.

---

## 2. 발생 위치

### 2.1 caller (버그의 직접 원인)
`/home/labry/git/IcarusGym/icarusgym/actual_env.py` (함수 `exec_experiment`, workload 루프의 예외 처리부), **line 298–320**:

```python
if e.args and 'TerminateGymProxy' in e.args[0]:
    logger.info('Terminating IcarusGym.')
    logger.info('Releasing lock and setting event...')
    try:
        ActualEnv.env_proxy.release_lock()          # ← 없는 메서드
        logger.info('Lock released successfully')
    except Exception as lock_e:
        logger.warning(f'Error releasing lock: {lock_e}')

    try:
        ActualEnv.env_proxy.set_gym_env_event()     # ← 없는 메서드 (정확히는 terminate_sync)
        logger.info('Event set successfully')
    except Exception as event_e:
        logger.warning(f'Error setting event: {event_e}')

    logger.info('Returning results...')
    return collector.results()
else:
    logger.error(traceback.format_exc())
    ActualEnv.env_proxy.release_lock()              # ← try/except 없음: uncaught AttributeError
    ActualEnv.env_proxy.set_gym_env_event()         # ← 도달 못 함
    exit(1)
```

### 2.2 런타임 EnvProxy (실제 로드되는 것)
dehghan-cache의 `.venv`가 `sys.path.insert(0, '/home/labry/git/IcarusGym')`로 로드할 때, `gymproxy`는 IcarusGym 내부 copy가 아니라 **`/home/labry/git/GymProxy/gymproxy/env_proxy.py`**에서 로드된다. 그 `EnvProxy`는:

- 동기화에 **Lock을 쓰지 않는다.** `threading.Event` 2개(`_actual_env_event`, `_gym_env_event`)로만 스레드 간 핸드오프한다 (`ThreadPoolExecutor(max_workers=1)`로 actual env를 별도 스레드 실행).
- 종료용 정식 메서드는 **`terminate_sync()`** (line 172): 내부적으로 `self._gym_env_event.set()`.
- **`release_lock` / `set_gym_env_event` 메서드는 존재하지 않는다.**

```python
# GymProxy/gymproxy/env_proxy.py:172
def terminate_sync(self):
    """Sets _gym_env_event. Utility method required for closing safely the actual environment."""
    self._gym_env_event.set()

# :191  gym 스레드가 여기서 대기한다
def _sync_gym_env(self):
    self._gym_env_event.clear()
    self._actual_env_event.set()
    self._gym_env_event.wait()          # ← line 199: 여기서 영구 대기 가능
```

---

## 3. 근본 원인

**API 불일치**: `actual_env.py`가 `EnvProxy`의 존재하지 않는 메서드(`release_lock`, `set_gym_env_event`)를 호출한다.

1. `release_lock()` → `AttributeError`. 애초에 EnvProxy에는 lock이 없다(Event 기반). → **불필요한 호출**.
2. `set_gym_env_event()` → `AttributeError`. 의도한 동작(`_gym_env_event.set()`)은 정확히 **`terminate_sync()`**가 한다. → **메서드명이 틀림**.

두 호출 모두 `try/except`로 감싸여 **경고만 찍고 삼켜진다.** 그 결과 종료 시 **`_gym_env_event`가 끝내 set되지 않는다.**

### 왜 hang 되는가
actual env(Icarus 시뮬)는 워커 스레드에서 돌고, gym 스레드(driver)는 핸드오프를 위해 `_sync_gym_env()`의 `self._gym_env_event.wait()`(line 199)에서 대기한다. 정상 종료라면 actual 쪽이 `terminate_sync()`로 `_gym_env_event`를 set해 gym 스레드를 깨워야 한다. 그런데 그 호출이 `AttributeError`로 실패(삼켜짐)하므로 **이벤트가 영원히 set되지 않고 gym 스레드가 `wait()`에 걸려 프로세스가 매달린다.**

### 왜 간헐적인가
- 워크로드 종료 방식에 따라 예외 경로가 갈린다: `StopIteration` → 정상완료 경로(`cache.finish()`가 GymProxy로 정상 종료 신호를 보냄, line 322+)로 빠져 hang 안 됨; **`TerminateGymProxy` → 위 버그 경로(298–315)**로 hang 위험.
- 또한 actual 스레드가 종료하는 순간 gym 스레드가 실제로 `_gym_env_event.wait()`에 걸려 있어야 hang이 발현된다. 짧은 런(3 ep)은 그 대기 상태에 걸리기 전에 끝나 정상 종료했고, 긴 런(25 ep)은 마지막 teardown에서 대기 상태에 걸려 hang됐다.

---

## 4. 제안 수정 (IcarusGym 저장소에서)

`icarusgym/actual_env.py`의 잘못된 호출을 `terminate_sync()`로 교체하고, 존재하지 않는 `release_lock()`은 제거한다:

```python
if e.args and 'TerminateGymProxy' in e.args[0]:
    logger.info('Terminating IcarusGym.')
    # EnvProxy는 lock이 아니라 Event 기반. terminate_sync()가 _gym_env_event를 set해
    # _sync_gym_env()의 wait()에 걸린 gym 스레드를 깨운다.
    try:
        ActualEnv.env_proxy.terminate_sync()
        logger.info('gym env event set successfully (terminate_sync)')
    except Exception as term_e:
        logger.warning(f'Error during terminate_sync: {term_e}')
    logger.info('Returning results...')
    return collector.results()
else:
    logger.error(traceback.format_exc())
    ActualEnv.env_proxy.terminate_sync()   # try/except 없이 남겨둔 두 호출도 교체
    exit(1)
```

**검증 방법**: dehghan_fifo를 20+ 에피소드로 돌려 `Returning results...` 이후 정상 종료(exit 0)되는지, 위 두 WARNING이 사라지는지 확인.

---

## 5. 부차적 권고

1. **버전 드리프트 정리**: 시스템에 gymproxy 사본이 최소 3개 있고 API가 조금씩 다르다.
   - 런타임 사용: `/home/labry/git/GymProxy/gymproxy/` (`terminate_sync` 있음, `release_lock`/`set_gym_env_event` 없음)
   - IcarusGym 내부 venv: `/home/labry/git/IcarusGym/vig/lib/python3.11/site-packages/gymproxy/` (마찬가지)
   - `actual_env.py`의 호출은 **어느 사본과도 일치하지 않는다.** GymProxy를 한 버전으로 고정(설치)하고 caller를 그 API에 맞추는 것을 권장.
2. **`else` 분기(line 316–320)의 무방비 호출**: 예기치 못한 예외 시 `release_lock()`이 `try/except` 없이 실행돼 원래 traceback을 가리는 2차 `AttributeError`를 낸다. `terminate_sync()`로 교체.
3. **`@singleton` 함정**: `GymProxy/gymproxy/env_proxy.py`의 `EnvProxy`는 `@singleton`으로 감싸여 있어 `EnvProxy`라는 이름이 팩토리 함수다. `hasattr(EnvProxy, 'terminate_sync')`는 **False**를 반환한다(클래스가 아니라 함수를 검사). 메서드 존재 확인은 **인스턴스**(`ActualEnv.env_proxy`)로 해야 한다.
4. **스레드풀 정리(선택)**: `EnvProxy`가 `ThreadPoolExecutor(max_workers=1)`를 들고 있으므로, 종료 시 `close_actual_env()`/풀 shutdown 경로도 함께 점검하면 잔여 스레드/리소스 누수를 줄일 수 있다.

---

## 6. 참고 (이 문서의 근거)
- caller: `IcarusGym/icarusgym/actual_env.py:298-320`
- 런타임 EnvProxy: `GymProxy/gymproxy/env_proxy.py` (`terminate_sync`:172, `_sync_gym_env`:191, `_gym_env_event.wait()`:199, `@singleton`:20)
- 관찰 맥락: dehghan-cache `fix/dehghan-p0-bugs` 브랜치의 BUG-1 A/B 검증 런(dehghan_fifo, N=100). npz 결과는 정상, teardown만 hang. dehghan-cache 코드 수정과 무관.
