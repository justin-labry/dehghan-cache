# Dehghan-Cache on IcarusGym — high-level architecture

Unlike RL-Cache (offline-trained NN), Dehghan's algorithm runs **online**: the
`DehghanCachePolicy` adjusts per-content TTL by stochastic gradient on a utility
function (primal / dual / primal-dual) as requests stream through IcarusGym, with
a Lagrange multiplier (alpha) and optional elastic cache size updated per batch.
A separate **numerical analytical solver** computes the utility-optimal hit
probabilities for the same weights/sizes; the plots compare the online simulation
against this ground truth (the online control should converge to it). Paste into
mermaid.ai.

검증: 2026-07-12, 소스(`dehghan_cache/`, IcarusGym, GymProxy) 대조 + 실행 trace로 확인.

```mermaid
flowchart TB
    WL[("IcarusGym workload<br/>Zipf requests: content, size, time")]

    subgraph SIM["1) Online simulation in IcarusGym — inverted, blocking control"]
        direction TB
        IG["Icarus + IcarusGymLce strategy + ICARUSGYM_TTL TtlCache<br/>pulls action per request via get_action<br/>(GymProxy EnvProxy = thread-sync bridge)"]
        POL["DehghanCachePolicy.compute_actions<br/>(called per request, batch size 1)"]
        LAM["estimate arrival rate lambda<br/>inter-arrival / arrival-rate / zipf<br/>+ weight preprocess: none / lambda-as-w / lambda-weighted"]
        CTRL["utility u' and inverse, storage cost c'<br/>primal / dual / primal-dual TTL update<br/>state per content: ws, ss, hs, rs, ts, ks"]
        BATCH["learn_on_batch (per complete-episodes batch):<br/>alpha = max(0, alpha + gamma*(b_c - b)) — once per batch<br/>elastic B* recompute if is_elastic_b (b_update_interval)"]
        IG -->|"obs: env_time, content_id, w, size, rem_ttl, hit"| POL
        POL --> LAM --> CTRL
        CTRL -->|"action: ttl_i, cache_size = B*"| IG
        CTRL -. per batch .-> BATCH
        BATCH -. updates alpha and B-star .-> CTRL
    end

    subgraph NUM["2) Numerical analytical solver — ground truth"]
        direction TB
        ALPHA["compute_alpha: root-find alpha<br/>so that sum of s * inverse-u'(alpha*s) = b"]
        HP["compute_hit_probs: utility-driven<br/>+ baselines: lfu, lru, fifo, prop-fair,<br/>min-potential-delay, max-min-fair"]
        ALPHA --> HP
    end

    SIMRES[("simulation NPZ<br/>per-content hit prob (callbacks,<br/>on_episode_end -> np.savez)")]
    NUMRES[("numerical NPZ<br/>per-content hit prob")]
    PLOT["plots: per-content hit probability<br/>simulation vs numerical"]

    WL --> IG
    IG --> SIMRES
    HP --> NUMRES
    SIMRES --> PLOT
    NUMRES --> PLOT
    SIMRES -. converges to optimum .- NUMRES

    classDef store fill:#eef,stroke:#88a,color:#000;
    class WL,SIMRES,NUMRES store;
```
