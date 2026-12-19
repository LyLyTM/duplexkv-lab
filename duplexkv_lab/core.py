"""Toy simulation of KV-cache eviction in full-duplex speech (DuplexKV).

Model
-----
A full-duplex session runs for T frames.  Every frame appends TWO tokens to
the KV cache -- one user-channel, one agent-channel -- including silence, so
the cache grows with session length no matter who is talking.  Each token
has a kind (silence / filler / content), a hidden *value* (how much future
answers depend on it), a *salience* (how much attention it attracts while
alive), an observable *novelty* proxy correlated with value, and a
*predictability* (how much keeping it helps next-token prediction).

Periodically the conversation asks a question whose answer needs k specific
past content tokens, sampled with probability proportional to value times a
delay kernel over age.  The answer score is the fraction of needed tokens
still in cache (plus an all-or-nothing variant).  A next-token-loss proxy
rewards keeping recent, predictable tokens (silence rhythm, the agent's own
planned speech) -- deliberately *not* the same tokens answers need, which is
the mechanism DuplexKV (arXiv:2612.29415) reports: next-token loss tracks
answer quality under eviction poorly, so their JET stage fine-tunes the gate
on judged answers instead.

Policies keep a fixed budget of B tokens, evicting after every frame:
sliding window (LRU), random, H2O (cumulative attention + recent window),
attention-only, silence-first-then-LRU, a learned linear gate over
observable features trained either on the loss proxy or on answer reward
(JET-style), hand-weighted gate, kind-oracle, value-oracle, channel-split
sliding, frame-pair eviction, and Belady (evict farthest next use).  An
exact oracle for small traces is computed by min-cost flow (weighted
k-track interval scheduling: a token retained from birth to its use
occupies one slot), which validates how close Belady is to optimal here.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

SIL, FIL, CON = 0, 1, 2
USER, AGENT = 0, 1


@dataclass
class Trace:
    T: int
    birth: np.ndarray        # frame index per token, shape (2T,)
    channel: np.ndarray      # USER / AGENT
    kind: np.ndarray         # SIL / FIL / CON
    value: np.ndarray        # hidden future-answer value
    salience: np.ndarray     # attention attracted while alive
    novelty: np.ndarray      # observable proxy correlated with log value
    predict: np.ndarray      # next-token-prediction benefit of keeping
    queries: list            # list of (t, needed token indices array)
    next_use: np.ndarray     # first query time needing the token (inf if none)
    use_times: np.ndarray    # padded (n, max_uses) query times, inf padded
    speech: np.ndarray       # observable speechiness score (noisy kind)
    loud: np.ndarray         # observable log-salience (noisy)
    use_weight: np.ndarray   # total query weight needing the token
    params: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.birth)


def gen_trace(seed: int, T: int = 1600, p_sil_user: float = 0.55,
              p_sil_agent: float = 0.55, p_content: float = 0.35,
              decisive_frac: float = 0.06, quiet: float = 0.85,
              user_value_share: float = 0.8, novelty_rho: float = 0.6,
              n_queries: int = 80, k_need: int = 3,
              delay: str = "uniform", query_start_frac: float = 0.25,
              burstiness: float = 0.0, obs_noise: float = 0.7) -> Trace:
    """Generate one full-duplex session trace.

    Speaking is bursty when burstiness > 0: each channel has a two-state
    Markov chain whose silence probability is modulated by the state, with
    the marginal silence rate kept near p_sil_*.  Content tokens are
    'decisive' with probability decisive_frac: much higher value, and --
    with strength `quiet` in [0, 1] -- much lower salience (the whispered
    name/number that decides a later answer, vs loud filler).
    """
    rng = np.random.default_rng(seed)
    n = 2 * T
    birth = np.repeat(np.arange(T), 2)
    channel = np.tile([USER, AGENT], T)
    kind = np.zeros(n, dtype=int)
    for c, p_sil in ((USER, p_sil_user), (AGENT, p_sil_agent)):
        idx = np.where(channel == c)[0]
        if burstiness > 0:
            # two-state chain: P(stay) high; silence prob differs by state
            state = np.zeros(T, dtype=int)
            stay = 0.5 + 0.5 * burstiness
            flips = rng.random(T) > stay
            state[1:] = np.cumsum(flips[1:]) % 2
            p_lo = max(0.02, p_sil - 0.45 * burstiness)
            p_hi = min(0.98, p_sil + 0.45 * burstiness)
            p_sil_t = np.where(state == 0, p_hi, p_lo)
            sil = rng.random(T) < p_sil_t
        else:
            sil = rng.random(T) < p_sil
        con = (~sil) & (rng.random(T) < p_content)
        k = np.where(sil, SIL, np.where(con, CON, FIL))
        kind[idx] = k
    is_con = kind == CON
    decisive = is_con & (rng.random(n) < decisive_frac)
    # value: content only; decisive >> ordinary; user side carries most of it
    value = np.zeros(n)
    base = np.exp(rng.normal(0.0, 0.7, n))
    value[is_con] = base[is_con]
    value[decisive] *= 25.0
    w_user = user_value_share / max(1e-9, 1.0 - user_value_share)
    value = value * np.where(channel == USER, math.sqrt(w_user),
                             1.0 / math.sqrt(w_user))
    # salience: filler loud, silence faint, decisive quieter as `quiet` -> 1
    salience = np.exp(rng.normal(0.0, 0.5, n))
    salience = salience * np.where(kind == SIL, 0.02,
                                   np.where(kind == FIL, 1.3, 1.0))
    salience[decisive] *= (1.0 - 0.92 * quiet)
    # novelty: observable, correlation novelty_rho with log value (content)
    lv = np.log1p(value)
    lv_z = (lv - lv.mean()) / (lv.std() + 1e-9)
    novelty = novelty_rho * lv_z + math.sqrt(max(0.0, 1 - novelty_rho ** 2)) \
        * rng.normal(0.0, 1.0, n)
    novelty = novelty + np.where(kind == SIL, -1.5, 0.0)
    # predictability: silence rhythm and agent's own speech help next-token
    predict = np.where(kind == SIL, 1.0, np.where(kind == FIL, 0.7, 0.25))
    predict = predict * np.where(channel == AGENT, 1.6, 0.7)
    predict = predict * np.exp(rng.normal(0.0, 0.2, n))

    speech = np.where(kind == SIL, -1.2, np.where(kind == FIL, 0.2, 1.0)) \
        + rng.normal(0.0, obs_noise, n)
    loud = np.log(salience) + rng.normal(0.0, 0.3, n)

    # queries: need k past content tokens, prob ~ value * delay kernel(age)
    queries = []
    next_use = np.full(n, np.inf)
    use_weight = np.zeros(n)
    t0 = int(T * query_start_frac)
    q_times = np.sort(rng.integers(t0, T, size=n_queries))
    con_idx = np.where(is_con)[0]
    for t in q_times:
        past = con_idx[birth[con_idx] < t]
        if len(past) < k_need:
            continue
        age = t - birth[past]
        if delay == "uniform":
            kern = np.ones(len(past))
        elif delay == "recent":
            kern = np.exp(-age / (0.08 * T))
        elif delay == "old":
            kern = age / T
        elif delay == "power":
            kern = 1.0 / (1.0 + age / 50.0)
        else:
            raise ValueError(delay)
        p = value[past] * kern
        p = p / p.sum()
        need = rng.choice(past, size=k_need, replace=False, p=p)
        queries.append((int(t), need))
        for i in need:
            next_use[i] = min(next_use[i], t)
            use_weight[i] += 1.0
    max_uses = max(1, int(use_weight.max()))
    use_times = np.full((n, max_uses), np.inf)
    seen = np.zeros(n, dtype=int)
    for t, need in queries:
        for i in need:
            use_times[i, seen[i]] = t
            seen[i] += 1
    return Trace(T=T, birth=birth, channel=channel, kind=kind, value=value,
                 salience=salience, novelty=novelty, predict=predict,
                 queries=queries, next_use=next_use, use_weight=use_weight,
                 use_times=use_times, speech=speech, loud=loud,
                 params=dict(p_sil_user=p_sil_user, p_sil_agent=p_sil_agent,
                             quiet=quiet, user_value_share=user_value_share))


def cum_attention(tr: Trace, idx: np.ndarray, t: int, tau: float = 120.0):
    """Cumulative attention received by tokens idx up to time t.

    Attention rate decays exponentially with age; salience scales it.
    Closed form of salience * integral_0^age exp(-a/tau) da.
    """
    age = np.maximum(t - tr.birth[idx], 0)
    return tr.salience[idx] * tau * (1.0 - np.exp(-age / tau))


def gate_features(tr: Trace, idx: np.ndarray, t: int) -> np.ndarray:
    """Observable features for the learned gate, shape (len(idx), 7).

    Kind is NOT observable exactly: the gate sees a noisy speechiness
    score and noisy loudness, as a real gate sees hidden states.
    """
    age = np.maximum(t - tr.birth[idx], 0).astype(float)
    return np.column_stack([
        np.ones(len(idx)),
        (tr.channel[idx] == USER).astype(float),
        tr.speech[idx],
        tr.novelty[idx],
        np.log1p(cum_attention(tr, idx, t)) / 5.0,
        np.exp(-age / 200.0),
        tr.loud[idx],
    ])


FEATURE_NAMES = ["bias", "user", "speechiness", "novelty",
                 "log_cum_attn", "recency", "loudness"]


def _scores(policy: str, tr: Trace, idx: np.ndarray, t: int, rng,
            kw: dict) -> np.ndarray:
    """Higher = keep.  idx are the currently cached token indices."""
    age = (t - tr.birth[idx]).astype(float)
    if policy == "sliding":
        return -age
    if policy == "random":
        return rng.random(len(idx))
    if policy == "attn":
        return cum_attention(tr, idx, t, kw.get("tau_attn", 120.0))
    if policy == "h2o":
        recent = kw.get("recent_frac", 0.25) * kw["budget"]
        s = cum_attention(tr, idx, t, kw.get("tau_attn", 120.0))
        # recent window tokens get an unbeatable bonus, ranked by recency
        bonus = np.where(age < recent / 2, 1e6 - age, 0.0)
        return s + bonus
    if policy == "silence_first":
        return np.where(tr.kind[idx] == SIL, -1e6 - age, -age)
    if policy == "kind_oracle":
        return np.where(tr.kind[idx] == CON, 1e6 - age, -age)
    if policy == "value_oracle":
        return tr.value[idx] * np.exp(-age / kw.get("value_tau", 1e9)) \
            + 1e-6 * (-age)
    if policy == "belady":
        # keep soonest next use; never-used evicted first (oldest first)
        future = np.where(tr.use_times[idx] > t, tr.use_times[idx], np.inf)
        nu = future.min(axis=1)
        return np.where(np.isinf(nu), -1e6 - age, -nu)
    if policy == "gate":
        return gate_features(tr, idx, t) @ kw["weights"]
    if policy == "hand_gate":
        w = np.array([0.0, 1.0, 1.5, 1.2, 0.0, 0.5, -0.5])
        return gate_features(tr, idx, t) @ w
    raise ValueError(policy)


def simulate(tr: Trace, policy: str, budget: int, seed: int = 0,
             evict_period: int = 1, pair_evict: bool = False,
             channel_split: float | None = None, **kw) -> dict:
    """Run one session under a policy; return answer/loss/composition."""
    rng = np.random.default_rng(seed)
    kw = dict(kw, budget=budget)
    in_cache = np.zeros(tr.n, dtype=bool)
    cache: list[int] = []
    q_at: dict[int, list] = {}
    for t, need in tr.queries:
        q_at.setdefault(t, []).append(need)
    ans_frac, ans_all, n_q = 0.0, 0.0, 0
    loss_keep, loss_full = 0.0, 0.0
    peak = 0
    for t in range(tr.T):
        for c in (USER, AGENT):
            i = 2 * t + c
            cache.append(i)
            in_cache[i] = True
        peak = max(peak, len(cache))
        if t % evict_period == 0 or t == tr.T - 1:
            idx = np.array(cache, dtype=int)
            if len(idx) > budget:
                if channel_split is not None:
                    keep = []
                    for c, frac in ((USER, channel_split),
                                    (AGENT, 1 - channel_split)):
                        sub = idx[tr.channel[idx] == c]
                        b_c = max(1, int(round(budget * frac)))
                        if len(sub) > b_c:
                            s = _scores("sliding", tr, sub, t, rng, kw)
                            sub = sub[np.argpartition(-s, b_c - 1)[:b_c]]
                        keep.append(sub)
                    idx = np.concatenate(keep)
                elif pair_evict:
                    # evict whole frames: score a frame by its best token
                    frames = idx // 2
                    s = _scores(policy, tr, idx, t, rng, kw)
                    best: dict[int, float] = {}
                    for f, si in zip(frames, s):
                        best[f] = max(best.get(f, -np.inf), si)
                    order = sorted(best, key=lambda f: -best[f])
                    keep_frames = set(order[: budget // 2])
                    idx = idx[np.array([f in keep_frames for f in frames])]
                else:
                    s = _scores(policy, tr, idx, t, rng, kw)
                    idx = idx[np.argpartition(-s, budget - 1)[:budget]]
                in_cache[:] = False
                in_cache[idx] = True
                cache = idx.tolist()
        if t in q_at:
            for need in q_at[t]:
                hit = in_cache[need]
                ans_frac += hit.mean()
                ans_all += float(hit.all())
                n_q += 1
        if t % 50 == 0 and t > 0:
            past = np.arange(2 * t)
            age = t - tr.birth[past]
            w = tr.predict[past] * np.exp(-age / 60.0)
            loss_full += w.sum()
            loss_keep += w[in_cache[past]].sum()
    idx = np.array(cache, dtype=int)
    comp = {name: float((tr.kind[idx] == k).mean())
            for name, k in (("silence", SIL), ("filler", FIL),
                            ("content", CON))}
    comp["user"] = float((tr.channel[idx] == USER).mean())
    return dict(answer=ans_frac / max(n_q, 1), answer_all=ans_all / max(n_q, 1),
                loss_retained=loss_keep / max(loss_full, 1e-9),
                peak_cache=peak, composition=comp, n_queries=n_q,
                final_idx=np.sort(idx))


def learn_gate(traces: list[Trace], budget: int, objective: str = "answer",
               seed: int = 0, rounds: int = 60) -> np.ndarray:
    """Hill-climb linear gate weights on training traces.

    objective='answer' is the JET-style reward (judged answer quality);
    objective='loss' maximises retained next-token-loss benefit.
    """
    rng = np.random.default_rng(seed)
    w = np.zeros(len(FEATURE_NAMES))
    w[5] = 1.0  # start from recency

    def obj(w_):
        vals = [simulate(tr, "gate", budget, weights=w_)[
            "answer" if objective == "answer" else "loss_retained"]
            for tr in traces]
        return float(np.mean(vals))

    best = obj(w)
    step = 1.0
    for _ in range(rounds):
        cand = w.copy()
        dims = rng.choice(len(w), size=2, replace=False)
        cand[dims] += rng.normal(0, step, 2)
        v = obj(cand)
        if v > best:
            w, best = cand, v
        step *= 0.97
    return w


def exact_oracle_answer(tr: Trace, budget: int) -> float:
    """Exact optimum answer fraction via min-cost flow.

    Each needed token retained from birth through its last query occupies
    one cache slot; at most `budget` slots at any time.  Maximising
    retained query weight is weighted k-track interval scheduling, solved
    as min-cost flow on a compressed timeline graph (nodes = event times):
    edge t_i -> t_{i+1} capacity=budget cost 0, token edge birth ->
    last_query+1 capacity 1 cost=-weight.  Note Belady is NOT optimal in
    this setting: admission is compulsory at birth and an evicted token
    can never be reloaded, so keeping the soonest-used tokens can block
    admitting later-born tokens that exact scheduling would prefer.
    """
    needs: dict[int, list[int]] = {}
    for t, need in tr.queries:
        for i in need:
            needs.setdefault(int(i), []).append(t)
    if not needs:
        return 1.0
    total = sum(len(v) for v in needs.values())
    events = sorted({0, tr.T} | {int(tr.birth[i]) for i in needs}
                    | {min(max(ts) + 1, tr.T) for ts in needs.values()})
    pos = {t: j for j, t in enumerate(events)}
    V = len(events)
    graph: list[list[list]] = [[] for _ in range(V)]

    def add(u, v, cap, cost):
        graph[u].append([v, cap, cost, len(graph[v])])
        graph[v].append([u, 0, -cost, len(graph[u]) - 1])

    for j in range(V - 1):
        add(j, j + 1, budget, 0)
    for i, ts in needs.items():
        add(pos[int(tr.birth[i])], pos[min(max(ts) + 1, tr.T)], 1, -len(ts))
    # initial potentials by Bellman-Ford (forward DAG + residual edges)
    pot = [0] * V
    for _ in range(V):
        updated = False
        for u in range(V):
            for e in graph[u]:
                if e[1] > 0 and pot[u] + e[2] < pot[e[0]]:
                    pot[e[0]] = pot[u] + e[2]
                    updated = True
        if not updated:
            break
    flow = 0
    total_cost = 0
    while flow < budget:
        dist = [math.inf] * V
        prev: list[tuple[int, int] | None] = [None] * V
        dist[0] = 0
        pq = [(0, 0)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for ei, e in enumerate(graph[u]):
                if e[1] > 0:
                    nd = d + e[2] + pot[u] - pot[e[0]]
                    if nd < dist[e[0]]:
                        dist[e[0]] = nd
                        prev[e[0]] = (u, ei)
                        heapq.heappush(pq, (nd, e[0]))
        if prev[V - 1] is None:
            break
        for j in range(V):
            if dist[j] < math.inf:
                pot[j] += dist[j]
        v = V - 1
        while v != 0:
            u, ei = prev[v]
            e = graph[u][ei]
            e[1] -= 1
            graph[v][e[3]][1] += 1
            total_cost += e[2]
            v = u
        flow += 1
    return -total_cost / total


def spearman(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])
