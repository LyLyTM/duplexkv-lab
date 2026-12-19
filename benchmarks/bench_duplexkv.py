"""Benchmark tables for duplexkv-lab (toy simulation, not paper numbers).

Default session: T=1600 frames, 2 tokens/frame, budget B=128 tokens,
silence 55% per channel, decisive content quiet (quiet=0.85), 80% of
answer value on the user channel, novelty rho=0.6, 80 questions needing
3 past content tokens each.  Means over 6 seeds unless stated.
"""
import time

import numpy as np

from duplexkv_lab.core import (FEATURE_NAMES, exact_oracle_answer, gen_trace,
                               learn_gate, simulate, spearman)

SEEDS = range(6)
B = 128


def traces(**kw):
    return [gen_trace(s, **kw) for s in SEEDS]


def ans(trs, policy, budget=B, **kw):
    return float(np.mean([simulate(tr, policy, budget, seed=i, **kw)["answer"]
                          for i, tr in enumerate(trs)]))


def row(label, vals):
    print(f"{label:34s}" + "".join(f"{v:9.3f}" for v in vals))


def main():
    t0 = time.time()
    base = traces()

    print("== 1. Budget sweep (answer fraction) ==")
    print(f"{'policy':34s}" + "".join(f"{b:9d}" for b in [32, 64, 128, 256, 512]))
    for pol in ["sliding", "h2o", "silence_first", "hand_gate", "belady",
                "value_oracle"]:
        row(pol, [ans(base, pol, b) for b in [32, 64, 128, 256, 512]])
    row("exact_oracle (3 seeds)",
        [float(np.mean([exact_oracle_answer(tr, b) for tr in base[:3]]))
         for b in [32, 64, 128, 256, 512]])

    print("\n== 2. Session length T (B=128, questions scale with T) ==")
    print(f"{'policy':34s}" + "".join(f"{t:9d}" for t in [400, 800, 1600, 3200]))
    for pol in ["sliding", "h2o", "silence_first", "hand_gate", "belady"]:
        row(pol, [ans(traces(T=t, n_queries=t // 20), pol)
                  for t in [400, 800, 1600, 3200]])

    print("\n== 3. Silence fraction (both channels) ==")
    print(f"{'policy':34s}" + "".join(f"{p:9.2f}" for p in [0.2, 0.55, 0.8, 0.9]))
    for pol in ["sliding", "h2o", "silence_first", "hand_gate"]:
        row(pol, [ans(traces(p_sil_user=p, p_sil_agent=p), pol)
                  for p in [0.2, 0.55, 0.8, 0.9]])

    print("\n== 4. Decisive-token quietness (salience suppression) ==")
    print(f"{'policy':34s}" + "".join(f"{q:9.2f}" for q in [0.0, 0.5, 0.85, 1.0]))
    for pol in ["sliding", "attn", "h2o", "hand_gate"]:
        row(pol, [ans(traces(quiet=q), pol) for q in [0.0, 0.5, 0.85, 1.0]])

    print("\n== 5. H2O recent-window fraction / attention tau ==")
    row("h2o recent_frac", [ans(base, "h2o", recent_frac=f)
                            for f in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]])
    print("   recent_frac = 0, .1, .25, .5, .75, 1.0")
    row("h2o tau_attn (recent .25)", [ans(base, "h2o", tau_attn=t)
                                      for t in [15, 30, 60, 120, 480]])
    print("   tau_attn = 15, 30, 60, 120, 480")
    row("attn tau_attn", [ans(base, "attn", tau_attn=t)
                          for t in [15, 30, 60, 120, 480]])

    print("\n== 6. Gate training objective: answer vs loss proxy ==")
    train = [gen_trace(100 + s, T=1000, n_queries=50) for s in range(3)]
    w_ans = learn_gate(train, B, objective="answer", rounds=40)
    w_loss = learn_gate(train, B, objective="loss", rounds=40)
    print("weights answer-gate:", dict(zip(FEATURE_NAMES, np.round(w_ans, 2))))
    print("weights loss-gate:  ", dict(zip(FEATURE_NAMES, np.round(w_loss, 2))))
    for label, pol, kw in [("sliding", "sliding", {}),
                           ("gate trained on loss", "gate", dict(weights=w_loss)),
                           ("gate trained on answer (JET)", "gate",
                            dict(weights=w_ans)),
                           ("hand_gate", "hand_gate", {}),
                           ("kind_oracle", "kind_oracle", {}),
                           ("value_oracle", "value_oracle", {})]:
        r = [simulate(tr, pol, B, **kw) for tr in base]
        print(f"{label:34s} answer {np.mean([x['answer'] for x in r]):.3f}  "
              f"loss_retained {np.mean([x['loss_retained'] for x in r]):.3f}")
    rng = np.random.default_rng(7)
    pts = []
    for _ in range(24):
        w = rng.normal(0, 1.2, len(FEATURE_NAMES))
        r = [simulate(tr, "gate", B, weights=w) for tr in base[:3]]
        pts.append((np.mean([x["loss_retained"] for x in r]),
                    np.mean([x["answer"] for x in r])))
    print(f"Spearman(loss_retained, answer) over 24 random gates: "
          f"{spearman([p[0] for p in pts], [p[1] for p in pts]):.3f}")

    print("\n== 7. Value share on user channel / channel budget split ==")
    print(f"{'policy':34s}" + "".join(f"{p:9.2f}" for p in [0.5, 0.8, 0.95]))
    for label, pol, kw in [("sliding", "sliding", {}),
                           ("split user .50", "sliding",
                            dict(channel_split=0.5)),
                           ("split user .75", "sliding",
                            dict(channel_split=0.75)),
                           ("split user .90", "sliding",
                            dict(channel_split=0.9)),
                           ("hand_gate", "hand_gate", {})]:
        row(label, [ans(traces(user_value_share=p), pol, **kw)
                    for p in [0.5, 0.8, 0.95]])

    print("\n== 8. Question delay kernel ==")
    print(f"{'policy':34s}" + "".join(f"{d:>9s}"
                                       for d in ["recent", "power", "uniform", "old"]))
    for pol in ["sliding", "h2o", "silence_first", "hand_gate", "belady"]:
        row(pol, [ans(traces(delay=d), pol)
                  for d in ["recent", "power", "uniform", "old"]])

    print("\n== 9. Novelty observability rho (gate ceiling) ==")
    print(f"{'policy':34s}" + "".join(f"{r:9.2f}" for r in [0.0, 0.3, 0.6, 0.9]))
    for pol in ["hand_gate", "silence_first", "value_oracle"]:
        row(pol, [ans(traces(novelty_rho=r), pol) for r in [0.0, 0.3, 0.6, 0.9]])

    print("\n== 10. Kind-observation noise (speechiness sigma) ==")
    row("hand_gate", [ans(traces(obs_noise=s), "hand_gate")
                      for s in [0.0, 0.7, 1.5, 3.0]])
    print("   sigma = 0, 0.7, 1.5, 3.0")

    print("\n== 11. Distribution shift (answer-gate trained on default) ==")
    for label, kw in [("default", {}),
                      ("silence .85", dict(p_sil_user=0.85, p_sil_agent=0.85)),
                      ("value flips to agent .2", dict(user_value_share=0.2)),
                      ("decisive loud quiet=0", dict(quiet=0.0))]:
        trs = traces(**kw)
        print(f"{label:34s} gate {ans(trs, 'gate', weights=w_ans):.3f}  "
              f"hand {ans(trs, 'hand_gate'):.3f}  "
              f"sliding {ans(trs, 'sliding'):.3f}")

    print("\n== 12. Eviction granularity / period (hand_gate) ==")
    r = [simulate(tr, "hand_gate", B) for tr in base]
    print(f"{'per-token, every frame':34s} answer "
          f"{np.mean([x['answer'] for x in r]):.3f} peak "
          f"{np.mean([x['peak_cache'] for x in r]):.0f}")
    r = [simulate(tr, "hand_gate", B, pair_evict=True) for tr in base]
    print(f"{'frame-pair eviction':34s} answer "
          f"{np.mean([x['answer'] for x in r]):.3f} peak "
          f"{np.mean([x['peak_cache'] for x in r]):.0f}")
    for period in [4, 16, 64]:
        r = [simulate(tr, "hand_gate", B, evict_period=period) for tr in base]
        print(f"{'evict every ' + str(period) + ' frames':34s} answer "
              f"{np.mean([x['answer'] for x in r]):.3f} peak "
              f"{np.mean([x['peak_cache'] for x in r]):.0f}")

    print("\n== 13. Exact oracle vs Belady (T=400) ==")
    small = traces(T=400, n_queries=40)
    print(f"{'policy':34s}" + "".join(f"{b:9d}" for b in [16, 32, 64, 128]))
    row("exact_oracle", [float(np.mean([exact_oracle_answer(tr, b)
                                        for tr in small]))
                         for b in [16, 32, 64, 128]])
    for pol in ["belady", "hand_gate", "sliding"]:
        row(pol, [ans(small, pol, b) for b in [16, 32, 64, 128]])

    print("\n== 14. Burstiness of speaking (Markov on/off) ==")
    print(f"{'policy':34s}" + "".join(f"{b:9.2f}" for b in [0.0, 0.5, 0.9]))
    for pol in ["sliding", "h2o", "silence_first", "hand_gate"]:
        row(pol, [ans(traces(burstiness=b), pol) for b in [0.0, 0.5, 0.9]])

    print("\n== 15. Tokens needed per question k (answer / all-or-nothing) ==")
    for k in [1, 3, 6]:
        trs = traces(k_need=k)
        cells = []
        for pol in ["sliding", "hand_gate", "belady"]:
            r = [simulate(tr, pol, B) for tr in trs]
            cells.append(f"{pol} {np.mean([x['answer'] for x in r]):.3f}/"
                         f"{np.mean([x['answer_all'] for x in r]):.3f}")
        print(f"k={k}: " + "  ".join(cells))

    print(f"\nTotal benchmark time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
