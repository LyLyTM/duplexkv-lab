import itertools
import unittest

import numpy as np

from duplexkv_lab.core import (CON, SIL, USER, cum_attention,
                               exact_oracle_answer, gen_trace, learn_gate,
                               simulate, spearman)


class TestTrace(unittest.TestCase):
    def test_shapes_and_channels(self):
        tr = gen_trace(0, T=200)
        self.assertEqual(tr.n, 400)
        self.assertTrue((tr.channel[0::2] == USER).all())
        self.assertTrue((tr.birth[0::2] == np.arange(200)).all())

    def test_queries_need_past_content(self):
        tr = gen_trace(1)
        for t, need in tr.queries:
            self.assertTrue((tr.birth[need] < t).all())
            self.assertTrue((tr.kind[need] == CON).all())

    def test_deterministic_seed(self):
        a, b = gen_trace(3), gen_trace(3)
        self.assertTrue((a.kind == b.kind).all())
        self.assertTrue(np.allclose(a.value, b.value))

    def test_silence_fraction_roughly_matches(self):
        tr = gen_trace(0, T=4000, p_sil_user=0.8, p_sil_agent=0.8)
        self.assertAlmostEqual((tr.kind == SIL).mean(), 0.8, delta=0.03)

    def test_cum_attention_saturates(self):
        tr = gen_trace(0)
        idx = np.array([10, 100])
        early = cum_attention(tr, idx, 200, tau=120.0)
        late = cum_attention(tr, idx, 5000, tau=120.0)
        self.assertTrue((late >= early).all())
        self.assertTrue(np.allclose(late, tr.salience[idx] * 120.0, rtol=1e-6))


class TestPolicies(unittest.TestCase):
    def setUp(self):
        self.tr = gen_trace(0)

    def test_budget_respected(self):
        r = simulate(self.tr, "hand_gate", 128)
        self.assertLessEqual(len(r["final_idx"]), 128)
        self.assertLessEqual(r["peak_cache"], 130)

    def test_sliding_keeps_last_budget_tokens(self):
        r = simulate(self.tr, "sliding", 128)
        self.assertTrue((r["final_idx"] == np.arange(self.tr.n - 128,
                                                      self.tr.n)).all())

    def test_attn_only_freezes_first_budget_tokens(self):
        # every newborn has zero accumulated attention at eviction time,
        # so pure cumulative-attention eviction never admits new tokens
        r = simulate(self.tr, "attn", 128)
        self.assertTrue((r["final_idx"] == np.arange(128)).all())

    def test_silence_first_drops_all_silence(self):
        r = simulate(self.tr, "silence_first", 128)
        self.assertEqual(r["composition"]["silence"], 0.0)

    def test_kind_oracle_keeps_only_content(self):
        r = simulate(self.tr, "kind_oracle", 128)
        self.assertEqual(r["composition"]["content"], 1.0)

    def test_hand_gate_beats_sliding_and_h2o(self):
        hand = simulate(self.tr, "hand_gate", 128)["answer"]
        self.assertGreater(hand, simulate(self.tr, "sliding", 128)["answer"])
        self.assertGreater(hand, simulate(self.tr, "h2o", 128)["answer"])

    def test_value_oracle_beats_hand_gate_on_average(self):
        vals = [simulate(gen_trace(s), "value_oracle", 128)["answer"]
                - simulate(gen_trace(s), "hand_gate", 128)["answer"]
                for s in range(4)]
        self.assertGreater(np.mean(vals), 0)

    def test_pair_evict_keeps_whole_frames(self):
        r = simulate(self.tr, "hand_gate", 128, pair_evict=True)
        frames, counts = np.unique(r["final_idx"] // 2, return_counts=True)
        self.assertTrue((counts == 2).all())

    def test_channel_split_respects_user_share(self):
        r = simulate(self.tr, "sliding", 128, channel_split=0.75)
        self.assertAlmostEqual(r["composition"]["user"], 0.75, delta=0.03)

    def test_evict_period_raises_peak(self):
        r1 = simulate(self.tr, "hand_gate", 128, evict_period=1)
        r2 = simulate(self.tr, "hand_gate", 128, evict_period=32)
        self.assertGreater(r2["peak_cache"], r1["peak_cache"])


class TestExactOracle(unittest.TestCase):
    def test_exact_is_one_with_huge_budget(self):
        tr = gen_trace(0, T=300, n_queries=20)
        self.assertEqual(exact_oracle_answer(tr, 10000), 1.0)

    def test_exact_matches_brute_force(self):
        tr = gen_trace(2, T=80, n_queries=8, k_need=2)
        budget = 3
        needs = {}
        for t, need in tr.queries:
            for i in need:
                needs.setdefault(int(i), []).append(t)
        items = list(needs.items())
        total = sum(len(v) for v in needs.values())
        best = 0
        for r in range(len(items) + 1):
            for subset in itertools.combinations(items, r):
                occ = np.zeros(tr.T + 1, dtype=int)
                for i, ts in subset:
                    occ[tr.birth[i]:max(ts) + 1] += 1
                if occ.max() <= budget:
                    best = max(best, sum(len(ts) for _, ts in subset))
        self.assertAlmostEqual(exact_oracle_answer(tr, budget),
                               best / total, places=9)

    def test_belady_below_exact(self):
        # admission is compulsory and evicted tokens cannot be reloaded,
        # so Belady is not the oracle in this setting
        gaps = []
        for s in range(4):
            tr = gen_trace(s, T=400, n_queries=40)
            gaps.append(exact_oracle_answer(tr, 32)
                        - simulate(tr, "belady", 32)["answer"])
        self.assertGreater(np.mean(gaps), 0.1)


class TestGateLearning(unittest.TestCase):
    def test_answer_gate_learns_better_than_recency(self):
        train = [gen_trace(100 + s, T=800, n_queries=40) for s in range(2)]
        w = learn_gate(train, 128, objective="answer", rounds=25)
        learned = np.mean([simulate(tr, "gate", 128, weights=w)["answer"]
                           for tr in train])
        sliding = np.mean([simulate(tr, "sliding", 128)["answer"]
                           for tr in train])
        self.assertGreater(learned, sliding + 0.2)

    def test_loss_gate_sacrifices_answer(self):
        train = [gen_trace(100 + s, T=800, n_queries=40) for s in range(2)]
        w_loss = learn_gate(train, 128, objective="loss", rounds=25)
        w_ans = learn_gate(train, 128, objective="answer", rounds=25)
        a_loss = np.mean([simulate(tr, "gate", 128, weights=w_loss)["answer"]
                          for tr in train])
        a_ans = np.mean([simulate(tr, "gate", 128, weights=w_ans)["answer"]
                         for tr in train])
        self.assertLess(a_loss, a_ans - 0.2)

    def test_spearman_known_values(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [30, 20, 10]), -1.0)


if __name__ == "__main__":
    unittest.main()
