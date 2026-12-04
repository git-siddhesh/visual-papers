"""Reference calculations for the explainer; no model or benchmark execution."""

import json
import math
from fractions import Fraction as F
from itertools import product


def shapes():
    B, L, G, D, V, n, r = 1, 12, 7, 2560, 151936, 5, 256
    return {"context_concat": [B, L, n * D], "raw_logits": [B, G, V],
            "query": [B, 32, G, 128], "key_value": [B, 8, L + G, 128],
            "markov_parameters": 2 * V * r, "confidence_input": [B, G, D + r],
            "draft_input_ids": [B, G],
            "verifier": {length: {"ids": [B, length + 1], "draft_q": [B, length, V] if length else None,
                                  "target_p": [B, length + 1, V]} for length in (0, G)}}


def speculative():
    p, q = (F(7, 10), F(3, 10)), (F(1, 2), F(1, 2))
    accept = [min(pi, qi) for pi, qi in zip(p, q)]
    residual = [max(0, pi - qi) for pi, qi in zip(p, q)]
    law = [a + float(r) for a, r in zip(accept, residual)]
    bad = [q[0] + q[1] * p[0], q[1] * p[1]]
    assert law == [float(x) for x in p] and bad != list(p)
    return {"accept_mass": accept, "residual_mass": residual, "emitted": law, "peeked": bad}


def appendix_admission():
    c1 = F(4, 5)
    sps = (F(1), F(1, 2), F(9, 20))
    branches = {}
    for token, c2 in (("A", F(9, 10)), ("B", F(0))):
        throughputs = [sps[0], (1 + c1) * sps[1], (1 + c1 + c1 * c2) * sps[2]]
        assert throughputs[1] < throughputs[0]
        branches[token] = {"throughputs": throughputs, "retrospective": max(range(3), key=throughputs.__getitem__),
                           "first_stop": 0}
    assert branches["A"]["retrospective"] == 2 and branches["B"]["retrospective"] == 0
    mass_a = F(1, 2) * 1 + F(1, 2) * F(7, 10)
    assert mass_a == F(17, 20)
    return {"branches": branches, "target_first_token_a": F(7, 10), "peeked_first_token_a": mass_a}


def allocate():
    conf = [[F(9, 10), F(4, 5), F(7, 10)], [F(4, 5), F(1, 2), F(1, 10)]]
    increments = [(row[0], row[0] * row[1], row[0] * row[1] * row[2]) for row in conf]
    ranking = sorted([(v, r, k) for r, row in enumerate(increments) for k, v in enumerate(row)],
                     key=lambda x: (-x[0], x[1], x[2]))
    choices = {}
    for budget in range(7):
        lengths = [0, 0]
        for _, req, j in ranking[:budget]:
            assert lengths[req] == j
            lengths[req] += 1
        expected = 2 + sum(sum(row[:use]) for row, use in zip(increments, lengths))
        brute = max(2 + sum(sum(row[:use]) for row, use in zip(increments, candidate))
                    for candidate in product(range(4), repeat=2) if sum(candidate) == budget)
        assert expected == brute
        choices[budget] = {"prefix_lengths": lengths, "expected_emitted": expected}
    return choices


def image_reference():
    abar = [1., .95, .75, .48, .23, .065, .003]
    cell = 10
    outline = [(.65 if 1 <= i <= 6 and 1 <= j <= 6 and (i in (1, 6) or j in (1, 6)) else -.65)
               for i, j in product(range(8), repeat=2)]
    cross = [(.65 if i == j or i + j == 7 else -.65) for i, j in product(range(8), repeat=2)]

    def gaussian(seed):
        samples = []
        for _ in range(64):
            u = (1664525 * seed + 1013904223) % (2 ** 32)
            seed = (1664525 * u + 1013904223) % (2 ** 32)
            samples.append(math.sqrt(-2 * math.log((u + .5) / (2 ** 32))) *
                           math.cos(math.tau * (seed + .5) / (2 ** 32)))
        return samples

    def conditional_clean(noisy, retention):
        scale = math.sqrt(retention)
        distance = lambda proto: sum((x - scale * p) ** 2 for x, p in zip(noisy, proto))
        log_odds = (distance(cross) - distance(outline)) / (2 * (1 - retention))
        # Stable logistic on both signs, independently of the JS softmax.
        weight = 1 / (1 + math.exp(-log_odds)) if log_odds >= 0 else math.exp(log_odds) / (1 + math.exp(log_odds))
        return [weight * a + (1 - weight) * b for a, b in zip(outline, cross)]

    eps = gaussian(15)
    retention = abar[-1]
    xt = [math.sqrt(retention) * x + math.sqrt(1 - retention) * z for x, z in zip(outline, eps)]
    estimate = conditional_clean(xt, retention)
    guess = [(x - math.sqrt(retention) * z) / math.sqrt(1 - retention) for x, z in zip(xt, estimate)]
    mse = sum((x - y) ** 2 for x, y in zip(guess, eps)) / 64
    seeds = {}
    for seed in (27, 71, 101):
        x = gaussian(seed)
        cells = [x[cell]]
        for t in range(6, 0, -1):
            a, prev = abar[t], abar[t - 1]
            coef = a / prev
            beta = 1 - coef
            variance = beta * (1 - prev) / (1 - a)
            post = conditional_clean(x, a)
            # DDPM Eq. 7 mean in terms of x_0 and x_t, not the epsilon form in JS.
            clean_coeff = math.sqrt(prev) * beta / (1 - a)
            noisy_coeff = math.sqrt(coef) * (1 - prev) / (1 - a)
            x = [clean_coeff * clean + noisy_coeff * noisy + math.sqrt(variance) * noise
                 for clean, noisy, noise in zip(post, x, gaussian(seed + 65537 * t))]
            cells.append(x[cell])
        seeds[seed] = cells
    assert seeds[27][-1] < 0 < seeds[71][-1]
    return {"cell": cell, "train_t6": {"x": xt[cell], "eps": eps[cell], "estimate": estimate[cell], "mse": mse},
            "samples": seeds}


def mixer_reference():
    rows = []
    for p, g, w, b, steps in ((8, 8, 4, 4, 3), (4, 10, 6, 4, 3), (64, 0, 4, 4, 1),
                              (128, 0, 4, 4, 1), (64, 12, 16, 8, 6)):
        dense = sum(k <= q for q, k in product(range(p, p + g), range(p + g)))
        local = sum(0 <= q - k < w for q, k in product(range(p, p + g), range(p + g)))
        block_pairs = sum(k < min(p + g, p + ((q - p) // b + 1) * b)
                          for q, k in product(range(p, p + g), range(p + g)))
        blocks = len(range(0, g, b))
        rows.append({"inputs": [p, g, w, b, steps], "dense": dense, "local": local,
                     "full": steps * len(list(product(range(p + g), repeat=2))),
                     "block": steps * block_pairs, "blockCommit": block_pairs, "blocks": blocks,
                     "blockPasses": steps * blocks, "recurrentUpdates": g})
    return rows


def results():
    alpha, sigma, x0, eps = 0.8, 0.6, 2, -1
    xt = alpha * x0 + sigma * eps
    xhat = (xt - sigma * -0.5) / alpha
    assert abs(xt - 1) < 1e-9 and abs(xhat - 1.625) < 1e-9
    reveal = 1 - F(1, 2) / F(3, 4)
    assert reveal == F(1, 3)
    return {"scope": "toy/derived arithmetic only", "noising": {"xt": xt, "xhat": xhat},
            "mask_reveal_probability": reveal, "speculative": speculative(), "appendix_admission": appendix_admission(),
            "allocation": allocate(), "config_shapes": shapes(),
            "pixel": image_reference(),
            "text_grid": {"weighted_loss_at_full_mask": math.log(2) / 2,
                          "reveal_probabilities": [F(1, 4), F(1, 3), F(1, 2), 1],
                          "final": ["the", "fan", "is", "off"]},
            "mixer_work": mixer_reference()}


if __name__ == "__main__":
    print(json.dumps(results(), default=float, indent=2))
