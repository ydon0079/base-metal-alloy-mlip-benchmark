"""Generate test IDs and nested label draws for the five fixed splits."""

import argparse
import json
import random
from pathlib import Path

N_TEST, N_LABELS, SEEDS = 2000, [50, 100, 300, 1000], 5


def build(rows, seed=0):
    base = [r for r in rows if r["tier"] in (1, 2)]
    by_id = {r["id"]: r for r in base}
    ids = sorted(by_id)
    rng = random.Random(seed)

    def pick(pool, test, name):
        pool, test = sorted(pool), sorted(test)
        assert not set(pool) & set(test), name
        test = sorted(rng.sample(test, min(N_TEST, len(test))))
        assert len(pool) >= max(N_LABELS), (name, len(pool))
        orders = []
        for s in range(SEEDS):
            o = pool[:]
            random.Random(f"{seed}/{name}/{s}").shuffle(o)
            orders.append(o[: max(N_LABELS)])
        return {"pool_size": len(pool), "test": test, "label_order": orders}

    out = {}
    shuffled = ids[:]
    rng.shuffle(shuffled)
    out["random"] = pick(shuffled[len(ids) // 2 :], shuffled[: len(ids) // 2], "random")
    is_ord = {i for i in ids if by_id[i]["cls"] == "ord"}
    sqs = set(ids) - is_ord
    out["ord2sqs"] = pick(is_ord, sqs, "ord2sqs")
    out["sqs2ord"] = pick(sqs, is_ord, "sqs2ord")
    binary = {i for i in ids if by_id[i]["binary"]}
    out["low2high"] = pick(binary, set(ids) - binary, "low2high")
    eq = {i for i in ids if by_id[i]["equimolar"]}
    out["eq2noneq"] = pick(eq, set(ids) - eq, "eq2noneq")
    return {"seed": seed, "n_labels": N_LABELS, "n_seeds": SEEDS, "splits": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", type=Path, help="JSONL structure pool")
    ap.add_argument("out", type=Path, help="path for the fixed split JSON")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with a.pool.open(encoding="utf-8") as f:
        rows = [json.loads(x) for x in f]
    s = build(rows, a.seed)
    with a.out.open("w", encoding="utf-8") as f:
        json.dump(s, f)
    for k, v in s["splits"].items():
        print(
            f"{k:9s} pool {v['pool_size']:5d}  test {len(v['test'])}  label sets {len(v['label_order'])} x {len(v['label_order'][0])}"
        )
