"""Rebuild the stratified benchmark pool from the Li et al. DFT CSV."""

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics as st
from collections import Counter, defaultdict

csv.field_size_limit(2**31 - 1)
FLOAT = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
CU_DFT_REF = -3.73301  # implied by every Cu-containing row of the CSV; the CSV has no Cu unary row
CU_FCC_A = 3.62  # A, only a starting point: the model relaxes it


def det3(m):
    a, b, c = m
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def size_class(n):
    return "ord" if n <= 8 else str(n)


def compact(struct):
    return {
        "matrix": [[round(x, 8) for x in row] for row in struct["lattice"]["matrix"]],
        "species": [s["species"][0]["element"] for s in struct["sites"]],
        "abc": [[round(x, 8) for x in s["abc"]] for s in struct["sites"]],
    }


def displacement(ini, rel):
    mb = rel["lattice"]["matrix"]
    fr = [
        [y - x - round(y - x) for x, y in zip(s["abc"], t["abc"])]
        for s, t in zip(ini["sites"], rel["sites"])
    ]
    shift = [st.fmean([d[k] for d in fr]) for k in range(3)]
    out = []
    for d in fr:
        d = [d[k] - shift[k] for k in range(3)]
        xyz = [sum(d[i] * mb[i][j] for i in range(3)) for j in range(3)]
        out.append(math.sqrt(sum(x * x for x in xyz)))
    return st.fmean(out)


QUOTA = {"ord": 7000, "27": 1500, "64": 1000, "125": 500}
MIN_BINARY, MIN_EQUI, N_OUTLIER = 1200, 1200, 200


def is_equimolar(species):
    c = Counter(species)
    f = [v / len(species) for v in c.values()]
    return len(c) > 1 and max(f) - min(f) < 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with open(a.csv_path, "rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "4754d35ac163bb8804ef2f24ace659f7":
            ap.error("Expected the Li et al. v2 DFT CSV (Zenodo 10854500)")
    rng = random.Random(a.seed)

    keep, outliers, unary, drop = [], [], {}, Counter()
    with open(a.csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["NIONS"])
            if int(r["nelements"]) == 1:
                el, e = r["chemical_system"], float(r["e_per_atom"])
                if el not in unary or e < unary[el]["e_dft"]:
                    unary[el] = {
                        "e_dft": e,
                        "n": n,
                        "fid": r["fid"],
                        "source": "CSV",
                        "structure": compact(ast.literal_eval(r["structure_as_dict"])),
                    }
                continue
            if not r["structure_ini_as_dict"]:
                drop["no_initial_structure"] += 1
                continue
            cls = size_class(n)
            if cls not in QUOTA:
                drop["other_size"] += 1
                continue
            ini, rel = (
                ast.literal_eval(r["structure_ini_as_dict"]),
                ast.literal_eval(r["structure_as_dict"]),
            )
            ratio = abs(det3(rel["lattice"]["matrix"])) / abs(det3(ini["lattice"]["matrix"]))
            disp, ef = displacement(ini, rel), float(r["Ef_per_atom"])
            sp = [s["species"][0]["element"] for s in ini["sites"]]
            bad = (
                "volume_ratio"
                if not 0.85 <= ratio <= 1.25
                else "displacement"
                if disp > 1.0
                else "formation_energy"
                if abs(ef) > 1.0
                else None
            )
            rec = {
                "id": r["fid"],
                "n": n,
                "ne": int(r["nelements"]),
                "lattice": r["lattice"],
                "cls": cls,
                "ef_dft": ef,
                "e_dft": float(r["e_per_atom"]),
                "mean_abs_m": round(
                    st.fmean([abs(float(x)) for x in FLOAT.findall(r["magmom"])]), 4
                ),
                "vol_ratio": round(ratio, 5),
                "disp": round(disp, 5),
                "vpa_rel": round(abs(det3(rel["lattice"]["matrix"])) / n, 5),
                "binary": int(r["nelements"]) == 2,
                "equimolar": is_equimolar(sp),
            }
            if bad:
                drop[bad] += 1
                if bad != "formation_energy":
                    outliers.append((rec, compact(ini)))
                continue
            rec["_ini"] = compact(ini)
            keep.append(rec)

    by_cls = defaultdict(list)
    for r in keep:
        by_cls[r["cls"]].append(r)
    report = {
        "seed": a.seed,
        "available_after_cleaning": {c: len(v) for c, v in by_cls.items()},
        "dropped": dict(drop),
    }

    chosen = []
    for c in ("27", "64", "125"):
        chosen += rng.sample(by_cls[c], min(QUOTA[c], len(by_cls[c])))
    # ordered: guarantee binaries and equimolar, fill the rest at random
    pool = by_cls["ord"][:]
    rng.shuffle(pool)
    bi = [r for r in pool if r["binary"]]
    eq = [r for r in pool if r["equimolar"] and not r["binary"]]
    pick = {r["id"]: r for r in bi[:MIN_BINARY] + eq[:MIN_EQUI]}
    for r in pool:
        if len(pick) >= QUOTA["ord"]:
            break
        pick.setdefault(r["id"], r)
    chosen += list(pick.values())

    # nested order: split every stratum evenly between the two tiers, then interleave randomly
    strata = defaultdict(list)
    for r in chosen:
        strata[(r["cls"], r["binary"], r["equimolar"], r["lattice"])].append(r)
    tier1, tier2 = [], []
    for key in sorted(strata):
        v = strata[key]
        rng.shuffle(v)
        half = (len(v) + rng.randint(0, 1)) // 2
        tier1 += v[:half]
        tier2 += v[half:]
    # trim / top up tier 1 to exactly 5000 (moving random items between the tiers)
    rng.shuffle(tier1)
    rng.shuffle(tier2)
    while len(tier1) > 5000:
        tier2.append(tier1.pop())
    while len(tier1) < 5000:
        tier1.append(tier2.pop())
    out = []
    for tier, items in ((1, tier1), (2, tier2)):
        rng.shuffle(items)
        for r in items:
            out.append(
                {**{k: v for k, v in r.items() if k != "_ini"}, "tier": tier, "ini": r["_ini"]}
            )
    rng.shuffle(outliers)
    for rec, ini in outliers[:N_OUTLIER]:
        out.append({**rec, "tier": 9, "outlier": True, "ini": ini})

    unary["Cu"] = {
        "e_dft": CU_DFT_REF,
        "n": 1,
        "fid": None,
        "source": f"built fcc a={CU_FCC_A}",
        "structure": {
            "matrix": [
                [0, CU_FCC_A / 2, CU_FCC_A / 2],
                [CU_FCC_A / 2, 0, CU_FCC_A / 2],
                [CU_FCC_A / 2, CU_FCC_A / 2, 0],
            ],
            "species": ["Cu"],
            "abc": [[0.0, 0.0, 0.0]],
        },
    }
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "structures.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out_dir, "unary.json"), "w", encoding="utf-8") as f:
        json.dump(unary, f)
    main_rows = [r for r in out if r["tier"] in (1, 2)]
    for t in (1, 2):
        rows = [r for r in main_rows if r["tier"] == t]
        mean_energy = st.fmean(row["ef_dft"] for row in rows)
        report[f"tier{t}"] = {
            "n": len(rows),
            "by_class": dict(Counter(r["cls"] for r in rows)),
            "by_lattice": dict(Counter(r["lattice"] for r in rows)),
            "binary": sum(r["binary"] for r in rows),
            "equimolar": sum(r["equimolar"] for r in rows),
            "by_nelements": dict(sorted(Counter(r["ne"] for r in rows).items())),
            "atoms": sum(r["n"] for r in rows),
            "ef_MAD": round(st.fmean([abs(r["ef_dft"] - mean_energy) for r in rows]), 4),
        }
    report["outliers_kept_aside"] = min(N_OUTLIER, len(outliers))
    report["duplicate_ids"] = len(out) - len({r["id"] for r in out})
    report["unary"] = {k: v["source"] for k, v in unary.items()}
    with open(os.path.join(a.out_dir, "pool_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    ids = {row["id"] for row in main_rows}
    cells = {}
    with open(a.csv_path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["fid"] in ids:
                cells[row["fid"]] = ast.literal_eval(row["structure_as_dict"])["lattice"]["matrix"]
    if cells.keys() != ids:
        raise ValueError("Some sampled records have no archived final cell")
    with open(os.path.join(a.out_dir, "dft_cells.json"), "w", encoding="utf-8") as stream:
        json.dump(dict(sorted(cells.items())), stream)
    print(f"Wrote {len(ids)} sampled structures and their archived DFT cells")


if __name__ == "__main__":
    main()
