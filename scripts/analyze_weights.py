import csv
import os
import sys
from collections import defaultdict

base_csv, weights_csv, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)

W = {"ours_cifar": 0.5, "ours_custom": 0.5}
for tag, w in [("03", 0.3), ("04", 0.4), ("06", 0.6), ("07", 0.7)]:
    W[f"ours_w{tag}_cifar"] = w
    W[f"ours_w{tag}_custom"] = w

data = defaultdict(dict)
dataset = {}
for path in (base_csv, weights_csv):
    for r in csv.DictReader(open(path)):
        if r["setting"] not in W:
            continue
        key = (r["pair_id"], W[r["setting"]])
        data[key][int(r["seed"])] = (float(r["alignment"]), float(r["s_00"]), float(r["s_11"]))
        dataset[r["pair_id"]] = r["dataset"]

weights = [0.3, 0.4, 0.5, 0.6, 0.7]
pairs = sorted(dataset)
SELECT = range(0, 5)
REPORT = range(5, 10)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def avg(pair, w, seeds, col):
    return mean(data[(pair, w)][s][col] for s in seeds if s in data[(pair, w)])


def corr(xs, ys):
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / den if den else 0.0


lines = []
lines.append("1. Same weight for every pair (all 10 seeds)")
lines.append("w_upright  A_cifar  A_custom  A_all   mean(s_upright - s_flipped)")
for w in weights:
    a = {d: mean(avg(p, w, range(10), 0) for p in pairs if dataset[p] == d) for d in ("cifar", "custom")}
    a_all = mean(avg(p, w, range(10), 0) for p in pairs)
    gap = mean(avg(p, w, range(10), 1) - avg(p, w, range(10), 2) for p in pairs)
    lines.append(f"{w:<10} {a['cifar']:.3f}    {a['custom']:.3f}     {a_all:.3f}   {gap:+.3f}")

rows = []
for p in pairs:
    gap = avg(p, 0.5, SELECT, 1) - avg(p, 0.5, SELECT, 2)
    best = max(weights, key=lambda w: avg(p, w, SELECT, 0))
    if gap >= 0.03:
        rule = 0.4
    elif gap <= -0.03:
        rule = 0.6
    else:
        rule = 0.5
    rows.append({
        "pair_id": p,
        "dataset": dataset[p],
        "gap_at_05_seeds0to4": gap,
        "best_w_seeds0to4": best,
        "rule_w": rule,
        "A_05_seeds5to9": avg(p, 0.5, REPORT, 0),
        "A_best_w_seeds5to9": avg(p, best, REPORT, 0),
        "A_rule_w_seeds5to9": avg(p, rule, REPORT, 0),
        "A_oracle_seeds5to9": max(avg(p, w, REPORT, 0) for w in weights),
    })

with open(os.path.join(out_dir, "weights_per_pair.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    for r in rows:
        writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) and k not in ("best_w_seeds0to4", "rule_w") else v) for k, v in r.items()})


def report(name, subset):
    if not subset:
        lines.append(f"{name:<28} n=0")
        return
    base = mean(r["A_05_seeds5to9"] for r in subset)
    best = mean(r["A_best_w_seeds5to9"] for r in subset)
    rule = mean(r["A_rule_w_seeds5to9"] for r in subset)
    oracle = mean(r["A_oracle_seeds5to9"] for r in subset)
    lines.append(f"{name:<28} n={len(subset):<3} w=0.5 {base:.3f}   picked {best:.3f} ({best - base:+.3f})   rule {rule:.3f} ({rule - base:+.3f})   oracle {oracle:.3f}")


lines.append("")
lines.append("2. Weight chosen per pair on seeds 0-4, alignment reported on seeds 5-9")
lines.append("picked = w with best A on seeds 0-4; rule = 0.4 if gap>=0.03, 0.6 if gap<=-0.03, else 0.5; oracle = best w on seeds 5-9 (upper bound, biased)")
report("all pairs", rows)
report("imbalanced (|gap|>=0.03)", [r for r in rows if abs(r["gap_at_05_seeds0to4"]) >= 0.03])
report("balanced (|gap|<0.03)", [r for r in rows if abs(r["gap_at_05_seeds0to4"]) < 0.03])
report("cifar", [r for r in rows if r["dataset"] == "cifar"])
report("custom", [r for r in rows if r["dataset"] == "custom"])

lines.append("")
lines.append("3. Does the imbalance at w=0.5 predict the best weight? (seeds 0-4)")
lines.append("best_w   n_pairs   mean gap at 0.5 (upright - flipped)")
for w in weights:
    sub = [r for r in rows if r["best_w_seeds0to4"] == w]
    if sub:
        lines.append(f"{w:<8} {len(sub):<9} {mean(r['gap_at_05_seeds0to4'] for r in sub):+.3f}")
lines.append(f"correlation(gap, best_w) = {corr([r['gap_at_05_seeds0to4'] for r in rows], [r['best_w_seeds0to4'] for r in rows]):+.3f}   (negative = weaker view wants more weight)")
moved = [r for r in rows if r["best_w_seeds0to4"] != 0.5 and abs(r["gap_at_05_seeds0to4"]) >= 0.03]
agree = [r for r in moved if (r["gap_at_05_seeds0to4"] > 0) == (r["best_w_seeds0to4"] < 0.5)]
lines.append(f"imbalanced pairs whose best w is not 0.5: {len(moved)}; best w favors the weaker view in {len(agree)}")

lines.append("")
lines.append("4. Ten most imbalanced pairs (by |gap| on seeds 0-4)")
lines.append("pair_id       gap      best_w  A(0.5)  A(picked)  on seeds 5-9")
for r in sorted(rows, key=lambda r: -abs(r["gap_at_05_seeds0to4"]))[:10]:
    lines.append(f"{r['pair_id']:<13} {r['gap_at_05_seeds0to4']:+.3f}   {r['best_w_seeds0to4']:<7} {r['A_05_seeds5to9']:.3f}   {r['A_best_w_seeds5to9']:.3f}")

text = "\n".join(lines)
print(text)
open(os.path.join(out_dir, "weights_summary.txt"), "w").write(text + "\n")
