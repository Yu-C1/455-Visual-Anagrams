import csv
import os
import random
import shutil
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "report_data/run4_schedule"
FIG = "report_data/figures"
MIN_GAP = 0.03
REPORT = range(5, 10)
CONDITIONS = ["equal (f=0)", "early 25%", "early 50%", "early 75%", "fixed (f=1)", "late 50%",
              "prop 25%", "prop 50%"]
SCHEDULE = {"sched_early025": "early 25%", "sched_early050": "early 50%",
            "sched_early075": "early 75%", "sched_late050": "late 50%",
            "sched_prop025": "prop 25%", "sched_prop050": "prop 50%"}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    gaps = {r["pair_id"]: float(r["gap_at_05_seeds0to4"])
            for r in rows("report_data/run2_weights_3800/weights_per_pair.csv")}
    pairs = sorted(p for p, g in gaps.items() if abs(g) >= MIN_GAP)

    data = defaultdict(dict)

    def add(condition, r):
        pid = r["pair_id"]
        if pid not in pairs:
            return
        s0, s1 = float(r["s_00"]), float(r["s_11"])
        strong, weak = (s0, s1) if gaps[pid] > 0 else (s1, s0)
        data[(condition, pid)][int(r["seed"])] = (float(r["alignment"]), weak, strong)

    for r in rows("results/scores.csv"):
        if r["setting"] in ("ours_cifar", "ours_custom"):
            add("equal (f=0)", r)
    for r in rows("results/scores_weights.csv"):
        tag = r["setting"].split("_")[1] if r["setting"].startswith("ours_w") else None
        if r["pair_id"] in gaps and tag == ("w03" if gaps[r["pair_id"]] > 0 else "w07"):
            add("fixed (f=1)", r)
    for r in rows("results/scores_schedule.csv"):
        name = r["setting"].rsplit("_", 1)[0]
        if name in SCHEDULE:
            add(SCHEDULE[name], r)

    def per_pair(condition, col, seeds):
        out = {}
        for p in pairs:
            got = data.get((condition, p), {})
            vals = [got[s][col] for s in seeds if s in got]
            if vals:
                out[p] = mean(vals)
        return out

    def interval(diffs):
        rng = random.Random(0)
        boots = sorted(mean(rng.choice(diffs) for _ in diffs) for _ in range(2000))
        return boots[49], boots[1949]

    lines = [f"{len(pairs)} imbalanced pairs (|gap| >= {MIN_GAP} at w=0.5 on seeds 0-4), early weight 0.7 for the weaker view",
             "scores on seeds 5-9 (not used to choose the pairs or the favored view)",
             "",
             "gap = mean(strong - weak); |gap| = mean over pairs of |strong - weak| for that pair",
             "",
             "condition      n_pairs  alignment  weak_view  strong_view  gap     |gap|  A - A(equal)  95% CI"]
    base = per_pair("equal (f=0)", 0, REPORT)
    summary = {}
    for c in CONDITIONS:
        a, weak, strong = (per_pair(c, i, REPORT) for i in range(3))
        if not a:
            lines.append(f"{c:<14} no data")
            continue
        common = [p for p in a if p in base]
        diffs = [a[p] - base[p] for p in common]
        lo, hi = interval(diffs)
        summary[c] = (mean(a.values()), mean(weak.values()), mean(strong.values()))
        absgap = mean(abs(strong[p] - weak[p]) for p in a)
        lines.append(f"{c:<14} {len(a):<8} {mean(a.values()):.3f}      {mean(weak.values()):.3f}      "
                     f"{mean(strong.values()):.3f}        {mean(strong.values()) - mean(weak.values()):+.3f}  "
                     f"{absgap:.3f}  {mean(diffs):+.4f}       [{lo:+.4f}, {hi:+.4f}]")

    select = range(0, 5)
    pts = []
    for dose, c in [(0.55, "early 25%"), (0.6, "early 50%"), (0.65, "early 75%"), (0.7, "fixed (f=1)")]:
        weak, strong = per_pair(c, 1, select), per_pair(c, 2, select)
        if weak:
            pts.append((dose, mean(strong.values()) - mean(weak.values())))
    if len(pts) >= 2:
        mx, my = mean(x for x, _ in pts), mean(y for _, y in pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
        lines += ["", f"seeds 0-4: gap changes by {slope:+.3f} per unit of average weight on the weaker view",
                  f"average weight shift needed to cancel a gap g: {-1 / slope:.2f} * g",
                  f"gain for a 25% window: {-1 / slope / 0.25:.1f}    gain for a 50% window: {-1 / slope / 0.5:.1f}"]

    lines += ["", "same table on all 10 seeds (baseline is biased low here: pairs were chosen on seeds 0-4)",
              "condition      alignment  weak_view  strong_view"]
    for c in CONDITIONS:
        a, weak, strong = (per_pair(c, i, range(10)) for i in range(3))
        if a:
            lines.append(f"{c:<14} {mean(a.values()):.3f}      {mean(weak.values()):.3f}      {mean(strong.values()):.3f}")

    text = "\n".join(lines)
    print(text)
    open(f"{OUT}/schedule_summary.txt", "w").write(text + "\n")
    if os.path.exists("results/scores_schedule.csv"):
        shutil.copy("results/scores_schedule.csv", f"{OUT}/scores_schedule.csv")

    curve = [(f, c) for f, c in zip([0, 0.25, 0.5, 0.75, 1], CONDITIONS[:5]) if c in summary]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    xs = [f for f, _ in curve]
    for i, (label, color, marker, style) in enumerate([("alignment (min of the two)", "black", "^", "--"),
                                                       ("weaker view", "#dd8452", "s", "-"),
                                                       ("stronger view", "#4c72b0", "o", "-")]):
        ax.plot(xs, [summary[c][i] for _, c in curve], marker=marker, color=color, linestyle=style, label=label)
        if "late 50%" in summary:
            ax.scatter([0.5], [summary["late 50%"][i]], marker="x", color=color, s=60, zorder=3,
                       label="favored in the last 50% instead" if i == 0 else None)
    ax.set_xlabel("fraction of steps that favor the weaker view (f)")
    ax.set_ylabel("CLIP score (seeds 5-9)")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/schedule_curve.png", dpi=200)
    print("saved", f"{FIG}/schedule_curve.png")


if __name__ == "__main__":
    main()
