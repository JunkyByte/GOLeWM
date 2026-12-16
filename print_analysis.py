#!/usr/bin/env python
"""Paper tables: final planning eval, linear and MLP state probes, and latent rank.

One experiment: one row per seed, then the mean over seeds.
    python print_analysis.py GOLeWM-ogb-4slots-s{3072,3073,3074}
    python print_analysis.py GOLeWM-ogb-4slots
Several experiments: one row per experiment (mean ± std over its seeds), then the mean over datasets.
    python print_analysis.py GOLeWM-{pusht,ogb,tworoom,reacher}
    python print_analysis.py GOLeWM-mytag        # one variant, every dataset and slot count
Add --compact-full for plain text with every table's content and per-slot detail, to paste into a chat.

Run names are {model}-{dataset}-{N}slots[-{tag}]-s{seed}: model GOLeWM or OC-RGB, dataset one of
pusht, ogb, tworoom, reacher. An argument ending in -s<seed> is one run. Any other argument is a
base: it takes every run named {arg}-s<seed>, else every run whose name starts with {arg}-, as long
as those runs share one base (or one base is a prefix of all others: GOLeWM-pusht takes
GOLeWM-pusht-4slots, not GOLeWM-pusht-4slots-noct). Failing that, the slot count is a wildcard and
so is the dataset when the argument names none: GOLeWM-tworoom-mytag takes
GOLeWM-tworoom-2slots-mytag, and GOLeWM-mytag takes that variant on every dataset,
whatever its slot count. Older names still resolve (ocvp-attached-pusht-4slot-ct2e-3-s3072, and
the token dmc for reacher).

Sources (the latest probe epoch when there are several):
    outputs/results/final/<run>/<env>/seed_*.json          eval.py, via final_eval.sh
    outputs/results/final/<run>_global/<env>/seed_*.json   final_eval.sh --use-global-predictor
    outputs/probe/<run>/weights_epoch_<N>.json             probe.py, via submit.sh probe (Pearson r, rank, variance)
Runs are also listed from $STABLEWM_HOME/checkpoints when it exists, so a trained run with no
results is reported as missing.
"""
from pathlib import Path
from decimal import ROUND_HALF_UP, Decimal
import argparse
import json
import os
import re
import statistics

from rich.console import Console
from rich.table import Table

REPO = Path(__file__).resolve().parent
RESULTS = REPO / "outputs" / "results" / "final"
PROBE = REPO / "outputs" / "probe"
DATASETS = ("pusht", "ogb", "tworoom", "reacher")
LEGACY_DATASET = {"dmc": "reacher"}
EVAL_ENV = {"pusht": "pusht", "ogb": "cube", "tworoom": "tworoom", "reacher": "reacher"}
EVAL_SEEDS = 6
RUN_RE = re.compile(r"^(?P<base>.+)-s(?P<seed>\d+)$")
SLOTS_RE = re.compile(r"\d+slots?")
PROBE_RE = re.compile(r"^weights_epoch_(\d+)\.json$")
# Old probe JSONs stored generic dim names.
LEGACY_LABELS = {
    "tworoom": ("proprio", ["agent_x", "agent_y"]),
    "reacher": ("observation", ["shoulder", "wrist", "to_target_x", "to_target_y", "shoulder_vel", "wrist_vel"]),
    "pusht": ("state", ["agent_x", "agent_y", "block_x", "block_y", "block_angle", "agent_vx", "agent_vy"]),
}
DASH = "–"
console = Console()
notes = []


# ---------- names ----------

def dataset_of(name):
    for token in name.split("-"):
        token = LEGACY_DATASET.get(token, token)
        if token in DATASETS:
            return token
    return "?"


def family_of(base):
    """Base without its dataset and slot-count tokens: experiments of one model across datasets."""
    keep = [t for t in base.split("-") if dataset_of(t) == "?" and not SLOTS_RE.fullmatch(t)]
    return "-".join(keep)


def slots_of(name):
    return next((t for t in name.split("-") if SLOTS_RE.fullmatch(t)), None)


def known_runs():
    roots = [RESULTS, PROBE]
    if os.environ.get("STABLEWM_HOME"):
        roots.append(Path(os.environ["STABLEWM_HOME"]) / "checkpoints")
    runs = set()
    for root in roots:
        if root.is_dir():
            for p in root.iterdir():
                name = p.name.removesuffix("_global")
                if p.is_dir() and RUN_RE.match(name):
                    runs.add(name)
    return runs


def resolve(arg, runs):
    """[(base, run names)] for one argument."""
    legacy = "-".join("dmc" if t == "reacher" else t for t in arg.split("-"))
    for name in dict.fromkeys((arg, legacy)):
        m = RUN_RE.match(name)
        if m and name in runs:
            return [(m["base"], [name])]
        exact = [r for r in runs if RUN_RE.match(r)["base"] == name]
        if exact:
            return [(name, exact)]
        prefixed = [r for r in runs if r.startswith(name + "-")]
        bases = sorted({RUN_RE.match(r)["base"] for r in prefixed})
        if len(bases) == 1:
            return [(bases[0], prefixed)]
        if bases:
            # GOLeWM-pusht matches GOLeWM-pusht-4slots and its tagged ablations: take the untagged one.
            root = min(bases, key=len)
            if all(b == root or b.startswith(root + "-") for b in bases):
                notes.append(f"{arg}: using {root}; skipped {', '.join(b for b in bases if b != root)}")
                return [(root, [r for r in prefixed if RUN_RE.match(r)["base"] == root])]
    # Wildcard slot count / dataset (see the module docstring).
    m = RUN_RE.match(arg)
    fam, ds, slots = family_of(m["base"] if m else arg), dataset_of(arg), slots_of(arg)
    by_base = {}
    for r in runs:
        b = RUN_RE.match(r)["base"]
        if (family_of(b) == fam and ds in ("?", dataset_of(b)) and slots in (None, slots_of(b))
                and (not m or RUN_RE.match(r)["seed"] == m["seed"])):
            by_base.setdefault(b, []).append(r)
    if by_base:
        return sorted(by_base.items(), key=lambda kv: (DATASETS.index(d) if (d := dataset_of(kv[0])) in DATASETS else 99, kv[0]))
    if bases:
        raise SystemExit(f"{arg} matches {len(bases)} experiments; pass one of:\n  " + "\n  ".join(bases))
    if m:  # a run with no outputs here: listed so it shows up as missing
        return [(m["base"], [arg])]
    raise SystemExit(f"{arg}: no run under {RESULTS}, {PROBE} or $STABLEWM_HOME/checkpoints")


# ---------- loading ----------

def load_eval(run, dataset, tag=""):
    folder = RESULTS / f"{run}{tag}"
    by_cfg = {}
    for p in sorted(folder.glob("*/seed_*.json")):
        d = json.loads(p.read_text())
        rate = (d.get("metrics") or {}).get("success_rate")
        if rate is None:
            notes.append(f"{p.relative_to(REPO)}: no success_rate")
            continue
        by_cfg.setdefault(d.get("config") or p.parent.name, []).append((float(rate), d.get("epoch")))
    if not by_cfg:
        return None
    cfg = next(iter(by_cfg)) if len(by_cfg) == 1 else EVAL_ENV.get(dataset)
    if cfg not in by_cfg:
        notes.append(f"{folder.name}: eval configs {sorted(by_cfg)}, none is {EVAL_ENV.get(dataset)}; skipped")
        return None
    if len(by_cfg) > 1:
        notes.append(f"{folder.name}: eval configs {sorted(by_cfg)}, using {cfg}")
    rates = [r for r, _ in by_cfg[cfg]]
    epochs = sorted({e for _, e in by_cfg[cfg] if e is not None})
    if len(rates) != EVAL_SEEDS:
        notes.append(f"{folder.name}: {len(rates)}/{EVAL_SEEDS} eval seeds")
    if len(epochs) > 1:
        notes.append(f"{folder.name}: eval seeds mix epochs {epochs}")
    return {"rates": rates, "mean": statistics.mean(rates), "epoch": epochs[-1] if epochs else None}


def load_probe(run):
    folder = PROBE / run
    files = [(int(m[1]), p) for p in folder.glob("*.json") if (m := PROBE_RE.match(p.name))] if folder.is_dir() else []
    if not files:
        return None
    epoch, path = max(files)
    doc = json.loads(path.read_text())
    doc["epoch"] = epoch
    return doc


def properties(scores, dataset):
    """Score per property: velocities dropped, the x/y/z axes of one position averaged into <name>_pos."""
    if not isinstance(scores, dict) or not scores:
        return None
    key, labels = LEGACY_LABELS.get(dataset, (None, []))
    if list(scores) == [f"{key}[{i}]" for i in range(len(scores))] and len(scores) <= len(labels):
        scores = dict(zip(labels, scores.values()))
    groups = {}
    for k, v in scores.items():
        if v is None or k.endswith(("_vel", "_vx", "_vy")):
            continue
        m = re.fullmatch(r"(.+)_[xyz]", k)
        groups.setdefault(f"{m[1]}_pos" if m else k, []).append(float(v))
    out = {k: statistics.mean(v) for k, v in groups.items()}
    if not out:
        return None
    out["mean"] = statistics.mean(out.values())
    return out


PROBE_HEADS = {"linear": "Linear", "mlp": "MLP"}


def probe_views(doc, dataset, head="linear"):
    """{"global", "slots", "best slot"} probe Pearson r per property, and the per-slot list.

    head "linear" reads each record's "r"; "mlp" reads its "mlp" sub-record (probe.py fit_mlp_probe)."""
    def r_of(rec):
        rec = rec or {}
        return rec.get("r") if head == "linear" else (rec.get("mlp") or {}).get("r")

    per_slot = [properties(r_of(rec), dataset) for rec in sorted(doc.get("per_slot") or [], key=lambda r: r.get("index", 0))]
    per_slot = [s for s in per_slot if s]
    best = None
    if per_slot:
        best = {k: max(s[k] for s in per_slot if k in s) for k in per_slot[0] if k != "mean"}
        best["mean"] = statistics.mean(best.values())
    views = {
        "global": properties(r_of(doc), dataset),
        "slots": properties(r_of(doc.get("slots")), dataset),
        "best slot": best,
    }
    return views, per_slot


def rank_stats(doc):
    """Covariance effective rank and total variance of the global embedding, the concatenated slots, each slot."""
    block = doc.get("intrinsic_dim") or {}

    def pick(rec):
        rec = rec or {}
        return rec.get("cov_effective_rank"), rec.get("total_variance"), rec.get("ambient")

    per = [pick(r) for r in sorted(block.get("per_slot") or [], key=lambda r: r.get("index", 0))]
    return {
        "global": pick(block.get("emb")),
        "slots": pick(block.get("slots")),
        "per_slot": per,
    }


# ---------- formatting ----------

PROBE_PLACES = 3  # probe Pearson r; everything else gets 2 decimals


def num(v, places=2):
    """`places` decimals, halves rounded up (0.125 -> 0.13); the 9-decimal pre-round absorbs float noise like 0.12499999."""
    return str(Decimal(f"{v:.9f}").quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def mean_std(vals, places=2):
    vals = [v for v in vals if v is not None]
    if not vals:
        return DASH
    if len(vals) == 1:
        return num(vals[0], places)
    return f"{num(statistics.mean(vals), places)} ± {num(statistics.stdev(vals), places)}"


def avg(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def bold_if(text, on):
    return f"[bold green]{text}[/bold green]" if on else text


def seed_label(run):
    return f"s{RUN_RE.match(run)['seed']}"


# ---------- tables ----------

def eval_tables(exps, data, detail):
    for tag, title in (("eval", "slot predictor"), ("global", "global predictor")):
        if not any(data[r][tag] for e in exps for r in e["runs"]):
            if tag == "global":
                notes.append("no _global eval for any run (final_eval.sh --use-global-predictor)")
            else:
                notes.append("no final eval for any run (final_eval.sh)")
            continue
        if detail:
            eval_detail(exps[0], data, tag, title)
        else:
            eval_multi(exps, data, tag, title)


def eval_detail(exp, data, tag, title):
    t = Table(title=f"Final eval, {title}: success % ({exp['base']})")
    t.add_column("run")
    t.add_column("eval seeds", justify="right")
    t.add_column("mean ± std over eval seeds", justify="right")
    scores = {r: data[r][tag]["mean"] for r in exp["runs"] if data[r][tag]}
    best = max(scores.values())
    for r in exp["runs"]:
        e = data[r][tag]
        if e is None:
            t.add_row(r, DASH, "missing", style="dim")
            continue
        on = len(scores) > 1 and e["mean"] == best
        t.add_row(bold_if(r, on), f"{len(e['rates'])}/{EVAL_SEEDS}", bold_if(mean_std(e["rates"]), on))
    t.add_section()
    t.add_row(f"mean over seeds ({len(scores)}/{len(exp['runs'])})", "", mean_std(list(scores.values())))
    console.print(t)


def family_means(exps, data, tag, title):
    """[(family, [(dataset, mean, seed scores)], mean over datasets)] for each family on >= 2 distinct datasets."""
    families = {}
    for e in exps:
        families.setdefault(e["family"], []).append(e)
    out = []
    for fam, members in families.items():
        if len(members) < 2:
            continue
        datasets = [e["dataset"] for e in members]
        if len(set(datasets)) < len(datasets):
            notes.append(f"{title}: no mean over datasets for {fam}: several experiments on one dataset")
            continue
        scores = [[data[r][tag]["mean"] for r in e["runs"] if data[r][tag]] for e in members]
        per = [(e["dataset"], avg(s), s) for e, s in zip(members, scores)]
        out.append((fam, per, avg([m for _, m, _ in per])))
    return out


def eval_multi(exps, data, tag, title):
    t = Table(title=f"Final eval, {title}: success %, mean ± std over seeds")
    t.add_column("experiment")
    t.add_column("dataset")
    t.add_column("seeds", justify="right")
    t.add_column("success", justify="right")
    rows = []
    for e in exps:
        scores = [data[r][tag]["mean"] for r in e["runs"] if data[r][tag]]
        rows.append((e, scores, avg(scores)))
    best = {}
    for e, _, m in rows:
        if m is not None:
            best.setdefault(e["dataset"], []).append(m)
    for e, scores, m in rows:
        if m is None:
            t.add_row(e["base"], e["dataset"], f"0/{len(e['runs'])}", "missing", style="dim")
            continue
        on = len(best[e["dataset"]]) > 1 and m == max(best[e["dataset"]])
        t.add_row(bold_if(e["base"], on), e["dataset"], f"{len(scores)}/{len(e['runs'])}", bold_if(mean_std(scores), on))
    avg_rows = [(fam, f"{sum(m is not None for _, m, _ in per)}/{len(per)}", m)
                for fam, per, m in family_means(exps, data, tag, title)]
    if avg_rows:
        t.add_section()
        top = max((m for *_, m in avg_rows if m is not None), default=None)
        for fam, n, m in avg_rows:
            on = len(avg_rows) > 1 and m == top
            t.add_row(bold_if(f"{fam or 'all'}: mean over datasets", on), "avg", n, bold_if(DASH if m is None else num(m), on))
    console.print(t)


def probe_columns(rows):
    cols = []
    for vals in rows:
        for k in vals or {}:
            if k != "mean" and k not in cols:
                cols.append(k)
    return cols + ["mean"]


def probe_tables(exps, data, detail):
    have = {r: data[r]["probe"] for e in exps for r in e["runs"] if data[r]["probe"]}
    if not have:
        notes.append("no probe results for any run (submit.sh probe)")
        return
    for head, name in PROBE_HEADS.items():
        views = {r: probe_views(doc, data[r]["dataset"], head) for r, doc in have.items()}
        for r, (v, _) in list(views.items()):
            if not any(v.values()):
                notes.append(f"{r}: probe JSON has no {name} probe Pearson r (rerun probe.py)")
                del views[r]
        if detail:
            probe_detail(exps[0], views, name)
            continue
        for ds in dict.fromkeys(e["dataset"] for e in exps if any(r in views for r in e["runs"])):
            probe_multi([e for e in exps if e["dataset"] == ds], views, ds, name)


def add_probe_row(t, label, cols, cells, best=None, style=None):
    """cells: {col: (text, value)}; bold where value equals best[col]."""
    out = []
    for c in cols:
        text, val = cells.get(c, (DASH, None))
        out.append(bold_if(text, best is not None and val is not None and val == best.get(c)))
    t.add_row(*label, *out, style=style)


def probe_detail(exp, views, head_name):
    runs = exp["runs"]
    all_rows = [v for r in runs if r in views for v in (*views[r][0].values(), *views[r][1])]
    cols = probe_columns(all_rows)
    t = Table(title=f"{head_name} probe Pearson r ({exp['base']}); bold: best slot per property, best mean row")
    t.add_column("run")
    t.add_column("latent")
    for c in cols:
        t.add_column(c, justify="right")
    for r in runs:
        if r not in views:
            t.add_row(r, "missing", *[DASH] * len(cols), style="dim")
            t.add_section()
            continue
        v, per_slot = views[r]
        lines = [(name, v[name], None) for name in ("global", "slots") if v[name]]
        lines += [(f"slot {i}", s, v["best slot"]) for i, s in enumerate(per_slot)]
        for j, (name, vals, best) in enumerate(lines):
            add_probe_row(t, (r if j == 0 else "", name), cols, {c: (num(x, PROBE_PLACES), x) for c, x in vals.items()}, best=best)
        t.add_section()
    probed = [r for r in runs if r in views]
    means = {}
    for name in ("global", "slots", "best slot"):
        vals = [views[r][0][name] for r in probed if views[r][0][name]]
        if vals:
            means[name] = {c: [v[c] for v in vals if c in v] for c in cols}
    best = {c: max(avg(m[c]) for m in means.values() if m[c]) for c in cols if any(m[c] for m in means.values())}
    for j, (name, m) in enumerate(means.items()):
        add_probe_row(t, (f"mean over seeds ({len(probed)}/{len(runs)})" if j == 0 else "", name), cols,
                      {c: (mean_std(m[c], PROBE_PLACES), avg(m[c])) for c in cols}, best=best)
    console.print(t)


def probe_multi(exps, views, ds, head_name):
    rows = []
    for e in exps:
        probed = [r for r in e["runs"] if r in views]
        if not probed:
            rows.append((e, "missing", f"0/{len(e['runs'])}", []))
            continue
        for name in ("global", "slots", "best slot"):
            vals = [views[r][0][name] for r in probed if views[r][0][name]]
            rows.append((e, name, f"{len(vals)}/{len(e['runs'])}", vals))
    cols = probe_columns(v for *_, vals in rows for v in vals)
    best = {}
    for *_, vals in rows:
        for c in cols:
            m = avg([v.get(c) for v in vals])
            if m is not None and (c not in best or m > best[c]):
                best[c] = m
    t = Table(title=f"{head_name} probe Pearson r, {ds}: mean ± std over seeds; bold: best per property")
    t.add_column("experiment")
    t.add_column("latent")
    t.add_column("seeds", justify="right")
    for c in cols:
        t.add_column(c, justify="right")
    last = None
    for e, name, n, vals in rows:
        first = e is not last
        if last is not None and first:
            t.add_section()
        last = e
        label = (e["base"] if first else "", name, n if first else "")
        if not vals:
            t.add_row(*label, *[DASH] * len(cols), style="dim")
            continue
        cells = {c: (mean_std([v.get(c) for v in vals], PROBE_PLACES), avg([v.get(c) for v in vals])) for c in cols}
        add_probe_row(t, label, cols, cells, best=best)
    console.print(t)


def rank_tables(exps, data, detail):
    """Rows: global embedding, concatenated slots, each slot (one experiment) or their mean (several)."""
    stats = {r: rank_stats(data[r]["probe"]) for e in exps for r in e["runs"] if data[r]["probe"]}
    for r, s in stats.items():
        if s["global"][0] is None and s["slots"][0] is None:
            notes.append(f"{r}: probe JSON has no intrinsic_dim cov_effective_rank (rerun probe.py)")
    if not any(s["global"][0] is not None or s["slots"][0] is not None for s in stats.values()):
        return

    def latents(s):
        """(label, erank, total variance, dim) for global, slots and the slot mean."""
        per = s["per_slot"]
        return [
            ("global", *s["global"]),
            ("slots", *s["slots"]),
            ("slot mean", avg([p[0] for p in per]), avg([p[1] for p in per]), per[0][2] if per else None),
        ]

    def cells(eranks, variances, dims):
        dim = next((d for d in dims if d is not None), None)
        return mean_std(eranks), DASH if dim is None else str(dim), mean_std(variances)

    title = "Latent covariance effective rank and total variance"
    t = Table(title=f"{title} ({exps[0]['base']})" if detail else f"{title}: mean ± std over seeds")
    t.add_column("run" if detail else "experiment")
    t.add_column("latent")
    if not detail:
        t.add_column("seeds", justify="right")
    for h in ("erank", "dim", "total var"):
        t.add_column(h, justify="right")

    if detail:
        exp = exps[0]
        for r in exp["runs"]:
            s = stats.get(r)
            if s is None or s["global"][0] is None and s["slots"][0] is None:
                t.add_row(r, "missing", DASH, DASH, DASH, style="dim")
                t.add_section()
                continue
            rows = [("global", *s["global"]), ("slots", *s["slots"])]
            rows += [(f"slot {i}", *p) for i, p in enumerate(s["per_slot"])]
            for j, (name, rank, var, dim) in enumerate(rows):
                t.add_row(r if j == 0 else "", name, *cells([rank], [var], [dim]))
            t.add_section()
        label = f"mean over seeds ({sum(r in stats for r in exp['runs'])}/{len(exp['runs'])})"
        per_exp = [(exp, [stats[r] for r in exp["runs"] if r in stats], label)]
    else:
        per_exp = [(e, [stats[r] for r in e["runs"] if r in stats], e["base"]) for e in exps]

    for k, (e, ss, label) in enumerate(per_exp):
        if k:
            t.add_section()
        n = f"{len(ss)}/{len(e['runs'])}"
        if not ss:
            t.add_row(label, "missing", *([] if detail else [n]), DASH, DASH, DASH, style="dim")
            continue
        rows = [latents(s) for s in ss]
        for i in range(3):
            name = rows[0][i][0]
            first = i == 0
            t.add_row(label if first else "", name, *([] if detail else [n if first else ""]),
                      *cells([r[i][1] for r in rows], [r[i][2] for r in rows], [r[i][3] for r in rows]))
    console.print(t)


# ---------- compact text ----------

def over_seeds(vals, places=2):
    """mean ± std over seeds, then the per-seed values in run order ("-" where missing)."""
    text = mean_std(vals, places)
    if len(vals) < 2 or text == DASH:
        return text
    return f"{text} [{' '.join('-' if v is None else num(v, places) for v in vals)}]"


def compact_report(exps, data):
    """Every table's content as plain lines, per-slot detail included for every experiment."""
    out = []
    for e in exps:
        runs = e["runs"]
        out.append(f"## {e['base']} | dataset {e['dataset']} | seeds {' '.join(seed_label(r) for r in runs)}")
        out.append("values: mean ± std over seeds [per seed]; eval per seed: mean ± std over its eval sets")
        for tag, title in (("eval", "slot predictor"), ("global", "global predictor")):
            evals = [data[r][tag] for r in runs]
            if any(evals):
                per_seed = ", ".join(DASH if ev is None else mean_std(ev["rates"]) for ev in evals)
                out.append(f"eval success %, {title}: {mean_std([ev['mean'] for ev in evals if ev])} [{per_seed}]")
        probed = [r for r in runs if data[r]["probe"]]
        if not probed:
            out.append("")
            continue
        ranks = {r: rank_stats(data[r]["probe"]) for r in probed}
        epochs = ', '.join(sorted({str(data[r]['probe']['epoch']) for r in probed}))
        for head, head_name in PROBE_HEADS.items():
            views = {r: probe_views(data[r]["probe"], e["dataset"], head) for r in probed}
            if not any(any(v.values()) for v, _ in views.values()):
                out.append(f"{head_name} probe Pearson r: none (rerun probe.py)")
                continue
            out.append(f"{head_name} probe Pearson r (epoch {epochs}):")
            for name in ("global", "slots", "best slot"):
                rows = [views[r][0][name] if r in probed else None for r in runs]
                if any(rows):
                    out.append(f"  {name}: " + ", ".join(
                        f"{c} {over_seeds([row.get(c) if row else None for row in rows], PROBE_PLACES)}" for c in probe_columns(rows)))
            for r in probed:
                for i, vals in enumerate(views[r][1]):
                    out.append(f"  {seed_label(r)} slot {i}: " + ", ".join(f"{c} {num(v, PROBE_PLACES)}" for c, v in vals.items()))
        out.append("latent covariance effective rank, total variance:")
        for name in ("global", "slots"):
            stat = [ranks[r][name] if r in probed else (None, None, None) for r in runs]
            if any(x[0] is not None for x in stat):
                dim = next((x[2] for x in stat if x[2] is not None), None)
                out.append(f"  {name} (dim {dim if dim is not None else '?'}): rank {over_seeds([x[0] for x in stat])}, "
                           f"variance {over_seeds([x[1] for x in stat])}")
        for r in probed:
            for i, (rank, var, dim) in enumerate(ranks[r]["per_slot"]):
                if rank is not None:
                    out.append(f"  {seed_label(r)} slot {i} (dim {dim}): rank {num(rank)}, variance {num(var)}")
        out.append("")

    for tag, title in (("eval", "slot predictor"), ("global", "global predictor")):
        for fam, per, m in family_means(exps, data, tag, title):
            if m is not None:
                got = sum(x is not None for _, x, _ in per)
                text = ", ".join(f"{d} {mean_std(s)}" for d, _, s in per)
                out.append(f"{fam or 'all'}: mean over datasets, {title}: {num(m)} ({got}/{len(per)}: {text})")
    print("\n".join(out).rstrip())


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="run names (…-s<seed>) or experiment bases")
    ap.add_argument("--compact-full", action="store_true",
                    help="plain text, no tables, full per-slot detail for every experiment (to paste into a chat)")
    args = ap.parse_args()

    runs = known_runs()
    exps = {}
    for arg in args.names:
        for base, found in resolve(arg, runs):
            e = exps.setdefault(base, {"base": base, "dataset": dataset_of(base), "family": family_of(base), "runs": []})
            e["runs"] = sorted(set(e["runs"]) | set(found), key=lambda r: int(RUN_RE.match(r)["seed"]))
    exps = list(exps.values())
    detail = len(exps) == 1

    data = {}
    for e in exps:
        for r in e["runs"]:
            d = {"dataset": e["dataset"]}
            d["eval"] = load_eval(r, e["dataset"])
            d["global"] = load_eval(r, e["dataset"], "_global")
            d["probe"] = load_probe(r)
            data[r] = d
            if d["eval"] and d["probe"] and d["eval"]["epoch"] not in (None, d["probe"]["epoch"]):
                notes.append(f"{r}: eval epoch {d['eval']['epoch']}, probe epoch {d['probe']['epoch']}")
        missing = []
        for k in ("eval", "global", "probe"):
            gone = [seed_label(r) for r in e["runs"] if data[r][k] is None]
            if gone:
                missing.append(f"{k} ({'all seeds' if len(gone) == len(e['runs']) else ', '.join(gone)})")
        if missing:
            notes.append(f"{e['base']}: no {'; '.join(missing)}")

    if args.compact_full:
        compact_report(exps, data)
    else:
        for e in exps:
            console.print(f"[bold]{e['base']}[/bold] ({e['dataset']}): {', '.join(seed_label(r) for r in e['runs'])}")
        eval_tables(exps, data, detail)
        probe_tables(exps, data, detail)
        rank_tables(exps, data, detail)
    if notes:
        uniq = dict.fromkeys(notes)
        if args.compact_full:
            print("\nnotes:\n" + "\n".join(f"  {n}" for n in uniq))
        else:
            console.print("[bold]Missing / notes[/bold]")
            for n in uniq:
                console.print(f"  {n}", highlight=False)


if __name__ == "__main__":
    main()
