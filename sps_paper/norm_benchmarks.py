"""Export the paired downstream runs and build offline appendix assets."""

import argparse
import math
import sys
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from sps_paper.pretrained import LABELS  # noqa: E402
from sps_paper.reproduce import JOB, _table, digest, json_read, json_write, paired_interval  # noqa: E402

COMMIT = "bf3246bfcedf6c7dff5473f8c0bd3345dfe69297"
SNAPSHOT = HERE / "data/ar_norm_benchmarks.json.gz"
ARMS = ("intact", "omitted", "free", "capped")
BENCH = {"hellaswag": "HellaSwag", "arc": "ARC-Challenge"}


def export():
    from scripts.pretrained_sps_experiments import default_experiments
    from scripts.run_ar_norm_benchmarks import FILES, ROOT, SHARD, experiment_configs, items

    from compression_horizon.models.pretrained_sps import load_pretrained_tokenizer

    cohorts = {}
    jobs = set()
    for model in default_experiments:
        if model["arm"] != "ar":
            continue
        family = model["family"]
        tokenizer = load_pretrained_tokenizer(model["source_path"], model["revision"])
        cohorts[family] = {}
        for exp in experiment_configs:
            if exp["family"] != family:
                continue
            directory = ROOT / COMMIT / exp["name"]
            raw = directory / "results.json"
            run, job = json_read(raw), json_read(directory / "job.json")
            job_id = job["result"]["job_name"]
            bench = exp["benchmark"]
            if not (
                (directory / "completed").is_file()
                and run["smoke"] is False
                and job["commit"] == run["commit"] == COMMIT
                and JOB.fullmatch(job_id)
                and job_id not in jobs
                and run["experiment"] == exp
                and run["revision"] == model["revision"]
                and run["dataset_hash"] == FILES[bench]
                and len(run["samples"]) == SHARD
            ):
                raise ValueError(f"Invalid shard {directory}")
            jobs.add(job_id)
            cohort = cohorts[family].setdefault(bench, dict(radius=run["radius"], shards=[], samples=[]))
            if cohort["radius"] != run["radius"]:
                raise ValueError("Inconsistent cap")
            for sample, (idx, prompt, choices, label) in zip(run["samples"], items(bench, exp["start"]), strict=True):
                tokens = tokenizer.encode(prompt, add_special_tokens=False)
                candidates = [tokenizer.encode(" " + c, add_special_tokens=False) for c in choices]
                if (idx, label, tokens, candidates) != (
                    sample["id"],
                    sample["label"],
                    sample["prompt_ids"],
                    sample["candidate_ids"],
                ):
                    raise ValueError("Example identity or tokenization mismatch")
                if set(sample["scores"]) != set(ARMS) or any(
                    len(scores) != len(choices) or not all(map(math.isfinite, scores)) for scores in sample["scores"].values()
                ):
                    raise ValueError("Invalid option scores")
                for arm in ("free", "capped"):
                    fit = sample["fits"][arm]
                    if not (0 <= fit["correct"] <= len(tokens) and math.isfinite(fit["norm"]) and fit["norm"] >= 0):
                        raise ValueError("Invalid reconstruction or norm")
                if sample["fits"]["capped"]["norm"] > run["radius"]:
                    raise ValueError("Bound exceeded")
                cohort["samples"].append(
                    dict(id=idx, label=label, length=len(tokens), scores=sample["scores"], fits=sample["fits"])
                )
            cohort["shards"].append(dict(job=job_id, sha256=digest(raw), start=exp["start"]))
    json_write(SNAPSHOT, dict(commit=COMMIT, cohorts=cohorts))


def summarize(samples):
    correct = {
        a: [int(max(range(len(s["scores"][a])), key=s["scores"][a].__getitem__) == s["label"]) for s in samples] for a in ARMS
    }

    def difference(a, b):
        return [100 * (x - y) for x, y in zip(correct[a], correct[b], strict=True)]

    delta = difference("capped", "free")
    return dict(
        n=len(samples),
        accuracy={a: 100 * mean(c) for a, c in correct.items()},
        gap_to_intact={a: mean(difference("intact", a)) for a in ARMS},
        delta=paired_interval(delta),
        capped_minus_omitted=paired_interval(difference("capped", "omitted")),
        wins=delta.count(100),
        losses=delta.count(-100),
        wins_with_worse_reconstruction=sum(
            d > 0 and s["fits"]["capped"]["correct"] < s["fits"]["free"]["correct"] for d, s in zip(delta, samples)
        ),
        losses_with_better_reconstruction=sum(
            d < 0 and s["fits"]["capped"]["correct"] > s["fits"]["free"]["correct"] for d, s in zip(delta, samples)
        ),
        mean_length=mean(s["length"] for s in samples),
        reconstruction={
            a: dict(
                token_accuracy=100 * mean(s["fits"][a]["correct"] / s["length"] for s in samples),
                exact=sum(s["fits"][a]["correct"] == s["length"] for s in samples),
                mean_norm=mean(s["fits"][a]["norm"] for s in samples),
            )
            for a in ("free", "capped")
        },
    )


def render():
    data = json_read(SNAPSHOT)["cohorts"]
    rows, diagnostics, metrics = [], [], {}
    for family, label in LABELS.items():
        for bench, title in BENCH.items():
            s = data[family][bench]["samples"]
            ids = [r["id"] for r in s]
            if len(set(ids)) != len(ids) or ids != [r["id"] for r in data["qwen"][bench]["samples"]]:
                raise ValueError("Benchmark cohort mismatch")
            m = summarize(s)
            cut = median(r["length"] for r in s)
            m["length_split"] = dict(
                median=cut,
                short=summarize([r for r in s if r["length"] <= cut]),
                long=summarize([r for r in s if r["length"] > cut]),
            )
            metrics[family + "_" + bench] = m
            lo, hi = m["delta"]["ci95"]
            rows.append(
                (label, title, *(f"{m['accuracy'][a]:.1f}" for a in ARMS), f"{m['delta']['mean']:+.1f} [{lo:+.1f}, {hi:+.1f}]")
            )
            recon = m["reconstruction"]
            diagnostics.append(
                (
                    label,
                    title,
                    f"{m['mean_length']:.1f}",
                    *(f"{recon[a]['token_accuracy']:.1f} / {recon[a]['exact']}" for a in ("free", "capped")),
                    f"{recon['free']['mean_norm']:.1f} / {recon['capped']['mean_norm']:.1f}",
                    f"{m['wins']} / {m['losses']}",
                )
            )
    json_write(HERE / "data/ar_norm_benchmark_metrics.json", metrics)
    _table(
        HERE / "tables/ar_norm_benchmarks.tex",
        ["Model", "Benchmark", "Intact", "Omitted", "Free", "Capped", r"$\Delta$ [95\% CI]"],
        rows,
    )
    _table(
        HERE / "tables/ar_norm_diagnostics.tex",
        ["Model", "Benchmark", "Length", "Free rec.", "Capped rec.", "Norm (F/C)", "Wins/losses"],
        diagnostics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("export", "render"))
    if parser.parse_args().phase == "export":
        export()
    else:
        render()
