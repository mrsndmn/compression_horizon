"""Export audited maximum-norm cohorts and render their paired appendix comparison."""

import argparse
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from sps_paper.pretrained import LABELS  # noqa: E402
from sps_paper.reproduce import _table, json_read, json_write, paired_interval  # noqa: E402

SNAPSHOT = HERE / "data/ar_max_norm.json.gz"


def export():
    from scripts.analyze_pretrained_sps import audit_experiment
    from scripts.pretrained_sps_experiments import experiment_configs

    configs = {e["name"]: e for e in experiment_configs}
    audited = {family: audit_experiment(configs[f"{family}_ar_max_norm"]) for family in LABELS}
    json_write(SNAPSHOT, audited)


def render():
    cohorts = json_read(SNAPSHOT)
    controls = json_read(HERE / "data/pretrained_metrics.json")["runs"]
    rows = []
    for family, label in LABELS.items():
        samples = cohorts[family]["samples"]
        baseline = controls[f"{family}_ar"]["samples"]
        for sample, old in zip(samples, baseline, strict=True):
            if any(sample[k] != old[k] for k in ("sample_id", "document_sha256")) or any(
                sample["control_" + k] != old[k] for k in ("horizon", "greedy_initial_prefix")
            ):
                raise ValueError(f"Archived control mismatch for {family}, sample {sample['sample_id']}")
        for metric, title, scale in (
            ("horizon", "TF horizon (tokens)", 1),
            ("greedy_initial_prefix", "Greedy prefix (tokens)", 1),
            ("fixed_accuracy", r"Token accuracy (\%)", 100),
        ):
            capped = [s[metric] * scale for s in samples]
            free = [s["control_" + metric] * scale for s in samples]
            delta = paired_interval([c - f for c, f in zip(capped, free)])
            lo, hi = delta["ci95"]
            rows.append((label, title, f"{mean(free):.2f}", f"{mean(capped):.2f}", f"{delta['mean']:.2f} [{lo:.2f}, {hi:.2f}]"))
    _table(HERE / "tables/ar_max_norm.tex", ["Model", "Metric", "Free", "Capped", r"$\Delta$ [95\% CI]"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("export", "render"))
    if parser.parse_args().phase == "export":
        export()
    else:
        render()
