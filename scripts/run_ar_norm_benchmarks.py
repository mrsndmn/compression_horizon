"""Paired whole-prompt cramming and multiple-choice evaluation on pinned validation items."""

import argparse
import hashlib
import math
import random

import torch
import torch.nn.functional as F
from datasets import Dataset
from scripts import analyze_sps_cramming as jobs
from scripts.pretrained_sps_experiments import SOURCE_ROOT, default_experiments, write_json
from scripts.pretrained_sps_worker import model_and_tokenizer, project_memory
from scripts.sps_mechanism_common import source_commit

from compression_horizon.analysis.perplexity import estimate_token_perplexity
from compression_horizon.models.pretrained_sps import existing_bos

ROOT = SOURCE_ROOT / "ar_norm_benchmarks"
FILES = {
    "hellaswag": "fdd100245fae28e387869527dd0b8af1a0a931f7cf364abaf6f3138de7f0d27b",
    "arc": "866e13e71ac78fbb940387242c7142dc0e1b6c353c792e566494aca96779a904",
}
N, SHARD, SEED = 256, 64, 42
STEPS, LR = 512, 0.1
experiment_configs = [
    dict(name=f"{family}_{bench}_{start:03}", family=family, benchmark=bench, start=start)
    for family in ("qwen", "smol")
    for bench in FILES
    for start in range(0, N, SHARD)
]


def items(bench, start):
    path = ROOT / "inputs" / f"{bench}.arrow"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[bench]:
        raise ValueError(f"Validation split checksum mismatch: {bench}")
    split = Dataset.from_file(str(path))
    cohort = random.Random(SEED).sample(range(len(split)), N)
    for idx in cohort[start : start + SHARD]:
        row = split[idx]
        if bench == "arc":
            choices = row["choices"]
            yield idx, row["question"], choices["text"], choices["label"].index(row["answerKey"])
        else:
            yield idx, row["ctx"], row["endings"], int(row["label"])


def fit(model, bos, prompt, initial, radius, steps):
    # Both arms optimize only teacher-forced prompt reconstruction after BOS + memory.
    memory = torch.nn.Parameter(initial.clone())
    embed = model.get_input_embeddings()
    history = embed(prompt[:, :-1])
    optimizer = torch.optim.Adam([memory], lr=LR)
    best_key = (-1, -math.inf)
    for step in range(steps + 1):
        if radius is not None:
            project_memory(memory, radius, bos.dtype)
        x = torch.cat((bos, memory.to(bos.dtype), history), dim=1)
        logits = model(inputs_embeds=x).logits[:, 1:].float()
        loss = F.cross_entropy(logits.flatten(0, 1), prompt.flatten())
        correct = int((logits.argmax(-1) == prompt).sum())
        key = (correct, -loss.item())
        if not math.isfinite(key[1]):
            raise ValueError("Nonfinite reconstruction loss")
        if key > best_key:
            best_key = key
            best_step = step
            best = memory.detach().to(bos.dtype).clone()
        if correct == prompt.numel() or step == steps:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return best, dict(correct=best_key[0], loss=-best_key[1], selected_step=best_step, updates=step)


@torch.no_grad()
def score(model, prefix, candidates):
    scores = []
    for ids in candidates:
        x = torch.cat((prefix, model.get_input_embeddings()(ids)), dim=1)
        logits = model(inputs_embeds=x).logits[:, prefix.size(1) - 1 :].float()
        # Existing ARC/HellaSwag perplexity primitive shifts by one. The first
        # label is a placeholder; every candidate token enters the mean once.
        labels = F.pad(ids, (1, 0))
        scores.append(-math.log(estimate_token_perplexity(logits, labels)))
    return scores


def train(exp, output, smoke):
    source = next(e for e in default_experiments if e["family"] == exp["family"] and e["arm"] == "ar")
    model, tok = model_and_tokenizer(source)
    model.cuda()
    embed = model.get_input_embeddings()
    bos_id = existing_bos(model, tok)
    ids = lambda values: torch.tensor([values], device=model.device, dtype=torch.long)  # noqa: E731
    bos = embed(ids([bos_id]))
    vocab = torch.tensor(sorted(set(tok.get_vocab().values())), device=model.device)
    radius = max(embed(chunk).float().norm(dim=-1).max().item() for chunk in vocab.split(2048))
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, prompt, choices, label in items(exp["benchmark"], exp["start"]):
        prompt_ids = ids(tok.encode(prompt, add_special_tokens=False))
        candidates = [ids(tok.encode(" " + choice, add_special_tokens=False)) for choice in choices]
        generator = torch.Generator(device=model.device).manual_seed(SEED + idx)
        initial = torch.randn(bos.shape, device=model.device, generator=generator) * 0.02
        intact = torch.cat((bos, embed(prompt_ids)), dim=1)
        scores = dict(intact=score(model, intact, candidates), omitted=score(model, bos, candidates))
        if smoke:
            for observed, candidate in zip(scores["intact"], candidates, strict=True):
                tokens = torch.cat((ids([bos_id]), prompt_ids, candidate), dim=1)
                logits = model(input_ids=tokens).logits[:, -candidate.numel() - 1 : -1].float()
                expected = -F.cross_entropy(logits.flatten(0, 1), candidate.flatten()).item()
                if abs(observed - expected) > 1e-5:
                    raise ValueError("Intact candidate scores disagree with native token-ID reference")
        fits = {}
        for arm, bound in (("free", None), ("capped", radius)):
            vec, info = fit(model, bos, prompt_ids, initial, bound, 3 if smoke else STEPS)
            path = output / f"{idx}_{arm}.pt"
            torch.save(vec.cpu(), path)
            loaded = torch.load(path, weights_only=True).to(model.device)
            norm = loaded.float().norm().item()
            if not torch.equal(loaded, vec) or (bound is not None and not norm <= bound):
                raise ValueError("Saved memory failed reload or vocabulary bound check")
            fits[arm] = dict(info, norm=norm)
            scores[arm] = score(model, torch.cat((bos, loaded), dim=1), candidates)
        records.append(
            dict(
                id=idx,
                prompt_ids=prompt_ids.tolist()[0],
                candidate_ids=[x.tolist()[0] for x in candidates],
                label=label,
                scores=scores,
                fits=fits,
            )
        )
        if smoke:
            break
    write_json(
        output / "results.json",
        dict(
            experiment=exp,
            commit=source_commit(),
            revision=source["revision"],
            dataset_hash=FILES[exp["benchmark"]],
            bos=bos_id,
            radius=radius,
            smoke=smoke,
            samples=records,
        ),
    )
    (output / "completed").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("probe", "submit", "smoke"), required=True)
    parser.add_argument("--experiment", choices=[e["name"] for e in experiment_configs])
    args = parser.parse_args()
    commit = source_commit()
    for exp in experiment_configs:
        if args.experiment and exp["name"] != args.experiment:
            continue
        folder = ROOT / commit / exp["name"]
        if args.phase == "submit":
            smoke_path = ROOT / commit / "smoke" / f"{exp['family']}_{exp['benchmark']}_000" / "completed"
            if not smoke_path.is_file():
                raise ValueError("Missing local smoke result")
            jobs.OUTPUT = folder
            if not (folder / "job.json").is_file():
                jobs.submit(
                    entrypoint="scripts/run_ar_norm_benchmarks.py",
                    job_kind="ar_norm_bench_" + exp["name"],
                    probe_args=("--experiment", exp["name"]),
                    snapshot_commit=commit,
                )
        elif args.phase == "smoke":
            if exp["start"] == 0:
                train(exp, ROOT / commit / "smoke" / exp["name"], True)
        elif args.experiment:
            train(exp, folder, False)
        else:
            parser.error("A worker needs --experiment")


if __name__ == "__main__":
    main()
