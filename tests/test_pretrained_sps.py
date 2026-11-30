import pytest
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config

from compression_horizon.models.pretrained_sps import PretrainedSPSCausalLM, load_pretrained_sps
from compression_horizon.models.sps_vendor.pretrained import PretrainedSPS


def tiny(family, sps=True):
    config = (LlamaConfig if family == "llama" else Qwen3Config)(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        bos_token_id=29,
        eos_token_id=29,
        pad_token_id=31,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    return PretrainedSPSCausalLM(AutoModelForCausalLM.from_config(config), sps=sps).eval().requires_grad_(False)


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_reference_parity_positions_and_gradients(family):
    torch.manual_seed(42)
    model = tiny(family)
    reference = PretrainedSPS(model.backbone).eval()
    reference.prediction = torch.nn.Parameter(model.prediction.detach().clone())
    ids = torch.tensor([[29, 2, 3, 4]])
    z = model.prediction.detach().view(1, 1, -1).clone().requires_grad_(True)
    actual = model(input_ids=ids, predict_embeddings=z).logits
    expected = reference(ids).logits
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)
    a = torch.autograd.grad(actual.square().sum(), z)[0]
    b = torch.autograd.grad(expected.square().sum(), reference.prediction)[0]
    torch.testing.assert_close(a.flatten(), b.flatten(), atol=1e-7, rtol=1e-5)
    assert a.norm() > 0
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_context_isolation_causality_and_independent_prediction(family):
    torch.manual_seed(12)
    model = tiny(family)
    ids = torch.tensor([[29, 2, 3, 4]])
    x = model.get_input_embeddings()(ids)
    z = torch.randn(1, 1, 16)
    outputs = []
    hook = model.backbone.model.layers[-1].register_forward_pre_hook(
        lambda _m, _a, kw: outputs.append(kw.get("hidden_states", _a[0] if _a else None)[:, ::2].detach().clone()),
        with_kwargs=True,
    )
    try:
        actual = model(inputs_embeds=x, predict_embeddings=z).logits
        changed = model(inputs_embeds=x, predict_embeddings=z + 3).logits
    finally:
        hook.remove()
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert not torch.allclose(actual, changed)
    future = x.clone()
    future[:, 2:] += 10
    torch.testing.assert_close(actual[:, :2], model(inputs_embeds=future, predict_embeddings=z).logits[:, :2])
    for length in range(1, ids.shape[1] + 1):
        current = torch.cat((x[:, :length], z), 1)
        hidden = model.backbone.model(
            inputs_embeds=current, use_cache=False, position_ids=torch.arange(length + 1)[None]
        ).last_hidden_state[:, -1]
        expected = model.backbone.lm_head(hidden)
        torch.testing.assert_close(actual[:, length - 1], expected, atol=1e-6, rtol=1e-5)
    padded = torch.cat((x, torch.randn(1, 2, 16)), 1)
    result = model(inputs_embeds=padded, attention_mask=torch.tensor([[1, 1, 1, 1, 0, 0]]), predict_embeddings=z)
    torch.testing.assert_close(actual, result.logits[:, :4])


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_native_ar_and_strict_checkpoint_loader(tmp_path, family):
    torch.manual_seed(14)
    model = tiny(family, sps=False)
    ids = torch.tensor([[29, 2, 3]])
    torch.testing.assert_close(model(input_ids=ids).logits, model.backbone(input_ids=ids).logits)
    model = tiny(family)
    model.config.save_pretrained(tmp_path)
    checkpoint = tmp_path / "final.pt"
    saved = dict(model=model.state_dict(), source="test/source", revision="pinned")
    torch.save(saved, checkpoint)
    loaded = load_pretrained_sps(
        "test/source", "pinned", source_path=tmp_path, checkpoint=checkpoint, torch_dtype=torch.float32
    )
    torch.testing.assert_close(loaded(input_ids=ids).logits, model(input_ids=ids).logits, rtol=0, atol=0)
    with pytest.raises(ValueError, match="source/revision"):
        load_pretrained_sps("wrong/source", "pinned", source_path=tmp_path, checkpoint=checkpoint)
    del saved["model"]["prediction"]
    torch.save(saved, checkpoint)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_pretrained_sps("test/source", "pinned", source_path=tmp_path, checkpoint=checkpoint)


@pytest.mark.parametrize("sps", [False, True])
def test_progressive_worker_trainer_save_offset_and_freeze(tmp_path, monkeypatch, sps):
    from datasets import load_from_disk
    from scripts.pretrained_sps_worker import PretrainedPredictTrainer, TokenOnlyTrainer
    from tests.test_sps_generation_semantics import SmallTokenizer
    from tests.trainer_helpers import _collate_batch, _make_args

    monkeypatch.setattr("compression_horizon.train.trainers.base.get_device", lambda: torch.device("cpu"))
    model = tiny("qwen3", sps=sps)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    args = _make_args(
        output_dir=str(tmp_path),
        dtype="float32",
        progressive_train=True,
        num_alignment_layers=0,
        progressive_max_stages=1,
        offset_dataset_items=6,
        token_objective="squared_margin",
        loss_margin=0.05,
        convergence_margin=0.05,
    )
    trainer = (PretrainedPredictTrainer if sps else TokenOnlyTrainer)(
        model=model,
        processing_class=SmallTokenizer(),
        args=args,
        train_dataset=[dict(input_ids=torch.tensor([1, 2, 3]), attention_mask=torch.ones(3, dtype=torch.long))],
        data_collator=_collate_batch,
        **(dict(bos_token_id=29, predict_init="native") if sps else {}),
    )
    row = load_from_disk(trainer.train())[0]
    assert row["sample_id"] == 6
    assert (tmp_path / "embeddings/embedding_sample_6_stage_0.pt").exists()
    assert (tmp_path / "embeddings/initialization_embedding_sample_6_stage_0.pt").exists()
    if sps:
        assert row["embedding_role"] == "shared_predict"
        torch.testing.assert_close(torch.tensor(row["initialization_embedding"]), original["prediction"][None])
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)


def test_registry_and_launcher_dry_are_side_effect_free(monkeypatch, capsys, tmp_path):
    from scripts import run_pretrained_sps_cramming as launcher
    from scripts.pretrained_sps_experiments import COHORT, SHARD_SIZE, TRAINING_ARGS, default_experiments, experiment_configs

    assert [exp["name"] for exp in experiment_configs if exp not in default_experiments] == [
        "qwen_ce_50k",
        "qwen_dora_standard_1e_4",
        "qwen_ar_max_norm",
        "smol_ar_max_norm",
    ]
    assert len(default_experiments) == 6 and COHORT // SHARD_SIZE == 8
    assert TRAINING_ARGS["per_device_train_batch_size"] == 1
    assert TRAINING_ARGS["max_optimization_steps_per_sample"] == 10000
    monkeypatch.setattr(launcher, "ROOT", tmp_path / "absent")
    monkeypatch.setattr("sys.argv", ["launcher", "--phase", "dry", "--kind", "runs"])
    launcher.main()
    assert len(capsys.readouterr().out.splitlines()) == 48
    assert not (tmp_path / "absent").exists()


def test_submission_is_idempotent_and_preserves_full_uuid(monkeypatch, tmp_path):
    from scripts import run_pretrained_sps_cramming as launcher

    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "stage_code", lambda *_: None)

    class Client:
        calls = 0

        def run_job(self, *, payload):
            self.calls += 1
            return {"job_name": "lm-mpi-job-12345678-1234-1234-1234-123456789abc"}

    client = Client()
    active = set()
    job = launcher.submit_one("preflight", "qwen", 0, client, {"region": "SR004"}, active)
    assert launcher.submit_one("preflight", "qwen", 0, client, {"region": "SR004"}, active) == job
    assert client.calls == 1 and launcher.JOB_ID.fullmatch(job)
    (launcher.output_path("preflight", "qwen") / "completed").touch()
    assert launcher.submit_one("preflight", "qwen", 0, client, {"region": "SR004"}, active) is None
    assert client.calls == 1


def test_main_submission_rejects_missing_preflight_before_api(monkeypatch, tmp_path):
    from scripts import run_pretrained_sps_cramming as launcher

    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *_a, **_k: b"")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/completed").touch()
    with pytest.raises(RuntimeError, match="preflights required"):
        launcher.submit("advance")


def test_uncertain_submission_is_not_retried(monkeypatch, tmp_path):
    from scripts import run_pretrained_sps_cramming as launcher

    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    output = launcher.output_path("preflight", "qwen")
    output.mkdir(parents=True)
    (output / "submission-intent.json").write_text("{}")
    with pytest.raises(RuntimeError, match="uncertain"):
        launcher.submit_one("preflight", "qwen", 0, None, {}, set())


def test_untracked_source_rejected_before_snapshot_submission(monkeypatch):
    from scripts import run_pretrained_sps_cramming as launcher

    monkeypatch.setattr(
        launcher.subprocess, "check_output", lambda args, **kw: b"src/ignored_or_untracked.py\0" if "ls-files" in args else b""
    )
    with pytest.raises(RuntimeError, match="untracked source Python"):
        launcher.submit("preflight")


@pytest.mark.parametrize("corruption", ["source", "revision", "design", "mask"])
def test_prepared_data_identity_and_mask_integrity(monkeypatch, tmp_path, corruption):
    import hashlib

    from datasets import Dataset
    from scripts import pretrained_sps_worker as worker

    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "COHORT", 2)
    monkeypatch.setitem(worker.TRAINING_ARGS, "max_sequence_length", 3)
    exp = worker.experiment_configs[0]
    dest = tmp_path / "data"
    data = dict(input_ids=[[1, 2, 3], [4, 5, 6]], attention_mask=[[1, 1, 1], [1, 1, 1]])
    raw = [dict(sample_id=i, text=str(i), sha256=hashlib.sha256(str(i).encode()).hexdigest()) for i in range(2)]
    manifest = dict(
        source=exp["source"],
        revision=exp["revision"],
        targets_sha256=worker.target_digest(data),
        document_hashes=[r["sha256"] for r in raw],
    )
    worker.write_json(dest / "design.json", worker.data_design())
    worker.write_json(dest / "raw.json", raw)
    worker.write_json(dest / (exp["family"] + ".json"), manifest)
    Dataset.from_dict(data).save_to_disk(str(dest / exp["family"]))
    (dest / "completed").touch()
    assert len(worker.validate_data(exp)[0]) == 2
    if corruption in {"source", "revision"}:
        manifest[corruption] = "incompatible"
        worker.write_json(dest / (exp["family"] + ".json"), manifest)
    elif corruption == "design":
        design = worker.data_design()
        design["sequence_cap"] += 1
        worker.write_json(dest / "design.json", design)
    else:
        (dest / exp["family"]).rename(dest / "old-cache")
        data["attention_mask"][0][-1] = 0
        Dataset.from_dict(data).save_to_disk(str(dest / exp["family"]))
    with pytest.raises(ValueError):
        worker.validate_data(exp)


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_fixed_shape_codec_roundtrip_and_rejection(tmp_path, family):
    from scripts.sps_fixed_shape import certify, decompress

    torch.manual_seed(101)
    model = tiny(family)
    z = model.prediction.detach().view(1, 1, -1)
    ids = [model.config.bos_token_id]
    for _ in range(5):
        logits = model(input_ids=torch.tensor([ids]), predict_embeddings=z).logits
        ids.append(int(logits[0, -1].argmax()))
    target = ids[1:]
    model.config.eos_token_id = target[0]
    packet = certify(model, z, target)
    path = tmp_path / "packet.pt"
    torch.save(packet, path)
    assert decompress(model, torch.load(path, weights_only=True)) == target
    with pytest.raises(ValueError, match="differs"):
        certify(model, z, [(target[0] + 1) % 32, *target[1:]])
    with pytest.raises(ValueError, match="integrity"):
        decompress(model, dict(packet, sha256="corrupt"))


def test_codec_probe_archived_generation_policy():
    from unittest.mock import MagicMock

    from scripts.sps_codec import first_error_probe

    model = tiny("qwen3")
    tokenizer = MagicMock()
    tokenizer.__len__.return_value = 30
    tokenizer.eos_token_id = 29
    z = model.prediction.view(1, 1, -1)
    result = first_error_probe(model, tokenizer, z, dict(target_ids=[29, 4], generated_ids=[29]))
    assert result["first_mismatch"] == 1 and result["truncated"]
    with torch.no_grad():
        model.backbone.lm_head.weight.zero_()
        model.backbone.lm_head.weight[31].copy_(
            model(input_ids=torch.tensor([[29]]), output_hidden_states=True).hidden_states[-1][0, 0]
        )
    result = first_error_probe(model, tokenizer, z, dict(target_ids=[1], generated_ids=[0]))
    assert result["scores"]["growing"]["argmax"] == 31
    assert result["scores"]["growing"]["generation_argmax"] == 0


def test_codec_accepts_alternate_shard_mount(tmp_path, monkeypatch):
    import json
    from unittest.mock import MagicMock

    from datasets import Dataset
    from scripts import sps_codec

    exp = sps_codec.resolve_experiment("qwen_ce")
    archived = dict(exp, source_path="/workspace-SR004.nfs2/d.tarasov/model")
    local = dict(exp, source_path="/mnt/virtual_ai0001053-00054_SR004-nfs2/d.tarasov/model")
    sample = dict(sample_id=0, horizon=1, target_ids=[1])
    (tmp_path / "single_sample_validation.json").write_text(
        json.dumps(dict(experiment=archived, embedding_role="shared_predict", samples=[sample]))
    )
    monkeypatch.setattr(sps_codec, "resolve_experiment", lambda _: local)
    monkeypatch.setattr(sps_codec, "model_and_tokenizer", lambda _: (MagicMock(), None))
    stages = Dataset.from_dict(dict(sample_id=[0], num_input_tokens=[1], embedding=[[[1.0]]]))
    monkeypatch.setattr(sps_codec, "load_from_disk", lambda path: stages)
    assert sps_codec.load_stage(tmp_path, 0)[-1] == sample


def test_growing_repair_roundtrip_and_eos():
    from types import SimpleNamespace

    from scripts.sps_growing_codec import certify_growing, decompress_growing, growing_ids
    from tests.test_sps_generation_semantics import SmallTokenizer

    class MarginModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(sps=True, bos_token_id=2, pad_token_id=2)
            self.embedding = torch.nn.Embedding(3, 1)
            self.device = self.embedding.weight.device
            self.decode_shapes = []

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, *, attention_mask, predict_embeddings, inputs_embeds=None, input_ids=None):
            if inputs_embeds is not None:
                self.decode_shapes.append(inputs_embeds.shape[1])
            score = predict_embeddings.expand(*attention_mask.shape, 1)
            return SimpleNamespace(logits=torch.cat((torch.zeros_like(score), score, 5 + 2 * score), -1))

    model = MarginModel()
    tokenizer = SmallTokenizer()
    initial = torch.zeros(1, 1, 1)
    assert growing_ids(model, tokenizer, initial, 3) == [0, 0, 0]
    packet = certify_growing(model, tokenizer, initial, [1, 1, 1])
    assert initial.item() == 0 and packet["prediction"].item() > 0
    model.decode_shapes.clear()
    assert decompress_growing(model, tokenizer, packet) == [1, 1, 1]
    assert model.decode_shapes == [1, 2, 3]
    with pytest.raises(ValueError, match="integrity"):
        decompress_growing(model, tokenizer, dict(packet, sha256="bad"))
    tokenizer.eos_token_id = 1
    terminal = certify_growing(model, tokenizer, packet["prediction"], [1])
    assert decompress_growing(model, tokenizer, terminal) == [1]
    with pytest.raises(ValueError, match="integrity"):
        decompress_growing(model, tokenizer, dict(terminal, length=2))
    with pytest.raises(ValueError, match="interior EOS"):
        certify_growing(model, tokenizer, initial, [1, 1])
    with pytest.raises(ValueError, match="after refinement"):
        certify_growing(model, tokenizer, initial, [0, 1])


def test_max_norm_projection_bounds_parameter_and_decoder_input():
    from scripts.pretrained_sps_worker import project_memory

    x = torch.tensor([[0.0, 0.0], [0.2, 0.3], [3.1, 4.5]])
    before = x.clone()
    active = project_memory(x, 1.0, torch.bfloat16)
    assert active.flatten().tolist() == [False, False, True]
    torch.testing.assert_close(x[:2], before[:2], rtol=0, atol=0)
    assert x[-1].norm() <= 1 and x[-1].bfloat16().float().norm() <= 1
    torch.testing.assert_close(x[-1] / x[-1].norm(), before[-1] / before[-1].norm())
