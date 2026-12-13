"""Unit and integration tests for SFT (assistant masking) and DPO post-training."""

import json
import math
import string
from pathlib import Path

import pytest
import torch

from qwentorch.cli import posttrain_main
from qwentorch.config import GenerateConfig, PostTrainConfig, PretrainConfig
from qwentorch.data.posttrain import (
    SFTExample,
    collate_sft_batch,
    encode_sft_example,
    format_sft_prompt,
    load_dpo_examples,
    load_sft_examples,
)
from qwentorch.data.tokenizer import CharTokenizer
from qwentorch.engine.generate import generate_from_run
from qwentorch.engine.posttrain import (
    PostTrainStepMetrics,
    compute_dpo_loss,
    run_posttrain,
    sequence_log_probs,
)
from qwentorch.engine.pretrain import load_checkpoint, run_pretrain
from qwentorch.runs import list_runs
from qwentorch.viz.plots import load_metrics_jsonl

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_sft_assistant_masking_gives_zero_gradient_on_prompt_positions() -> None:
    tok = CharTokenizer.from_text(string.ascii_letters + string.digits + " :.\n!?")
    example = SFTExample(prompt="Hi", response="Hello!")
    encoded = encode_sft_example(example, tok, max_length=64)

    prompt_len = len(tok.encode(format_sft_prompt(example.prompt)))
    assert encoded.labels[:prompt_len] == (-100,) * prompt_len
    assert encoded.labels[prompt_len:] == (*tok.encode(example.response), tok.eos_token_id)

    _, _, labels = collate_sft_batch([encoded], pad_token_id=tok.eos_token_id, device=torch.device("cpu"))
    logits = torch.randn(1, len(encoded.input_ids), tok.vocab_size, requires_grad=True)
    logps = sequence_log_probs(logits, labels)
    logps.sum().backward()

    assert logits.grad is not None
    # Positions 0..(prompt_len - 2) predict prompt tokens -> must have exact zero gradient.
    assert torch.equal(logits.grad[0, : prompt_len - 1, :], torch.zeros_like(logits.grad[0, : prompt_len - 1, :]))
    # Position (prompt_len - 1) predicts the first assistant response token -> must have non-zero gradient.
    assert logits.grad[0, prompt_len - 1, :].abs().sum().item() > 0.0
    # Final position predicts nothing after EOS -> exact zero gradient.
    assert torch.equal(logits.grad[0, -1, :], torch.zeros_like(logits.grad[0, -1, :]))

    # Truncating inside the prompt leaves zero supervised tokens and must raise.
    with pytest.raises(ValueError, match="zero supervised assistant tokens"):
        encode_sft_example(example, tok, max_length=prompt_len)


def test_dpo_loss_math_baseline_and_margin_direction() -> None:
    ref_chosen = torch.tensor([-5.0, -4.0])
    ref_rejected = torch.tensor([-6.0, -3.5])

    # When policy == reference, rewards and margins are 0 and DPO loss equals ln(2).
    neutral = compute_dpo_loss(ref_chosen, ref_rejected, ref_chosen, ref_rejected, beta=0.1)
    assert neutral.loss.item() == pytest.approx(math.log(2.0), rel=1e-5)
    assert neutral.chosen_reward == pytest.approx(0.0, abs=1e-6)
    assert neutral.rejected_reward == pytest.approx(0.0, abs=1e-6)
    assert neutral.reward_margin == pytest.approx(0.0, abs=1e-6)

    # Raising chosen log-prob and lowering rejected log-prob increases margin and reduces loss.
    improved = compute_dpo_loss(ref_chosen + 2.0, ref_rejected - 2.0, ref_chosen, ref_rejected, beta=0.25)
    assert improved.reward_margin == pytest.approx(1.0, rel=1e-5)
    assert improved.preference_accuracy == 1.0
    assert improved.loss.item() < math.log(2.0)


def test_default_sft_and_dpo_dataset_loaders_and_validation(tmp_path: Path) -> None:
    sft_path, sft_rows = load_sft_examples(None, datasets_root=tmp_path)
    dpo_path, dpo_rows = load_dpo_examples(None, datasets_root=tmp_path)
    assert sft_path.exists() and len(sft_rows) >= 10
    assert dpo_path.exists() and len(dpo_rows) >= 10

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"prompt": "only prompt"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid SFT record"):
        load_sft_examples(bad_jsonl)
    with pytest.raises(ValueError, match="Invalid DPO record"):
        load_dpo_examples(bad_jsonl)


def test_full_pretrain_to_sft_to_dpo_lineage_and_prompting(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    models_root = tmp_path / "models"
    results_root = tmp_path / "results"
    datasets_root.mkdir(parents=True, exist_ok=True)

    # Pre-train a micro base model over full ASCII text so starter SFT/DPO sentences tokenize cleanly.
    corpus = datasets_root / "base.txt"
    corpus.write_text((string.ascii_letters + string.digits + " .,!?:-'\n") * 25, encoding="utf-8")

    base_res = run_pretrain(
        PretrainConfig(
            preset="micro",
            tokenizer="char",
            dataset_path=corpus,
            slug="base",
            max_steps=4,
            batch_size=2,
            sequence_length=24,
            eval_interval=4,
            save_interval=4,
            seed=11,
            device="cpu",
        ),
        models_root=models_root,
        results_root=results_root,
        datasets_root=datasets_root,
        eval_batches=1,
    )

    # 1. SFT from base run on focused instruction examples.
    sft_file = datasets_root / "mini_sft.jsonl"
    sft_file.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "Say hi", "response": "Hello friend!"}),
                json.dumps({"prompt": "Say bye", "response": "Goodbye friend!"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sft_steps: list[PostTrainStepMetrics] = []
    sft_res = run_posttrain(
        PostTrainConfig(
            stage="sft",
            base_run_id=base_res.run_paths.run_id,
            dataset_path=sft_file,
            slug="sft-run",
            max_steps=30,
            batch_size=2,
            sequence_length=64,
            learning_rate=4e-3,
            seed=12,
            device="cpu",
        ),
        models_root=models_root,
        results_root=results_root,
        datasets_root=datasets_root,
        on_step=sft_steps.append,
    )

    assert sft_res.base_run_id == base_res.run_paths.run_id
    assert sft_res.final_step == 30
    assert sft_res.final_primary_loss < sft_steps[0].primary_loss * 0.7
    assert [path.name for path in sft_res.plot_paths] == [
        "sft_loss_and_dynamics.png",
        "moe_expert_utilization.png",
    ]
    for plot_path in sft_res.plot_paths:
        assert plot_path.read_bytes().startswith(PNG_MAGIC)

    _, _, _, sft_meta = load_checkpoint(sft_res.run_paths, device="cpu")
    assert sft_meta["stage"] == "sft"
    assert sft_meta["metadata"]["base_run_id"] == base_res.run_paths.run_id

    # 2. DPO chained from the SFT checkpoint.
    dpo_file = datasets_root / "mini_dpo.jsonl"
    dpo_file.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "Say hi", "chosen": "Hello friend!", "rejected": "no."}),
                json.dumps({"prompt": "Say bye", "chosen": "Goodbye friend!", "rejected": "leave."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dpo_steps: list[PostTrainStepMetrics] = []
    dpo_res = run_posttrain(
        PostTrainConfig(
            stage="dpo",
            base_run_id=sft_res.run_paths.run_id,
            dataset_path=dpo_file,
            slug="dpo-run",
            max_steps=20,
            batch_size=2,
            sequence_length=64,
            learning_rate=2e-3,
            dpo_beta=0.2,
            seed=13,
            device="cpu",
        ),
        models_root=models_root,
        results_root=results_root,
        datasets_root=datasets_root,
        on_step=dpo_steps.append,
    )

    assert dpo_res.base_run_id == sft_res.run_paths.run_id
    # At step 1, policy weights equal frozen reference weights -> exact ln(2) loss and 0.0 margin.
    assert dpo_steps[0].primary_loss == pytest.approx(math.log(2.0), rel=1e-4)
    assert dpo_steps[0].reward_margin == pytest.approx(0.0, abs=1e-4)
    # After optimization, chosen responses separate cleanly above rejected responses.
    assert dpo_res.final_reward_margin is not None and dpo_res.final_reward_margin > 0.1
    assert dpo_res.final_primary_loss < math.log(2.0)
    assert [path.name for path in dpo_res.plot_paths] == [
        "dpo_loss_and_accuracy.png",
        "dpo_rewards_and_margin.png",
        "moe_expert_utilization.png",
    ]
    for plot_path in dpo_res.plot_paths:
        assert plot_path.read_bytes().startswith(PNG_MAGIC)

    # 3. Verify all three lineage snapshots (base, SFT, DPO) remain intact and promptable.
    gen_cfg = GenerateConfig(max_new_tokens=6, temperature=0.0, device="cpu")
    for run_id in (base_res.run_paths.run_id, sft_res.run_paths.run_id, dpo_res.run_paths.run_id):
        prompted = generate_from_run(
            format_sft_prompt("Say hi"),
            gen_cfg,
            run_id=run_id,
            models_root=models_root,
            results_root=results_root,
        )
        assert prompted.run_id == run_id


def test_posttrain_cli_handles_missing_and_valid_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    code_missing = posttrain_main(["--stage", "sft", "--steps", "2", "--device", "cpu"])
    assert code_missing == 1
    assert "No saved base runs found" in capsys.readouterr().err

    corpus = tmp_path / "datasets" / "base.txt"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text((string.ascii_letters + string.digits + " .,!?:-'\n") * 25, encoding="utf-8")

    run_pretrain(
        PretrainConfig(
            preset="micro",
            tokenizer="char",
            dataset_path=corpus,
            slug="cli-base",
            max_steps=2,
            batch_size=2,
            sequence_length=24,
            eval_interval=2,
            save_interval=2,
            device="cpu",
        ),
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
        datasets_root=tmp_path / "datasets",
        eval_batches=1,
    )

    code_ok = posttrain_main(["--stage", "sft", "--steps", "2", "--batch-size", "2", "--seq-len", "96", "--device", "cpu"])
    stdout = capsys.readouterr().out
    assert code_ok == 0
    assert "Base snapshot:" in stdout
    assert "Saved snapshot:" in stdout
    assert "sft_loss_and_dynamics.png" in stdout


@pytest.mark.parametrize("stage", ["sft", "dpo"])
@pytest.mark.parametrize(
    ("scenario", "num_examples", "batch_size"),
    [
        ("short_dataset_wraps_past_traversal", 2, 2),
        ("long_dataset_stops_mid_epoch", 80, 1),
    ],
)
def test_posttrain_executes_exact_off_menu_optimizer_updates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    scenario: str,
    num_examples: int,
    batch_size: int,
) -> None:
    datasets_root = tmp_path / "datasets"
    models_root = tmp_path / "models"
    results_root = tmp_path / "results"
    datasets_root.mkdir(parents=True, exist_ok=True)

    corpus = datasets_root / "base.txt"
    corpus.write_text((string.ascii_letters + string.digits + " .,!?:-'\n") * 25, encoding="utf-8")
    base_res = run_pretrain(
        PretrainConfig(
            preset="micro",
            tokenizer="char",
            dataset_path=corpus,
            slug="base",
            max_steps=2,
            batch_size=2,
            sequence_length=24,
            eval_interval=2,
            save_interval=2,
            seed=5,
            device="cpu",
        ),
        models_root=models_root,
        results_root=results_root,
        datasets_root=datasets_root,
        eval_batches=1,
    )

    dataset_file = datasets_root / f"{stage}_{scenario}.jsonl"
    if stage == "sft":
        rows = [json.dumps({"prompt": f"Prompt {i}", "response": f"Answer {i}!"}) for i in range(num_examples)]
    else:
        rows = [json.dumps({"prompt": f"Prompt {i}", "chosen": f"Good answer {i}!", "rejected": f"Bad {i}."}) for i in range(num_examples)]
    dataset_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    optimizer_updates = 0
    original_step = torch.optim.AdamW.step

    def _counted_step(self: torch.optim.AdamW, closure=None):  # type: ignore[no-untyped-def]
        nonlocal optimizer_updates
        optimizer_updates += 1
        return original_step(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", _counted_step)

    recorded: list[PostTrainStepMetrics] = []
    result = run_posttrain(
        PostTrainConfig(
            stage="sft" if stage == "sft" else "dpo",
            base_run_id=base_res.run_paths.run_id,
            dataset_path=dataset_file,
            slug=f"{stage}-37-{scenario}",
            max_steps=37,
            batch_size=batch_size,
            sequence_length=64,
            seed=9,
            device="cpu",
        ),
        models_root=models_root,
        results_root=results_root,
        datasets_root=datasets_root,
        on_step=recorded.append,
    )

    assert optimizer_updates == 37
    assert result.final_step == 37
    assert [m.step for m in recorded] == list(range(1, 38))

    jsonl_rows = load_metrics_jsonl(result.run_paths.metrics_path)
    assert len(jsonl_rows) == 37
    assert jsonl_rows[-1]["step"] == 37

    summary = json.loads(result.run_paths.summary_path.read_text(encoding="utf-8"))
    assert summary["final_step"] == 37
    assert summary["stage"] == stage

    _, _, _, meta = load_checkpoint(result.run_paths, device="cpu")
    assert meta["step"] == 37
    assert meta["stage"] == stage
    raw_payload = torch.load(result.run_paths.checkpoint_path, map_location="cpu", weights_only=True)
    opt_steps = [int(state["step"].item()) for state in raw_payload["optimizer_state_dict"]["state"].values() if "step" in state]
    assert opt_steps and all(step == 37 for step in opt_steps)


@pytest.mark.parametrize("stage", ["sft", "dpo"])
def test_posttrain_cli_off_menu_steps_output_and_invalid_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stage: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "datasets" / "base.txt"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text((string.ascii_letters + string.digits + " .,!?:-'\n") * 25, encoding="utf-8")

    base_res = run_pretrain(
        PretrainConfig(
            preset="micro",
            tokenizer="char",
            dataset_path=corpus,
            slug="cli-base",
            max_steps=2,
            batch_size=2,
            sequence_length=24,
            eval_interval=2,
            save_interval=2,
            device="cpu",
        ),
        models_root=tmp_path / "models",
        results_root=tmp_path / "results",
        datasets_root=tmp_path / "datasets",
        eval_batches=1,
    )

    for bad_steps in ("0", "-5", "abc", "3.5"):
        with pytest.raises(SystemExit) as exc:
            posttrain_main(["--stage", stage, "--steps", bad_steps, "--device", "cpu"])
        assert exc.value.code == 2
        assert "positive integer" in capsys.readouterr().err
    assert len(list_runs(models_root=tmp_path / "models", results_root=tmp_path / "results")) == 1

    code_ok = posttrain_main(
        [
            "--stage",
            stage,
            "--base-run",
            base_res.run_paths.run_id,
            "--slug",
            f"cli-{stage}-37",
            "--steps",
            "37",
            "--batch-size",
            "2",
            "--seq-len",
            "96",
            "--device",
            "cpu",
        ]
    )
    assert code_ok == 0
    stdout = capsys.readouterr().out
    lines = stdout.splitlines()
    assert lines[0].startswith(f"Starting {stage} post-training:")
    assert "steps=37" in lines[0]
    assert any(f"step    1/37 [{stage}]" in line for line in lines)
    assert any(f"step   37/37 [{stage}]" in line for line in lines)
    assert "Completed steps: 37/37" in stdout

    runs = list_runs(models_root=tmp_path / "models", results_root=tmp_path / "results")
    target_run = next(run for run in runs if run.run_id.endswith(f"-cli-{stage}-37"))
    _, _, _, meta = load_checkpoint(target_run, device="cpu")
    assert meta["step"] == 37
    assert meta["stage"] == stage
    assert len(load_metrics_jsonl(target_run.metrics_path)) == 37
