"""Unit tests for tokenizers and pre-training corpus pipelines."""

from pathlib import Path

import pytest
import torch

from qwentorch.data.pretrain import PretrainTokenSplits, list_datasets, load_corpus_text, sample_causal_batch
from qwentorch.data.tokenizer import CharTokenizer, TiktokenTokenizer, build_tokenizer, load_tokenizer, save_tokenizer


def test_char_tokenizer_round_trip_unknowns_and_persistence(tmp_path: Path) -> None:
    tok = CharTokenizer.from_text("hello world\n")
    assert tok.kind == "char"
    assert tok.eos_token_id == 0
    assert tok.unk_token_id == 1

    encoded = tok.encode("hello world")
    assert tok.decode(encoded) == "hello world"

    # Unseen characters map to UNK instead of crashing interactive prompts.
    unseen_ids = tok.encode("h!z")
    assert unseen_ids[1] == tok.unk_token_id and unseen_ids[2] == tok.unk_token_id
    assert tok.decode(unseen_ids) == "h??"

    path = tmp_path / "tokenizer.json"
    save_tokenizer(tok, path)
    reloaded = load_tokenizer(path)
    assert isinstance(reloaded, CharTokenizer)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode("hello world") == encoded

    with pytest.raises(ValueError, match="empty"):
        CharTokenizer.from_text("")
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([tok.vocab_size + 5])


def test_tiktoken_tokenizer_round_trip_and_persistence(tmp_path: Path) -> None:
    tok = build_tokenizer("tiktoken")
    assert isinstance(tok, TiktokenTokenizer)
    assert tok.vocab_size > 50_000

    sample = "Qwen4-35B-A3B hybrid DeltaNet + QSA!"
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample

    path = tmp_path / "tiktoken.json"
    save_tokenizer(tok, path)
    reloaded = load_tokenizer(path)
    assert isinstance(reloaded, TiktokenTokenizer)
    assert reloaded.encode(sample) == ids


def test_pretrain_token_splits_and_batch_sampling(tmp_path: Path) -> None:
    corpus_file = tmp_path / "sample.txt"
    corpus_text = ("To be, or not to be, that is the question.\n" * 40).strip()
    corpus_file.write_text(corpus_text, encoding="utf-8")

    resolved, loaded_text = load_corpus_text(corpus_file)
    assert resolved == corpus_file
    assert loaded_text == corpus_text
    assert list_datasets(tmp_path) == [corpus_file]

    tok = CharTokenizer.from_text(loaded_text)
    splits = PretrainTokenSplits.from_text(loaded_text, tok, val_fraction=0.1, min_sequence_length=16)
    assert splits.train_tokens.shape[0] > splits.val_tokens.shape[0] >= 16

    gen_a = torch.Generator(device="cpu").manual_seed(7)
    gen_b = torch.Generator(device="cpu").manual_seed(7)
    x_a, y_a = sample_causal_batch(splits.train_tokens, batch_size=4, sequence_length=16, generator=gen_a, device=torch.device("cpu"))
    x_b, y_b = sample_causal_batch(splits.train_tokens, batch_size=4, sequence_length=16, generator=gen_b, device=torch.device("cpu"))
    assert x_a.shape == (4, 16)
    assert torch.equal(x_a, y_a)
    assert torch.equal(x_a, x_b)

    with pytest.raises(ValueError, match="too small"):
        PretrainTokenSplits.from_text("short text", tok, min_sequence_length=20)
    with pytest.raises(FileNotFoundError):
        load_corpus_text(tmp_path / "missing.txt")
