"""Tokenizers and JSON persistence for local pre-training, prompting, and post-training."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import tiktoken

from qwentorch.config import TokenizerKind


@runtime_checkable
class Tokenizer(Protocol):
    """Minimal tokenizer interface shared across data, training, generation, and TUI."""

    @property
    def kind(self) -> TokenizerKind: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def bos_token_id(self) -> int: ...

    @property
    def eos_token_id(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...

    def to_dict(self) -> dict[str, Any]: ...


class CharTokenizer:
    """Compact character-level tokenizer for fast educational runs on local hardware.

    Reserves token ID `0` for `<|eos|>` (also BOS) and token ID `1` for `<|unk|>`
    so unseen characters in interactive prompts degrade cleanly without crashing.
    """

    EOS_TOKEN = "<|eos|>"
    UNK_TOKEN = "<|unk|>"

    def __init__(self, alphabet: Sequence[str]) -> None:
        unique_chars = list(dict.fromkeys(alphabet))
        if not unique_chars:
            raise ValueError("CharTokenizer alphabet must contain at least one character.")
        if any(len(char) != 1 for char in unique_chars):
            raise ValueError("Every entry in CharTokenizer alphabet must be a single character.")

        self._alphabet = tuple(unique_chars)
        self._id_to_token = (self.EOS_TOKEN, self.UNK_TOKEN, *self._alphabet)
        self._char_to_id = {char: idx + 2 for idx, char in enumerate(self._alphabet)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot build CharTokenizer from empty text.")
        return cls(sorted(set(text)))

    @property
    def kind(self) -> TokenizerKind:
        return "char"

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    @property
    def bos_token_id(self) -> int:
        return 0

    @property
    def eos_token_id(self) -> int:
        return 0

    @property
    def unk_token_id(self) -> int:
        return 1

    def encode(self, text: str) -> list[int]:
        unk = self.unk_token_id
        return [self._char_to_id.get(char, unk) for char in text]

    def decode(self, token_ids: Sequence[int]) -> str:
        pieces: list[str] = []
        vocab_size = self.vocab_size
        for token_id in token_ids:
            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(f"Token id {token_id} out of range [0, {vocab_size}).")
            if token_id == self.eos_token_id:
                continue
            if token_id == self.unk_token_id:
                pieces.append("?")
            else:
                pieces.append(self._id_to_token[token_id])
        return "".join(pieces)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "char", "alphabet": list(self._alphabet)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CharTokenizer":
        return cls(payload["alphabet"])


class TiktokenTokenizer:
    """Adapter around OpenAI's `tiktoken` BPE encodings (defaults to `cl100k_base`)."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    @property
    def kind(self) -> TokenizerKind:
        return "tiktoken"

    @property
    def encoding_name(self) -> str:
        return self._encoding_name

    @property
    def vocab_size(self) -> int:
        return int(self._encoding.n_vocab)

    @property
    def bos_token_id(self) -> int:
        return int(self._encoding.eot_token)

    @property
    def eos_token_id(self) -> int:
        return int(self._encoding.eot_token)

    def encode(self, text: str) -> list[int]:
        return list(self._encoding.encode(text, disallowed_special=()))

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._encoding.decode(list(token_ids))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "tiktoken", "encoding_name": self._encoding_name}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TiktokenTokenizer":
        return cls(encoding_name=str(payload.get("encoding_name", "cl100k_base")))


def build_tokenizer(kind: TokenizerKind, *, corpus_text: str | None = None, encoding_name: str = "cl100k_base") -> Tokenizer:
    """Construct the requested tokenizer backend."""
    if kind == "char":
        if corpus_text is None:
            raise ValueError("Building a 'char' tokenizer requires corpus_text.")
        return CharTokenizer.from_text(corpus_text)
    if kind == "tiktoken":
        return TiktokenTokenizer(encoding_name=encoding_name)
    raise ValueError(f"Unsupported tokenizer kind: {kind!r}.")


def save_tokenizer(tokenizer: Tokenizer, path: Path) -> None:
    """Persist tokenizer metadata/vocabulary to JSON alongside a model snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tokenizer.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_tokenizer(path: Path) -> Tokenizer:
    """Restore a tokenizer saved via `save_tokenizer`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    kind = payload.get("kind")
    if kind == "char":
        return CharTokenizer.from_dict(payload)
    if kind == "tiktoken":
        return TiktokenTokenizer.from_dict(payload)
    raise ValueError(f"Unknown serialized tokenizer kind: {kind!r} in {path}.")
