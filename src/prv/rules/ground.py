"""Grounding check: is a claim about a fare rule supported by the retrieved passages?

Two tests, both must pass:
- numbers: every number in the claim appears in one passage (small NLI models are weak with numbers);
- entailment: a natural-language inference model says that passage entails the claim, with
  probability >= ENTAIL_THRESHOLD.

The NLI model is nli-deberta-v3-xsmall (ONNX, quantized; labels contradiction / entailment / neutral).
It reads at most 512 tokens, so a long passage is scored in windows of whole lines and the best window
counts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from prv.rules.corpus import Passage
from prv.rules.dense import model_dir

ENTAIL_THRESHOLD = 0.5
WINDOW_WORDS = 120
NLI_MODEL = "Xenova/nli-deberta-v3-xsmall"
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


class NLI(Protocol):
    def probs(self, premise: str, hypothesis: str) -> dict[str, float]: ...


def numbers_in(text: str) -> set[int | float]:
    """Every number in a text, normalised: 'INR 3,500' -> 3500, '300.00' -> 300."""
    out: set[int | float] = set()
    for match in _NUMBER.findall(text):
        value = float(match.replace(",", "").rstrip("."))
        out.add(int(value) if value.is_integer() else value)
    return out


def windows(text: str, max_words: int = WINDOW_WORDS) -> list[str]:
    """Whole-line windows of at most `max_words` words (a single longer line is its own window)."""
    out: list[str] = []
    current: list[str] = []
    words = 0
    for line in text.split("\n"):
        n = len(line.split())
        if current and words + n > max_words:
            out.append("\n".join(current))
            current, words = [], 0
        current.append(line)
        words += n
    if current:
        out.append("\n".join(current))
    return out


@dataclass(frozen=True)
class Grounding:
    grounded: bool
    passage_id: str | None
    entailment: float
    contradiction: float
    numbers_ok: bool
    missing_numbers: list[int | float] = field(default_factory=list)


class GroundingChecker:
    def __init__(self, nli: NLI, threshold: float = ENTAIL_THRESHOLD, window_words: int = WINDOW_WORDS) -> None:
        self.nli = nli
        self.threshold = threshold
        self.window_words = window_words

    def check(self, claim: str, passages: list[Passage]) -> Grounding:
        if not passages:
            return Grounding(False, None, 0.0, 0.0, False, sorted(numbers_in(claim)))
        wanted = numbers_in(claim)
        best: tuple[float, float, Passage] | None = None
        for passage in passages:
            scores = [self.nli.probs(window, claim) for window in windows(passage.text, self.window_words)]
            top = max(scores, key=lambda s: s["entailment"])
            if best is None or top["entailment"] > best[0]:
                best = (top["entailment"], max(s["contradiction"] for s in scores), passage)
        entail, contradiction, passage = best
        missing = sorted(wanted - numbers_in(passage.text))
        return Grounding(grounded=entail >= self.threshold and not missing, passage_id=passage.passage_id,
                         entailment=entail, contradiction=contradiction, numbers_ok=not missing,
                         missing_numbers=missing)


class OnnxNLI:
    """nli-deberta-v3-xsmall through onnxruntime; downloaded once into the model folder."""

    def __init__(self, model: str = NLI_MODEL, cache_dir: Path | None = None) -> None:
        import os

        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        cache = str(cache_dir or model_dir())
        self.session = ort.InferenceSession(hf_hub_download(model, "onnx/model_quantized.onnx", cache_dir=cache),
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(hf_hub_download(model, "tokenizer.json", cache_dir=cache))
        self.tokenizer.enable_truncation(max_length=512, strategy="only_first")
        config = json.loads(Path(hf_hub_download(model, "config.json", cache_dir=cache)).read_text(encoding="utf-8"))
        self.labels = [config["id2label"][str(k)].lower() for k in range(len(config["id2label"]))]
        self.inputs = {i.name for i in self.session.get_inputs()}

    def probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        encoded = self.tokenizer.encode(premise, hypothesis)
        feed = {"input_ids": np.array([encoded.ids], dtype=np.int64),
                "attention_mask": np.array([encoded.attention_mask], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.array([encoded.type_ids], dtype=np.int64)
        logits = self.session.run(None, feed)[0][0]
        exp = np.exp(logits - logits.max())
        return dict(zip(self.labels, (exp / exp.sum()).tolist(), strict=True))
