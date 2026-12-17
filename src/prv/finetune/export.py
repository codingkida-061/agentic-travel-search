"""Files for the Colab/Kaggle notebook: chat-format training data and the evaluation prompts.

The notebook needs no project code: it trains on TRAIN_CHAT/DEV_CHAT and answers each prompt of
PROMPTS_ZERO (fine-tuned models) or PROMPTS_FEW (prompted baselines, 8 fixed examples). GOLD stays here and
is what prv.eval.planner scores against.

Evaluation tracks:
- planner_fresh: held-out routes, phrasings that neither the training data nor the rule-based planner has
  seen. The main RQ3 comparison.
- planner_test: held-out routes, the benchmark phrasings (the rule planner was refined on these in Phase 1).
- real_fare: the real fare track, read relative to its search day.
- real_policy: fare-rule questions; no date in their plans, so a fixed day.

    uv run python -m prv.finetune.export --bench data/bench --finetune data/finetune --out data/finetune/colab
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

from prv.bench.items import BenchItem, read_jsonl
from prv.finetune import (
    COLAB_DIR,
    DEV_CHAT,
    GOLD,
    PROMPTS_FEW,
    PROMPTS_ZERO,
    TRAIN_CHAT,
    UPLOAD_FILES,
    UPLOAD_ZIP,
)
from prv.planners.llm_planner import Example, planner_messages
from prv.planners.plan_json import to_target
from prv.schema import SearchPlan

POLICY_TODAY = date(2026, 10, 24)  # the last day of the logs
PLAN_TYPES = ("fare", "policy", "personalised", "composite")

EvalItem = tuple[str, BenchItem, date]  # (track, item, today)


def _today(item: BenchItem) -> date:
    return date.fromisoformat(item.context["today"])


def eval_items(bench_dir: Path, finetune_dir: Path) -> list[EvalItem]:
    items: list[EvalItem] = [(f"planner_{split}", item, _today(item)) for split in ("fresh", "test")
                             for item in read_jsonl(finetune_dir / f"planner_{split}.jsonl")]
    items += [("real_fare", item, date.fromisoformat(item.context["as_of"]))
              for item in read_jsonl(bench_dir / "real_fare.jsonl")]
    items += [("real_policy", item, POLICY_TODAY) for item in read_jsonl(bench_dir / "real_policy.jsonl")]
    return items


def pick_examples(train: Sequence[BenchItem], per_type: int = 2, seed: int = 0) -> list[Example]:
    """The same few-shot examples for every prompted model: `per_type` of each plan type."""
    rng = random.Random(seed)
    ordered = sorted(train, key=lambda item: item.item_id)
    examples: list[Example] = []
    for plan_type in PLAN_TYPES:
        for item in rng.sample([i for i in ordered if i.problem_type == plan_type], per_type):
            examples.append((item.query, _today(item), SearchPlan.model_validate(item.plan)))
    return examples


def chat_row(item: BenchItem) -> dict:
    messages = planner_messages(item.query, _today(item))
    messages.append({"role": "assistant", "content": to_target(SearchPlan.model_validate(item.plan))})
    return {"messages": messages}


def _write(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_colab_files(finetune_dir: Path, bench_dir: Path, out: Path) -> dict[str, int]:
    train = read_jsonl(finetune_dir / "planner_train.jsonl")
    dev = read_jsonl(finetune_dir / "planner_dev.jsonl")
    evaluated = eval_items(bench_dir, finetune_dir)
    examples = pick_examples(train)
    return {
        TRAIN_CHAT: _write(out / TRAIN_CHAT, map(chat_row, train)),
        DEV_CHAT: _write(out / DEV_CHAT, map(chat_row, dev)),
        PROMPTS_ZERO: _write(out / PROMPTS_ZERO, (
            {"item_id": item.item_id, "track": track, "messages": planner_messages(item.query, today)}
            for track, item, today in evaluated)),
        PROMPTS_FEW: _write(out / PROMPTS_FEW, (
            {"item_id": item.item_id, "track": track, "messages": planner_messages(item.query, today, examples)}
            for track, item, today in evaluated)),
        GOLD: _write(out / GOLD, (
            {"item_id": item.item_id, "track": track, "today": today.isoformat(), "query": item.query,
             "plan": item.plan} for track, item, today in evaluated)),
    }


def zip_upload(out: Path) -> Path:
    """UPLOAD_FILES in one zip, the only file that goes to Google Drive or Kaggle."""
    path = out / UPLOAD_ZIP
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in UPLOAD_FILES:
            archive.write(out / name, arcname=name)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the planner files for the Colab notebook")
    parser.add_argument("--bench", type=Path, default=Path("data/bench"))
    parser.add_argument("--finetune", type=Path, default=Path("data/finetune"))
    parser.add_argument("--out", type=Path, default=COLAB_DIR)
    args = parser.parse_args()
    counts = write_colab_files(args.finetune, args.bench, args.out)
    for name, count in counts.items():
        size = (args.out / name).stat().st_size / 1e6
        print(f"{name:20s} {count:6d} rows  {size:6.1f} MB")
    upload = zip_upload(args.out)
    print(f"upload this file only: {upload} ({upload.stat().st_size / 1e6:.1f} MB); {GOLD} stays here")


if __name__ == "__main__":
    main()
