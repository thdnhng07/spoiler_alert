"""Zero-shot LLM labels for a table of blind items (audit batches, or H for M6). Runs on Colab.

Usage (Colab, GPU):
    python scripts/llm_label.py --config configs/llm_zero_shot.yaml --limit 50   # timing run
    python scripts/llm_label.py --config configs/llm_zero_shot.yaml

Resumable: rows already in the output are skipped, and results are appended after every batch,
so a disconnected Colab session loses at most one batch. The output holds IDs and labels only;
raw generations (which can quote review text) go to `raw_output` under data/ only if asked for.

CLAUDE.md: ask the team before any run expected to take more than about an hour of GPU time.
Do a --limit run first and extrapolate from its timing.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.audit.blinding import blind_view  # noqa: E402
from spoiler_shield.models import llm  # noqa: E402
from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import read_table  # noqa: E402

OUTPUT_COLUMNS = ("item_id", "llm_spoiler", "llm_type", "llm_confidence", "p_yes", "parse_ok",
                  "model", "prompt_version")


def load_model(cfg: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=cfg.get("revision"))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"revision": cfg.get("revision"), "device_map": "auto"}
    if cfg.get("quantization") == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    else:
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return tokenizer, model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, help="label at most this many new items")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    items_path = resolve_path(cfg["inputs"]["items"])
    out_path = resolve_path(cfg["outputs"]["labels"])
    items = blind_view(read_table(items_path))  # the LLM sees exactly what annotators see
    done: set[str] = set()
    if out_path.exists() and out_path.stat().st_size > 0:
        done = set(read_table(out_path)["item_id"])
    todo = items[~items["item_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(items)} items, {len(done)} already labelled, {len(todo)} to do")
    if todo.empty:
        return 0

    import torch

    torch.manual_seed(int(cfg.get("seed", 0)))
    tokenizer, model = load_model(cfg)
    token_ids = llm.answer_token_ids(lambda t: tokenizer.encode(t, add_special_tokens=False))
    raw_path = resolve_path(cfg["outputs"]["raw_output"]) if cfg["outputs"].get("raw_output") else None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists() or out_path.stat().st_size == 0
    batch_size = int(cfg.get("batch_size", 8))
    start = time.time()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(OUTPUT_COLUMNS))
        if new_file:
            writer.writeheader()
        for lo in range(0, len(todo), batch_size):
            batch = todo.iloc[lo:lo + batch_size]
            prompts = [tokenizer.apply_chat_template(llm.build_messages(row), tokenize=False,
                                                     add_generation_prompt=True) + llm.ANSWER_PREFIX
                       for row in batch.to_dict("records")]
            enc = tokenizer(prompts, return_tensors="pt", padding=True,
                            add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=int(cfg.get("max_new_tokens", 24)),
                                     do_sample=False, temperature=None, top_p=None, top_k=None,
                                     repetition_penalty=1.0, output_logits=True,
                                     return_dict_in_generate=True,
                                     pad_token_id=tokenizer.pad_token_id)
            first_logits = out.logits[0].float().cpu().numpy()  # raw logits, first answer token
            texts = tokenizer.batch_decode(out.sequences[:, enc["input_ids"].shape[1]:],
                                           skip_special_tokens=True)
            for k, (item_id, text) in enumerate(zip(batch["item_id"], texts)):
                label = llm.parse_answer(llm.ANSWER_PREFIX + text)
                writer.writerow({"item_id": item_id, "llm_spoiler": label.spoiler,
                                 "llm_type": label.spoiler_type,
                                 "llm_confidence": label.confidence,
                                 "p_yes": llm.yes_probability(first_logits[k], token_ids),
                                 "parse_ok": int(label.parse_ok), "model": cfg["model"],
                                 "prompt_version": llm.PROMPT_VERSION})
                if raw_path is not None:
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(raw_path, "a", encoding="utf-8") as raw:
                        raw.write(f"{item_id}\t{text!r}\n")
            f.flush()
            done_now = lo + len(batch)
            rate = (time.time() - start) / done_now
            print(f"{done_now}/{len(todo)} labelled, {rate:.2f} s/item")

    write_manifest(out_path.with_suffix(".manifest.json"), config=cfg,
                   inputs={"items": items_path},
                   extra={"stage": "LLM labels", "prompt_version": llm.PROMPT_VERSION,
                          "model_commit": getattr(model.config, "_commit_hash", None),
                          "seconds": round(time.time() - start, 1), "n_new": len(todo)})
    print(f"labels -> {display_path(out_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
