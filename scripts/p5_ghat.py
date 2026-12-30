"""P5: cross-fitted g-hat, the sets H / random control / F, provisional c-hat, audit-book frame.

Usage:
    python scripts/p5_ghat.py --config configs/p5_ghat.yaml

Run scripts/p4_embed.py first. Only training tags are used to fit anything; C is chosen on
validation tags. Test tags are read only at the end, to split the audit-book frame into tagged
and untagged sentences, which is the audit design and not a model input. No sample is drawn here:
the audit samples wait for the registered pre-registration (audit/preregistration.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # until P0 adds packaging

from spoiler_shield.runinfo import display_path, load_config, resolve_path, write_manifest  # noqa: E402
from spoiler_shield.tables import read_table, write_table  # noqa: E402
from spoiler_shield.treatments import ghat  # noqa: E402

SAMPLES = ("train", "validation", "test")


def load(inputs: dict[str, Path], name: str, split_hash: str) -> tuple[pd.DataFrame, np.ndarray]:
    """IDs, works and (except for test) tags of a P2 sample, with its SBERT vectors in order."""
    columns = ["sentence_id", "work_id", "split_hash"] + ([] if name == "test" else ["tag"])
    df = read_table_columns(inputs[name], columns)
    if set(df["split_hash"]) != {split_hash}:
        raise SystemExit(f"{display_path(inputs[name])} does not carry the frozen split hash; rerun P2")
    folder = inputs["embeddings_dir"]
    if not (folder / f"{name}.npy").exists():
        raise SystemExit(f"run scripts/p4_embed.py first; no embeddings for {name}")
    ids = read_table(folder / f"{name}_ids.parquet")["sentence_id"]
    if not ids.equals(df["sentence_id"]):
        raise SystemExit(f"{name}: the embeddings are not in the sample's order; rerun p4_embed.py")
    return df.drop(columns="split_hash"), np.load(folder / f"{name}.npy")


def read_table_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=columns)
    for col in {"sentence_id", "work_id"} & set(columns):
        df[col] = df[col].astype(str)
    return df.reset_index(drop=True)


def describe(g: np.ndarray) -> dict[str, float]:
    return {"mean": float(g.mean()), "median": float(np.median(g)), "min": float(g.min()),
            "max": float(g.max())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    inputs = {k: resolve_path(v) for k, v in cfg["inputs"].items()}
    out = {k: resolve_path(v) for k, v in cfg["outputs"].items()}
    split_hash = json.loads(inputs["split_manifest"].read_text(encoding="utf-8"))["split_hash"]

    train, x_train = load(inputs, "train", split_hash)
    val, x_val = load(inputs, "validation", split_hash)
    y_train, y_val = train["tag"].to_numpy(int), val["tag"].to_numpy(int)

    # 1. C on validation tags, then g-hat on all of train for the evaluation sentences.
    c, grid = ghat.select_c(x_train, y_train, x_val, y_val, cfg["C_grid"])
    print(f"C={c} (validation log loss)")
    full = ghat.make_model(c).fit(x_train, y_train)
    test, x_test = load(inputs, "test", split_hash)
    g_val = full.predict_proba(x_val)[:, 1]
    g_test = full.predict_proba(x_test)[:, 1]
    del x_val, x_test

    # 2. Out-of-fold g-hat on train, grouped by work.
    g, fold = ghat.cross_fit(x_train, y_train, train["work_id"].to_numpy(), c, int(cfg["n_folds"]))
    del x_train
    if np.isnan(g).any():
        raise SystemExit("some training sentences have no out-of-fold score")
    for k in range(int(cfg["n_folds"])):
        held, rest = set(train.loc[fold == k, "work_id"]), set(train.loc[fold != k, "work_id"])
        if held & rest:
            raise SystemExit(f"fold {k} shares works with the other folds")

    # 3. The sets.
    share = float(cfg["mined_share"])
    h = ghat.top_untagged(train["sentence_id"], g, y_train, share)
    rc = ghat.random_untagged(train["sentence_id"], y_train, int(h.sum()), cfg["random_control_label"])
    f = ghat.flagged(g, y_train)
    c_hat = ghat.provisional_c(g, y_train)
    h_cutoff = float(g[h].min())

    g_train = train[["sentence_id", "work_id", "tag"]].assign(fold=fold, g=g)
    write_table(g_train, out["g_train"])
    g_eval = pd.concat([val[["sentence_id"]].assign(split="validation", g=g_val),
                        test[["sentence_id"]].assign(split="test", g=g_test)], ignore_index=True)
    write_table(g_eval, out["g_eval"])
    sets = pd.concat([train.loc[m, ["sentence_id"]].assign(set=name)
                      for name, m in (("H", h), ("random_control", rc), ("F", f))], ignore_index=True)
    write_table(sets, out["sets"])

    # 4. Audit-book frame: test tags are read here and nowhere above.
    audit_works = set(read_table(inputs["audit_books"])["work_id"])
    tags = read_table_columns(inputs["test"], ["sentence_id", "tag"])
    if not tags["sentence_id"].equals(test["sentence_id"]):
        raise SystemExit("test sample changed while running")
    frame = test.assign(tag=tags["tag"].to_numpy(int), g=g_test)
    frame = frame[frame["work_id"].isin(audit_works)].reset_index(drop=True)
    frame_tag = frame["tag"].to_numpy()
    frame["mined_pool"] = ghat.top_untagged(frame["sentence_id"], frame["g"].to_numpy(), frame_tag, share)
    write_table(frame, out["audit_frame"])
    untagged_g = frame.loc[frame_tag == 0, "g"].to_numpy()

    stats = {
        "C": c,
        "n_folds": int(cfg["n_folds"]),
        "train": {"sentences": len(train), "tagged": int(y_train.sum()),
                  "tag_rate": float(y_train.mean()),
                  "oof_g_tagged": describe(g[y_train == 1]), "oof_g_untagged": describe(g[y_train == 0]),
                  "oof_ap": ghat.average_precision_score(y_train, g),
                  "fold_sentences": np.bincount(fold).tolist()},
        "validation": {"sentences": len(val), "tag_rate": float(y_val.mean()),
                       "ap": ghat.average_precision_score(y_val, g_val),
                       "mean_g": float(g_val.mean())},
        "provisional_c_hat": c_hat,
        "provisional_c_hat_note": "mean out-of-fold g-hat over tagged training sentences "
                                  "(Elkan and Noto); assumes tagging at random among spoilers",
        "implied_spoiler_share": float(y_train.mean()) / c_hat,
        "implied_spoiler_share_note": "training tag rate / provisional c-hat",
        "sets": {"untagged": int((y_train == 0).sum()), "H": int(h.sum()),
                 "H_g_cutoff": h_cutoff, "random_control": int(rc.sum()), "F": int(f.sum()),
                 "F_g_cutoff": c_hat,
                 "H_and_F": ghat.overlap(h, f), "H_and_random_control": ghat.overlap(h, rc),
                 "F_and_random_control": ghat.overlap(f, rc)},
        "audit_frame": {"books": int(frame["work_id"].nunique()), "sentences": len(frame),
                        "tagged": int(frame_tag.sum()), "untagged": int((frame_tag == 0).sum()),
                        "mined_pool": int(frame["mined_pool"].sum()),
                        "mined_pool_g_cutoff": float(frame.loc[frame["mined_pool"], "g"].min()),
                        "untagged_above_train_H_cutoff": int((untagged_g >= h_cutoff).sum()),
                        "untagged_above_c_hat": int((untagged_g > c_hat).sum()),
                        "untagged_g_quantiles": {str(q): float(np.quantile(untagged_g, q))
                                                 for q in cfg["frame_quantiles"]}},
    }
    stats_dir = out["stats_dir"]
    stats_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(stats_dir / "c_grid.csv", index=False, float_format="%.6g")
    (stats_dir / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_manifest(stats_dir / "manifest.json", config=cfg,
                   inputs={"split_manifest": inputs["split_manifest"], "audit_books": inputs["audit_books"],
                           "embed_manifest": inputs["embed_manifest"],
                           **{n: inputs[n] for n in SAMPLES},
                           "embeddings": [inputs["embeddings_dir"] / f"{n}.npy" for n in SAMPLES]},
                   extra={"stage": "P5", "split_hash": split_hash})
    s = stats["sets"]
    print(f"c-hat {c_hat:.4f}; H {s['H']:,}; F {s['F']:,}; H and F {s['H_and_F']['both']:,}; "
          f"audit mined pool {stats['audit_frame']['mined_pool']}")
    print(f"results: {display_path(stats_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
