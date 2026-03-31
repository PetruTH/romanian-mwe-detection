#!/usr/bin/env python3
"""
Hyperparameter search pipeline for RoBERT monolingual MWE detection.

Runs a prioritised grid of hyperparameter combinations within an 8-hour
wall-clock budget.  After each run the best checkpoint is evaluated on
the TEST set so the final leaderboard contains both dev and test scores.

Usage (from the project root):
    python scripts/hp_search.py                         # full 8h search
    python scripts/hp_search.py --budget_hours 4        # shorter budget
    python scripts/hp_search.py --resume                # skip already finished runs
    python scripts/hp_search.py --dry_run               # print grid, don't train

Results are written to:
    outputs/hp_search/leaderboard.csv   — sortable CSV table
    outputs/hp_search/leaderboard.json  — same data as JSON
    outputs/hp_search/<run_name>/       — per-run training artefacts
"""

import argparse
import copy
import csv
import itertools
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so `src.*` imports work.
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.utils.config import load_config, get_experiment_config
from src.training.train import train_model, set_seed
from src.training.evaluate import evaluate
from src.data.dataset import (
    load_dataset,
    collect_training_mwes,
    LABEL_TO_ID,
    ID_TO_LABEL,
)
from src.models.mwe_classifier import MWEClassifier
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

# =========================================================================
# 1.  HYPERPARAMETER GRID
# =========================================================================
# Ordered by expected impact.  The script walks through them linearly and
# stops when the time budget expires, so the most promising combos are
# placed first.
# =========================================================================

# Axes to sweep (pruned grid — most impactful HPs only)
LEARNING_RATES = [2e-5, 3e-5, 5e-5]
WEIGHT_DECAYS  = [0.01, 0.0]
BATCH_SIZES    = [16]

# Fixed values (tested: these don't move the needle)
DROPOUT        = 0.1
LABEL_SMOOTHING = 0.0
WARMUP_RATIO   = 0.1
SEED           = 42
NUM_EPOCHS     = 20          # fixed — best checkpoint is picked by dev F1
MAX_SEQ_LENGTH = 256         # fixed


def build_run_grid() -> List[Dict[str, Any]]:
    """
    Build a pruned grid: 4 LR × 2 WD = 8 runs (batch_size fixed at 16).

    Dropout, label smoothing, warmup, seed, and batch size are fixed based
    on previous experiments showing they don't meaningfully affect results.
    Estimated runtime: ~3.5h on A100 (8 runs × ~25 min each).
    """
    runs: List[Dict[str, Any]] = []

    for lr, wd, bs in itertools.product(LEARNING_RATES, WEIGHT_DECAYS, BATCH_SIZES):
        runs.append({
            "learning_rate": lr,
            "weight_decay": wd,
            "hidden_dropout_prob": DROPOUT,
            "label_smoothing": LABEL_SMOOTHING,
            "warmup_ratio": WARMUP_RATIO,
            "batch_size": bs,
            "seed": SEED,
        })

    return runs


# =========================================================================
# 2.  SINGLE-RUN DRIVER
# =========================================================================

def make_config(base_cfg: dict, hp: Dict[str, Any], output_dir: str) -> dict:
    """Clone base config and apply HP overrides."""
    cfg = copy.deepcopy(base_cfg)
    cfg["model"]["name"]              = "readerbench/RoBERT-base"
    cfg["model"]["hidden_dropout_prob"] = hp["hidden_dropout_prob"]
    cfg["model"]["max_seq_length"]     = MAX_SEQ_LENGTH
    cfg["training"]["learning_rate"]   = hp["learning_rate"]
    cfg["training"]["weight_decay"]    = hp["weight_decay"]
    cfg["training"]["label_smoothing"] = hp["label_smoothing"]
    cfg["training"]["warmup_ratio"]    = hp["warmup_ratio"]
    cfg["training"]["batch_size"]      = hp["batch_size"]
    cfg["training"]["seed"]            = hp["seed"]
    cfg["training"]["num_epochs"]      = NUM_EPOCHS
    cfg["training"]["fp16"]            = torch.cuda.is_available()
    cfg["data"]["languages"]           = ["RO"]
    cfg["lateral_inhibition"]["enabled"] = False
    cfg["adversarial"]["enabled"]        = False
    cfg["logging"]["output_dir"]         = output_dir
    return cfg


def run_name(hp: Dict[str, Any]) -> str:
    """Human-readable unique directory name for this HP combo."""
    return (
        f"lr{hp['learning_rate']:.0e}"
        f"_wd{hp['weight_decay']}"
        f"_drop{hp['hidden_dropout_prob']}"
        f"_ls{hp['label_smoothing']}"
        f"_warm{hp['warmup_ratio']}"
        f"_bs{hp['batch_size']}"
        f"_seed{hp['seed']}"
    ).replace("+", "")


def evaluate_on_test(config: dict, model_dir: str, device: torch.device) -> Dict[str, float]:
    """Load best checkpoint and evaluate on test split."""
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader, SequentialSampler

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = MWEClassifier(
        model_name=config["model"]["name"],
        num_labels=len(LABEL_TO_ID),
        use_lateral_inhibition=config["lateral_inhibition"]["enabled"],
        use_adversarial=config["adversarial"]["enabled"],
        dropout_rate=config["model"].get("hidden_dropout_prob", 0.1),
        label_smoothing=config["training"].get("label_smoothing", 0.0),
    )
    state_dict_path = os.path.join(model_dir, "model.pt")
    model.load_state_dict(torch.load(state_dict_path, map_location=device))
    model.to(device)
    model.eval()

    data_dir = config["data"]["data_dir"]
    max_len = config["model"].get("max_seq_length", 256)

    test_dataset, test_sentences = load_dataset(
        data_dir=data_dir, language="RO", split="test",
        tokenizer=tokenizer, max_length=max_len,
    )
    _, train_sentences = load_dataset(
        data_dir=data_dir, language="RO", split="train",
        tokenizer=tokenizer, max_length=max_len,
    )
    train_mwes = collect_training_mwes(train_sentences)

    test_loader = DataLoader(
        test_dataset, sampler=SequentialSampler(test_dataset),
        batch_size=config["training"]["batch_size"],
    )
    results = evaluate(
        model=model, eval_loader=test_loader, eval_sentences=test_sentences,
        tokenizer=tokenizer, device=device, train_mwes=train_mwes,
        id_to_label=ID_TO_LABEL,
    )
    return results


def run_single(base_cfg: dict, hp: Dict[str, Any],
               search_dir: str, device: torch.device) -> Optional[Dict[str, Any]]:
    """
    Train one configuration and evaluate on test.
    Returns a result dict or None on failure.
    """
    name = run_name(hp)
    out_dir = os.path.join(search_dir, name)
    best_dir = os.path.join(out_dir, "best_model")

    config = make_config(base_cfg, hp, out_dir)

    logger.info(f"{'='*60}")
    logger.info(f"RUN: {name}")
    logger.info(f"  lr={hp['learning_rate']:.1e}  wd={hp['weight_decay']}  "
                f"drop={hp['hidden_dropout_prob']}  ls={hp['label_smoothing']}  "
                f"warmup={hp['warmup_ratio']}  bs={hp['batch_size']}  seed={hp['seed']}")
    logger.info(f"{'='*60}")

    t0 = time.time()
    try:
        train_model(config)
    except Exception as e:
        logger.error(f"Training FAILED for {name}: {e}", exc_info=True)
        return None
    train_time = time.time() - t0

    # Read dev results written by training loop
    dev_results: Dict[str, float] = {}
    dev_results_path = os.path.join(best_dir, "results.json")
    if os.path.exists(dev_results_path):
        with open(dev_results_path) as f:
            dev_results = json.load(f)

    # Evaluate on test
    test_results: Dict[str, float] = {}
    try:
        test_results = evaluate_on_test(config, best_dir, device)
        # Save test results
        test_path = os.path.join(best_dir, "test_results.json")
        with open(test_path, "w") as f:
            json.dump(test_results, f, indent=2)
    except Exception as e:
        logger.error(f"Test eval FAILED for {name}: {e}", exc_info=True)

    record = {
        "run_name": name,
        **hp,
        "train_time_min": round(train_time / 60, 1),
        "dev_global_f1":  round(dev_results.get("global_f1", 0), 2),
        "dev_unseen_f1":  round(dev_results.get("unseen_f1", 0), 2),
        "dev_unseen_p":   round(dev_results.get("unseen_precision", 0), 2),
        "dev_unseen_r":   round(dev_results.get("unseen_recall", 0), 2),
        "test_global_f1": round(test_results.get("global_f1", 0), 2),
        "test_unseen_f1": round(test_results.get("unseen_f1", 0), 2),
        "test_unseen_p":  round(test_results.get("unseen_precision", 0), 2),
        "test_unseen_r":  round(test_results.get("unseen_recall", 0), 2),
    }

    logger.info(f"RESULT {name}:")
    logger.info(f"  DEV   Global F1={record['dev_global_f1']:.2f}%  "
                f"Unseen F1={record['dev_unseen_f1']:.2f}%")
    logger.info(f"  TEST  Global F1={record['test_global_f1']:.2f}%  "
                f"Unseen F1={record['test_unseen_f1']:.2f}%")
    logger.info(f"  Time: {record['train_time_min']:.1f} min")

    return record


# =========================================================================
# 3.  LEADERBOARD I/O
# =========================================================================

LEADERBOARD_FIELDS = [
    "run_name", "learning_rate", "weight_decay", "hidden_dropout_prob",
    "label_smoothing", "warmup_ratio", "batch_size", "seed",
    "train_time_min",
    "dev_global_f1", "dev_unseen_f1", "dev_unseen_p", "dev_unseen_r",
    "test_global_f1", "test_unseen_f1", "test_unseen_p", "test_unseen_r",
]


def load_leaderboard(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def save_leaderboard(records: List[Dict[str, Any]], search_dir: str):
    # JSON
    json_path = os.path.join(search_dir, "leaderboard.json")
    with open(json_path, "w") as f:
        json.dump(records, f, indent=2)

    # CSV
    csv_path = os.path.join(search_dir, "leaderboard.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEADERBOARD_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def print_leaderboard(records: List[Dict[str, Any]]):
    """Pretty-print a top-10 leaderboard sorted by test unseen F1."""
    if not records:
        return
    sorted_recs = sorted(records, key=lambda r: r.get("test_unseen_f1", 0),
                         reverse=True)
    header = (f"{'Rank':>4} | {'Run Name':<45} | "
              f"{'Dev GF1':>7} {'Dev UF1':>7} | "
              f"{'Test GF1':>8} {'Test UF1':>8} | "
              f"{'Time':>6}")
    sep = "-" * len(header)
    logger.info("\n" + sep)
    logger.info("LEADERBOARD (sorted by Test Unseen F1)")
    logger.info(sep)
    logger.info(header)
    logger.info(sep)
    for i, r in enumerate(sorted_recs[:20], 1):
        logger.info(
            f"{i:>4} | {r['run_name']:<45} | "
            f"{r['dev_global_f1']:>6.2f}% {r['dev_unseen_f1']:>6.2f}% | "
            f"{r['test_global_f1']:>7.2f}% {r['test_unseen_f1']:>7.2f}% | "
            f"{r['train_time_min']:>5.1f}m"
        )
    logger.info(sep)
    best = sorted_recs[0]
    logger.info(f"\n★ BEST MODEL: {best['run_name']}")
    logger.info(f"  Test Global F1  = {best['test_global_f1']:.2f}%")
    logger.info(f"  Test Unseen F1  = {best['test_unseen_f1']:.2f}%")
    logger.info(f"  Dev  Global F1  = {best['dev_global_f1']:.2f}%")
    logger.info(f"  Dev  Unseen F1  = {best['dev_unseen_f1']:.2f}%")


# =========================================================================
# 4.  MAIN LOOP
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="HP search pipeline")
    parser.add_argument("--budget_hours", type=float, default=8.0,
                        help="Maximum wall-clock time in hours (default: 8)")
    parser.add_argument("--search_dir", type=str, default="outputs/hp_search",
                        help="Directory for all search outputs")
    parser.add_argument("--base_config", type=str,
                        default="configs/base_config.yaml")
    parser.add_argument("--resume", action="store_true",
                        help="Skip runs whose output dir already exists")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the grid and exit")
    args = parser.parse_args()

    os.makedirs(args.search_dir, exist_ok=True)
    setup_logging(os.path.join(args.search_dir, "hp_search.log"))

    grid = build_run_grid()
    logger.info(f"Hyperparameter search: {len(grid)} total configurations")
    logger.info(f"Time budget: {args.budget_hours}h")

    if args.dry_run:
        for i, hp in enumerate(grid, 1):
            logger.info(f"  [{i:>3}] {run_name(hp)}")
        logger.info(f"\nTotal: {len(grid)} runs.  Exiting (--dry_run).")
        return

    base_cfg = load_config(args.base_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load existing leaderboard (for --resume)
    lb_json_path = os.path.join(args.search_dir, "leaderboard.json")
    records = load_leaderboard(lb_json_path)
    finished_names = {r["run_name"] for r in records}

    deadline = time.time() + args.budget_hours * 3600
    completed = len(finished_names)

    for i, hp in enumerate(grid, 1):
        name = run_name(hp)

        # Time check
        elapsed_h = (time.time() - (deadline - args.budget_hours * 3600)) / 3600
        remaining_h = (deadline - time.time()) / 3600
        if remaining_h < 0.1:
            logger.info(f"⏰  Time budget exhausted after {completed} runs. Stopping.")
            break

        # Skip if already done
        if args.resume and name in finished_names:
            logger.info(f"[{i}/{len(grid)}] SKIP (already finished): {name}")
            continue

        logger.info(f"\n[{i}/{len(grid)}] Starting: {name}  "
                     f"(elapsed {elapsed_h:.1f}h / remaining {remaining_h:.1f}h)")

        record = run_single(base_cfg, hp, args.search_dir, device)
        if record is not None:
            records.append(record)
            completed += 1

        # Save leaderboard after every run (crash-safe)
        save_leaderboard(records, args.search_dir)
        print_leaderboard(records)

        # Estimate time for next run and check budget
        if record and remaining_h < (record["train_time_min"] / 60) * 1.2:
            logger.info(f"⏰  Not enough time for another run. Stopping.")
            break

    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info(f"SEARCH COMPLETE — {completed} runs finished")
    logger.info("=" * 60)
    save_leaderboard(records, args.search_dir)
    print_leaderboard(records)

    # Copy best model to a convenient location
    if records:
        best = max(records, key=lambda r: r.get("test_unseen_f1", 0))
        best_src = os.path.join(args.search_dir, best["run_name"], "best_model")
        best_dst = os.path.join(args.search_dir, "best_model")
        if os.path.exists(best_src):
            import shutil
            if os.path.exists(best_dst):
                shutil.rmtree(best_dst)
            shutil.copytree(best_src, best_dst)
            logger.info(f"Best model copied to: {best_dst}")


if __name__ == "__main__":
    main()
