"""
Main entry point for Romanian MWE Detection experiments.

Reproduces the experiments from:
  "Romanian Multiword Expression Detection Using Multilingual
  Adversarial Training and Lateral Inhibition" (Avram et al., 2023)

Usage:
    # Run a specific experiment from experiment_config.yaml:
    python -m src.main --experiment monolingual_robert

    # Run with custom base config:
    python -m src.main --base_config configs/base_config.yaml \\
                       --experiment_config configs/experiment_config.yaml \\
                       --experiment multilingual_xlmr_adv_li

    # Run all experiments sequentially:
    python -m src.main --run_all

    # Evaluate a trained model on test set:
    python -m src.main --evaluate --model_dir outputs/monolingual_robert/best_model
"""

import os
import sys
import argparse
import logging

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.config import load_config, get_experiment_config
from src.training.train import train_model
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Romanian MWE Detection - Paper Reproduction"
    )

    parser.add_argument(
        "--base_config",
        type=str,
        default="configs/base_config.yaml",
        help="Path to base configuration file.",
    )
    parser.add_argument(
        "--experiment_config",
        type=str,
        default="configs/experiment_config.yaml",
        help="Path to experiment configuration file.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Name of the experiment to run (from experiment_config.yaml).",
    )
    parser.add_argument(
        "--run_all",
        action="store_true",
        help="Run all experiments defined in experiment_config.yaml.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run evaluation only (requires --model_dir).",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Directory of trained model for evaluation.",
    )

    # Override individual config values from command line
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--use_lateral_inhibition", action="store_true", default=None
    )
    parser.add_argument(
        "--use_adversarial", action="store_true", default=None
    )
    parser.add_argument(
        "--fp16", action="store_true", default=None,
        help="Enable FP16 mixed precision training.",
    )

    return parser.parse_args()


def apply_cli_overrides(config: dict, args) -> dict:
    """Apply command-line argument overrides to config."""
    if args.model_name:
        config["model"]["name"] = args.model_name
    if args.learning_rate:
        config["training"]["learning_rate"] = args.learning_rate
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.num_epochs:
        config["training"]["num_epochs"] = args.num_epochs
    if args.seed:
        config["training"]["seed"] = args.seed
    if args.output_dir:
        config["logging"]["output_dir"] = args.output_dir
    if args.use_lateral_inhibition is not None:
        config["lateral_inhibition"]["enabled"] = args.use_lateral_inhibition
    if args.use_adversarial is not None:
        config["adversarial"]["enabled"] = args.use_adversarial
    if args.fp16 is not None:
        config["training"]["fp16"] = args.fp16
    return config


def run_single_experiment(
    experiment_name: str,
    base_config_path: str,
    experiment_config_path: str,
    args,
):
    """Run a single named experiment."""
    logger.info(f"{'='*60}")
    logger.info(f"Running experiment: {experiment_name}")
    logger.info(f"{'='*60}")

    config = get_experiment_config(
        base_config_path, experiment_config_path, experiment_name
    )
    config = apply_cli_overrides(config, args)

    model = train_model(config)
    return model


def main():
    args = parse_args()
    setup_logging()

    if args.run_all:
        # Run all experiments
        experiment_configs = load_config(args.experiment_config)
        experiments = list(experiment_configs["experiments"].keys())
        logger.info(f"Running all {len(experiments)} experiments: {experiments}")

        for exp_name in experiments:
            try:
                run_single_experiment(
                    exp_name, args.base_config, args.experiment_config, args
                )
            except Exception as e:
                logger.error(f"Experiment {exp_name} failed: {e}", exc_info=True)
                continue

    elif args.experiment:
        # Run a specific experiment
        run_single_experiment(
            args.experiment, args.base_config, args.experiment_config, args
        )

    elif args.evaluate:
        # Evaluate a trained model
        if not args.model_dir:
            logger.error("--model_dir required for evaluation mode")
            sys.exit(1)
        run_evaluation(args)

    else:
        # Run with base config only (default monolingual Romanian XLM-R)
        logger.info("No experiment specified. Running with base config...")
        config = load_config(args.base_config)
        config = apply_cli_overrides(config, args)
        train_model(config)


def run_evaluation(args):
    """Run evaluation on test set with a trained model."""
    import json
    import torch
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader, SequentialSampler

    from src.data.dataset import (
        load_dataset, collect_training_mwes, LABEL_TO_ID, ID_TO_LABEL,
    )
    from src.models.mwe_classifier import MWEClassifier
    from src.training.evaluate import evaluate

    model_dir = args.model_dir
    config_path = os.path.join(model_dir, "..", "config.json")

    if os.path.exists(config_path):
        with open(config_path) as f:
            config = json.load(f)
    else:
        config = load_config(args.base_config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # Load model
    model = MWEClassifier(
        model_name=config["model"]["name"],
        num_labels=len(LABEL_TO_ID),
        use_lateral_inhibition=config["lateral_inhibition"]["enabled"],
        use_adversarial=config["adversarial"]["enabled"],
    )
    model.load_state_dict(
        torch.load(os.path.join(model_dir, "model.pt"), map_location=device)
    )
    model.to(device)

    # Resolve data paths (multi-version or single)
    data_dir = config["data"].get("data_dir", "data/raw/sharedtask-data/1.2")
    data_root = config["data"].get("data_root", None)
    parseme_versions = config["data"].get("parseme_versions", None)
    eval_version = config["data"].get("eval_version", "1.2")

    if data_root:
        # Handle PARSEME 2.0 subtask1 directory layout
        from src.data.dataset import VERSION_SUBDIR
        subdir = VERSION_SUBDIR.get(eval_version, "")
        if subdir:
            eval_data_dir = os.path.join(data_root, eval_version, subdir)
        else:
            eval_data_dir = os.path.join(data_root, eval_version)
    else:
        eval_data_dir = data_dir

    use_multi_version = bool(data_root and parseme_versions and len(parseme_versions) > 0)

    # Load test data (from eval_version only)
    test_dataset, test_sentences = load_dataset(
        data_dir=eval_data_dir,
        language="RO",
        split="test",
        tokenizer=tokenizer,
        max_length=config["model"].get("max_seq_length", 256),
    )

    # Load training MWEs for unseen evaluation (from all versions)
    _, train_sentences = load_dataset(
        data_dir=data_dir,
        language="RO",
        split="train",
        tokenizer=tokenizer,
        max_length=config["model"].get("max_seq_length", 256),
        data_root=data_root if use_multi_version else None,
        parseme_versions=parseme_versions if use_multi_version else None,
    )
    train_mwes = collect_training_mwes(train_sentences)

    test_loader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=config["training"]["batch_size"],
    )

    results = evaluate(
        model=model,
        eval_loader=test_loader,
        eval_sentences=test_sentences,
        tokenizer=tokenizer,
        device=device,
        train_mwes=train_mwes,
        id_to_label=ID_TO_LABEL,
    )

    logger.info("=" * 60)
    logger.info("TEST SET RESULTS")
    logger.info(f"  Global MWE  | P: {results['global_precision']:.2f}% "
                f"R: {results['global_recall']:.2f}% "
                f"F1: {results['global_f1']:.2f}%")
    logger.info(f"  Unseen MWE  | P: {results['unseen_precision']:.2f}% "
                f"R: {results['unseen_recall']:.2f}% "
                f"F1: {results['unseen_f1']:.2f}%")
    logger.info("=" * 60)

    # Save results
    results_path = os.path.join(model_dir, "test_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
