"""
Training loop for MWE detection with optional adversarial training and
lateral inhibition.

Supports both monolingual training (Romanian only) and multilingual training
(all PARSEME languages combined), with evaluation always on the Romanian
test set.

Data can be combined from multiple PARSEME editions (1.1, 1.2, 2.0) to
maximize Romanian training data, with automatic deduplication.

From the paper:
- Monolingual: Fine-tune BERT on Romanian PARSEME data only
- Multilingual: Combine all languages, optionally with:
  * Lateral inhibition layer (LI)
  * Adversarial language discrimination (Adv)
  * Both (LI + Adv)
"""

import os
import json
import logging
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup, AutoTokenizer

from src.data.dataset import (
    MWEDataset,
    MultilingualMWEDataset,
    load_dataset,
    collect_training_mwes,
    LABEL_TO_ID,
    ID_TO_LABEL,
    LANGUAGE_TO_ID,
)
from src.models.mwe_classifier import MWEClassifier
from src.models.adversarial_trainer import LambdaScheduler
from src.training.evaluate import evaluate
from src.utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(config: dict) -> MWEClassifier:
    """
    Main training function.

    Handles both monolingual and multilingual training setups, with optional
    lateral inhibition and adversarial training components.

    Args:
        config: Configuration dictionary with training parameters.

    Returns:
        Trained MWEClassifier model.
    """
    # ---- Setup ----
    seed = config["training"].get("seed", 42)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = config["logging"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    setup_logging(os.path.join(output_dir, "training.log"))
    logger.info(f"Configuration: {json.dumps(config, indent=2, default=str)}")
    logger.info(f"Device: {device}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---- Load Tokenizer ----
    model_name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_length = config["model"].get("max_seq_length", 256)

    # ---- Load Data ----
    data_dir = config["data"].get("data_dir", "data/raw/sharedtask-data/1.2")
    data_root = config["data"].get("data_root", None)
    parseme_versions = config["data"].get("parseme_versions", None)
    eval_version = config["data"].get("eval_version", "1.2")
    languages = config["data"]["languages"]
    normalize_diacritics = config["data"].get("romanian_diacritics_normalization", True)
    is_multilingual = len(languages) > 1

    # Determine eval data_dir (always single version for consistent evaluation)
    if data_root:
        from src.data.dataset import VERSION_SUBDIR
        subdir = VERSION_SUBDIR.get(eval_version, "")
        if subdir:
            eval_data_dir = os.path.join(data_root, eval_version, subdir)
        else:
            eval_data_dir = os.path.join(data_root, eval_version)
    else:
        eval_data_dir = data_dir

    use_multi_version = bool(data_root and parseme_versions and len(parseme_versions) > 0)

    logger.info(f"Training mode: {'multilingual' if is_multilingual else 'monolingual'}")
    logger.info(f"Languages: {languages}")
    if use_multi_version:
        logger.info(f"PARSEME editions: {parseme_versions} (combined training)")
        logger.info(f"Evaluation edition: {eval_version}")
    else:
        logger.info(f"Data directory: {data_dir}")

    if is_multilingual:
        # Multilingual: combine all language training sets
        train_dataset = MultilingualMWEDataset(
            data_dir=data_dir,
            languages=languages,
            split="train",
            tokenizer=tokenizer,
            max_length=max_length,
            normalize_diacritics=normalize_diacritics,
            data_root=data_root if use_multi_version else None,
            parseme_versions=parseme_versions if use_multi_version else None,
        )
        # Collect Romanian training MWEs for unseen evaluation
        _, ro_train_sentences = load_dataset(
            data_dir=data_dir,
            language="RO",
            split="train",
            tokenizer=tokenizer,
            max_length=max_length,
            normalize_diacritics=normalize_diacritics,
            data_root=data_root if use_multi_version else None,
            parseme_versions=parseme_versions if use_multi_version else None,
        )
        train_mwes = collect_training_mwes(ro_train_sentences)
    else:
        # Monolingual: train on single language (from all versions if configured)
        train_dataset, train_sentences = load_dataset(
            data_dir=data_dir,
            language=languages[0],
            split="train",
            tokenizer=tokenizer,
            max_length=max_length,
            normalize_diacritics=normalize_diacritics,
            data_root=data_root if use_multi_version else None,
            parseme_versions=parseme_versions if use_multi_version else None,
        )
        train_mwes = collect_training_mwes(train_sentences)

    # Always evaluate on Romanian dev set (from eval_version)
    eval_dataset, eval_sentences = load_dataset(
        data_dir=eval_data_dir,
        language="RO",
        split="dev",
        tokenizer=tokenizer,
        max_length=max_length,
        normalize_diacritics=normalize_diacritics,
    )

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Evaluation samples: {len(eval_dataset)}")
    logger.info(f"Training MWE vocabulary: {len(train_mwes)} unique MWEs")
    logger.info(f"Number of BIO labels: {len(LABEL_TO_ID)}")

    # ---- Create Data Loaders ----
    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=batch_size,
        num_workers=0,
        drop_last=False,
    )
    eval_loader = DataLoader(
        eval_dataset,
        sampler=SequentialSampler(eval_dataset),
        batch_size=batch_size,
        num_workers=0,
    )

    # ---- Initialize Model ----
    use_li = config["lateral_inhibition"]["enabled"]
    use_adv = config["adversarial"]["enabled"]

    model = MWEClassifier(
        model_name=model_name,
        num_labels=len(LABEL_TO_ID),
        num_languages=config["adversarial"].get("num_languages", 14),
        use_lateral_inhibition=use_li,
        use_adversarial=use_adv,
        dropout_rate=config["model"].get("hidden_dropout_prob", 0.1),
        lambda_adv=config["adversarial"].get("lambda_adv", 1.0),
        surrogate_beta=config["lateral_inhibition"].get("surrogate_beta", 10.0),
        label_smoothing=config["training"].get("label_smoothing", 0.0),
    )
    model.to(device)

    # Log parameter counts
    param_info = model.get_num_parameters()
    logger.info(f"Model parameters: {param_info}")

    # ---- Optimizer & Scheduler ----
    num_epochs = config["training"]["num_epochs"]
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * config["training"].get("warmup_ratio", 0.1))

    # Separate parameters: BERT params (with weight decay) vs other params
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": config["training"].get("weight_decay", 0.01),
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]

    optimizer = AdamW(
        optimizer_grouped_parameters,
        lr=config["training"]["learning_rate"],
        eps=config["training"].get("adam_epsilon", 1e-8),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # Lambda annealing scheduler for adversarial training
    lambda_scheduler = None
    if use_adv and config["adversarial"].get("annealing", True):
        lambda_scheduler = LambdaScheduler(
            gamma=config["adversarial"].get("annealing_gamma", 10.0),
            max_lambda=config["adversarial"].get("lambda_adv", 1.0),
        )

    # FP16 training
    use_fp16 = config["training"].get("fp16", False) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None

    # ---- Training Loop ----
    best_f1 = 0.0
    best_epoch = -1
    global_step = 0
    train_history = []

    logger.info("=" * 60)
    logger.info("Starting Training")
    logger.info(f"  Epochs: {num_epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Total steps: {total_steps}")
    logger.info(f"  Warmup steps: {warmup_steps}")
    logger.info(f"  Lateral inhibition: {use_li}")
    logger.info(f"  Adversarial training: {use_adv}")
    logger.info(f"  FP16: {use_fp16}")
    logger.info("=" * 60)

    training_start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_mwe_loss = 0.0
        epoch_lang_loss = 0.0
        num_batches = 0
        epoch_start_time = time.time()
        step_times = []

        for step, batch in enumerate(train_loader):
            step_start_time = time.time()
            # Update adversarial lambda
            if lambda_scheduler is not None:
                progress = global_step / max(total_steps, 1)
                current_lambda = lambda_scheduler.get_lambda(progress)
                model.set_adversarial_lambda(current_lambda)

            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            language_ids = batch.get("language_id", None)
            if language_ids is not None:
                language_ids = language_ids.to(device)

            # Forward pass (with optional FP16)
            if use_fp16:
                with torch.cuda.amp.autocast():
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        language_ids=language_ids,
                    )
                    loss = outputs["loss"]
                    if "language_loss" in outputs:
                        loss = loss + outputs["language_loss"]
            else:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    language_ids=language_ids,
                )
                loss = outputs["loss"]
                if "language_loss" in outputs:
                    loss = loss + outputs["language_loss"]

            # Backward pass
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["training"].get("max_grad_norm", 1.0),
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["training"].get("max_grad_norm", 1.0),
                )
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad()

            # Track losses and timing
            step_elapsed = time.time() - step_start_time
            step_times.append(step_elapsed)
            epoch_loss += loss.item()
            epoch_mwe_loss += outputs["loss"].item()
            if "language_loss" in outputs:
                epoch_lang_loss += outputs["language_loss"].item()
            num_batches += 1
            global_step += 1

            # Step-level logging
            log_steps = config["logging"].get("logging_steps", 100)
            if global_step % log_steps == 0:
                avg_loss = epoch_loss / num_batches
                lr = scheduler.get_last_lr()[0]
                avg_step_time = sum(step_times[-log_steps:]) / len(step_times[-log_steps:])
                steps_remaining_epoch = len(train_loader) - (step + 1)
                eta_epoch = avg_step_time * steps_remaining_epoch
                eta_total = avg_step_time * (total_steps - global_step)
                log_msg = (
                    f"Epoch {epoch+1}/{num_epochs} | "
                    f"Step {step+1}/{len(train_loader)} (global {global_step}/{total_steps}) | "
                    f"Loss: {avg_loss:.4f} | MWE Loss: {epoch_mwe_loss/num_batches:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"{avg_step_time:.2f}s/step | "
                    f"ETA epoch: {eta_epoch/3600:.1f}h | ETA total: {eta_total/3600:.1f}h"
                )
                if lambda_scheduler is not None:
                    log_msg += f" | λ: {current_lambda:.4f}"
                if "language_loss" in outputs:
                    log_msg += f" | Lang Loss: {epoch_lang_loss/num_batches:.4f}"
                if torch.cuda.is_available():
                    gpu_mem_used = torch.cuda.max_memory_allocated() / (1024**3)
                    log_msg += f" | GPU mem: {gpu_mem_used:.1f}GB"
                logger.info(log_msg)

        # ---- Epoch Summary ----
        epoch_elapsed = time.time() - epoch_start_time
        avg_epoch_loss = epoch_loss / max(num_batches, 1)
        avg_mwe_loss = epoch_mwe_loss / max(num_batches, 1)
        avg_step = epoch_elapsed / max(num_batches, 1)
        epochs_remaining = num_epochs - (epoch + 1)
        eta_remaining = avg_step * len(train_loader) * epochs_remaining
        total_elapsed = time.time() - training_start_time

        logger.info("-" * 60)
        log_msg = (
            f"Epoch {epoch+1}/{num_epochs} DONE | "
            f"Time: {epoch_elapsed/60:.1f}min ({avg_step:.2f}s/step) | "
            f"Avg Loss: {avg_epoch_loss:.4f} | "
            f"MWE Loss: {avg_mwe_loss:.4f}"
        )
        if use_adv:
            avg_lang_loss = epoch_lang_loss / max(num_batches, 1)
            log_msg += f" | Lang Loss: {avg_lang_loss:.4f}"
        logger.info(log_msg)
        logger.info(
            f"  Elapsed total: {total_elapsed/3600:.1f}h | "
            f"ETA remaining: {eta_remaining/3600:.1f}h ({epochs_remaining} epochs left)"
        )

        # ---- Evaluation ----
        if config["evaluation"].get("eval_during_training", True):
            eval_results = evaluate(
                model=model,
                eval_loader=eval_loader,
                eval_sentences=eval_sentences,
                tokenizer=tokenizer,
                device=device,
                train_mwes=train_mwes,
                id_to_label=ID_TO_LABEL,
            )

            logger.info(
                f"  Global MWE  | P: {eval_results['global_precision']:.2f}% "
                f"R: {eval_results['global_recall']:.2f}% "
                f"F1: {eval_results['global_f1']:.2f}%"
            )
            logger.info(
                f"  Unseen MWE  | P: {eval_results['unseen_precision']:.2f}% "
                f"R: {eval_results['unseen_recall']:.2f}% "
                f"F1: {eval_results['unseen_f1']:.2f}%"
            )

            # Track history
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": avg_epoch_loss,
                "mwe_loss": avg_mwe_loss,
                **eval_results,
            }
            if use_adv:
                epoch_record["lang_loss"] = avg_lang_loss
            train_history.append(epoch_record)

            # Save best model (by unseen MWE F1, the main PARSEME metric)
            current_f1 = eval_results.get("unseen_f1", 0.0)
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_epoch = epoch + 1
                save_path = os.path.join(output_dir, "best_model")
                os.makedirs(save_path, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(save_path, "model.pt"))
                tokenizer.save_pretrained(save_path)
                # Save best results
                with open(os.path.join(save_path, "results.json"), "w") as f:
                    json.dump(eval_results, f, indent=2)
                logger.info(
                    f"  ★ New best model (epoch {best_epoch}) | "
                    f"Unseen F1: {best_f1:.2f}%"
                )

    # ---- Save Final Model ----
    final_path = os.path.join(output_dir, "final_model")
    os.makedirs(final_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(final_path, "model.pt"))
    tokenizer.save_pretrained(final_path)

    # Save training history
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump(train_history, f, indent=2)

    # Save config
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)

    logger.info("=" * 60)
    logger.info(f"Training complete!")
    logger.info(f"Best epoch: {best_epoch} | Best unseen MWE F1: {best_f1:.2f}%")
    logger.info(f"Models saved to: {output_dir}")
    logger.info("=" * 60)

    return model
