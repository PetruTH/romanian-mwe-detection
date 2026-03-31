"""
Logging utilities for training and evaluation.
"""

import os
import sys
import logging


def setup_logging(
    log_file: str = None,
    level: int = logging.INFO,
    console: bool = True,
):
    """
    Set up logging to file and/or console.

    Args:
        log_file: Path to log file. If None, logs only to console.
        level: Logging level (default: INFO).
        console: Whether to also log to console (default: True).
    """
    handlers = []

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handlers.append(console_handler)

    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(level=level, handlers=handlers, force=True)


def log_training_step(
    logger: logging.Logger,
    epoch: int,
    step: int,
    total_steps: int,
    loss: float,
    learning_rate: float,
    **kwargs,
):
    """Log a training step with formatted output."""
    msg = (
        f"Epoch {epoch} | Step {step}/{total_steps} | "
        f"Loss: {loss:.4f} | LR: {learning_rate:.2e}"
    )
    for key, value in kwargs.items():
        if isinstance(value, float):
            msg += f" | {key}: {value:.4f}"
        else:
            msg += f" | {key}: {value}"
    logger.info(msg)


def log_evaluation(
    logger: logging.Logger,
    results: dict,
    prefix: str = "Eval",
):
    """Log evaluation results with formatted output."""
    msg_parts = [f"{prefix}:"]
    for key, value in results.items():
        if isinstance(value, float):
            msg_parts.append(f"{key}={value:.2f}%")
        else:
            msg_parts.append(f"{key}={value}")
    logger.info(" | ".join(msg_parts))
