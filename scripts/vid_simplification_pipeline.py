#!/usr/bin/env python3
"""
Golden Dataset Pipeline for VID Lexical Simplification
=======================================================

4-model Azure OpenAI pipeline that generates simplified paraphrases of Romanian
Verbal Idioms (VIDs), cross-validates across models, and produces a
high-quality golden dataset.

Models: GPT-4o, GPT-5, GPT-5.2, GPT-5.4 (all via Azure OpenAI)

Three strategies:
  1. GENERATE & CROSS-EVALUATE
     - 4 models generate simplifications independently
     - Each model evaluates the other 3's outputs (4 criteria)
     - Aggregation selects best per sample (avg >= 3.5, consensus >= 2)

  2. MULTI-CANDIDATE GENERATION
     - k=3 candidates per model via varied temperatures (0.2, 0.5, 0.8)
     - 4 models x 3 candidates = 12 variants per sample
     - Cross-evaluation filters to best candidates

  3. HUMAN-IN-THE-LOOP SAMPLING
     - Exports stratified subset (100-200 samples) for manual validation
     - Prioritises borderline cases + diverse VID types

Pipeline phases:
  1. GENERATE  — Each model produces simplifications (single or multi-candidate)
  2. EVALUATE  — Each model scores the OTHER models' simplifications (4 criteria)
  3. AGGREGATE — Combine scores, apply thresholds, majority vote
  4. HITL      — Export human review subset
  5. OUTPUT    — Final golden dataset (CSV + detailed JSONL)

Usage:
    # Full pipeline — single candidate per model
    python scripts/vid_simplification_pipeline.py

    # Multi-candidate mode (k=3 temperatures per model -> 12 candidates/sample)
    python scripts/vid_simplification_pipeline.py --multi-candidate

    # Single phase
    python scripts/vid_simplification_pipeline.py --phase generate
    python scripts/vid_simplification_pipeline.py --phase evaluate
    python scripts/vid_simplification_pipeline.py --phase aggregate
    python scripts/vid_simplification_pipeline.py --phase hitl

    # Limit samples (for testing)
    python scripts/vid_simplification_pipeline.py --limit 20

    # Select specific models
    python scripts/vid_simplification_pipeline.py --models gpt-4o,gpt-5

    # Mock mode (no API calls)
    python scripts/vid_simplification_pipeline.py --mock --limit 50

    # Export human review set
    python scripts/vid_simplification_pipeline.py --phase hitl --hitl-size 200

Auth: Azure DefaultAzureCredential (no API keys needed if logged in)
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ============================================================================
# Data structures
# ============================================================================

@dataclass
class VIDSample:
    """A single VID sample to simplify."""
    sample_id: str
    sentence: str
    vid_expression: str
    vid_lemmas: str
    version: str = ""
    split: str = ""


@dataclass
class Simplification:
    """One LLM's simplification of a VID sample."""
    sample_id: str
    model: str
    simplified_sentence: str
    replacement_text: str
    raw_response: str = ""


@dataclass
class Evaluation:
    """One LLM's evaluation of another model's simplification."""
    sample_id: str
    generator_model: str
    evaluator_model: str
    semantic_equivalence: float  # 1-5
    grammaticality: float        # 1-5
    simplification_quality: float  # 1-5
    fluency: float               # 1-5
    reasoning: str = ""


@dataclass
class GoldenEntry:
    """Final golden dataset entry."""
    sample_id: str
    original_sentence: str
    vid_expression: str
    vid_lemmas: str
    simplified_sentence: str
    replacement_text: str
    source_model: str
    avg_semantic: float
    avg_grammaticality: float
    avg_simplification: float
    avg_fluency: float
    avg_overall: float
    evaluator_consensus: int  # how many evaluators gave >= 4 overall
    variant_rank: int = 1     # 1 = best, 2 = second, 3 = third
    version: str = ""
    split: str = ""


# ============================================================================
# Prompts
# ============================================================================

GENERATION_SYSTEM_PROMPT = """\
Ești un expert lingvist specializat în limba română. Sarcina ta este să \
simplifici expresii verbale idiomatice (VID-uri) din propoziții românești, \
înlocuindu-le cu UN SINGUR VERB simplu, literal.

Reguli STRICTE:
1. Înlocuiește DOAR expresia idiomatică marcată cu UN SINGUR VERB (eventual cu particulă reflexivă "se").
2. replacement_text TREBUIE să fie UN SINGUR VERB conjugat corespunzător — NU fraze, NU perifraze, NU mai multe cuvinte.
   Exemple corecte: "se desfășoară", "participă", "distruge", "realizează"
   Exemple GREȘITE: "se ocupă de ceva", "ia parte la", "are loc acolo"
3. Parafrazarea trebuie să păstreze SENSUL EXACT al originalului.
4. Păstrează timpul verbal, diateza (activă/pasivă), persoana și numărul.
5. Rezultatul trebuie să fie gramatical corect și natural în română.
6. Folosește cuvinte mai simple/comune, nu alte expresii idiomatice.
7. NU adăuga explicații — răspunde DOAR cu JSON-ul cerut."""

GENERATION_USER_TEMPLATE = """\
Propoziția originală: {sentence}
Expresia idiomatică (VID): {vid_expression}
Lemele VID: {vid_lemmas}

Înlocuiește expresia idiomatică cu UN SINGUR VERB simplu (max 2 cuvinte dacă e reflexiv, ex: "se desfășoară").

Răspunde STRICT în format JSON:
{{"simplified_sentence": "propoziția cu VID-ul înlocuit", "replacement_text": "VERBUL care înlocuiește VID-ul (un singur cuvânt sau verb reflexiv)"}}"""


EVALUATION_SYSTEM_PROMPT = """\
Ești un expert lingvist evaluator. Evaluezi calitatea simplificărilor de \
expresii idiomatice verbale (VID-uri) din limba română.

Evaluează pe 4 criterii (scor 1-5 pentru fiecare):

1. **Echivalență semantică** (1-5): Simplificarea păstrează sensul original?
   1 = sens complet diferit, 5 = sens identic

2. **Gramaticalitate** (1-5): Propoziția simplificată e corectă gramatical?
   1 = incorectă, 5 = perfect corectă

3. **Calitatea simplificării** (1-5): E efectiv mai ușor de înțeles?
   1 = mai complicat sau alt idiom, 5 = clar mai simplu

4. **Fluență** (1-5): Sună natural în română?
   1 = artificial/forțat, 5 = perfect natural

Răspunde STRICT în format JSON."""

EVALUATION_USER_TEMPLATE = """\
Propoziția originală: {original_sentence}
Expresia idiomatică (VID): {vid_expression}
Propoziția simplificată: {simplified_sentence}
Textul de înlocuire: {replacement_text}

Evaluează calitatea acestei simplificări.

Răspunde STRICT în format JSON:
{{"semantic_equivalence": <1-5>, "grammaticality": <1-5>, "simplification_quality": <1-5>, "fluency": <1-5>, "reasoning": "explicație scurtă"}}"""


# ============================================================================
# Model configurations — 4 Azure OpenAI deployments
# ============================================================================
# Adjust deployment names to match your Azure OpenAI resource.
# The endpoint is shared; each model has its own deployment.

AZURE_ENDPOINT = "REDACTED"
AZURE_API_VERSION = "2025-01-01-preview"

MODEL_CONFIGS = {
    "gpt-4o":  {"deployment": "gpt-4o",  "supports_temperature": True},
    "gpt-5":   {"deployment": "gpt-5",   "supports_temperature": False},
    "gpt-5.2": {"deployment": "gpt-5.2", "supports_temperature": False},
    "gpt-5.4": {"deployment": "gpt-5.4", "supports_temperature": False},
}

# Temperatures for multi-candidate generation (Strategy 2)
# For models that don't support temperature, these are ignored.
MULTI_CANDIDATE_TEMPS = [0.2, 0.5, 0.8]


# ============================================================================
# LLM Clients
# ============================================================================

class BaseLLMClient:
    """Base class for LLM API clients."""
    name: str = "base"

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        raise NotImplementedError

    def is_available(self) -> bool:
        raise NotImplementedError


class AzureGPTClient(BaseLLMClient):
    """Azure OpenAI client — supports any deployment (gpt-4o, gpt-5, etc.)."""

    def __init__(self, model_name: str, deployment: str,
                 supports_temperature: bool = True,
                 endpoint: str = AZURE_ENDPOINT,
                 api_version: str = AZURE_API_VERSION):
        from openai import AzureOpenAI
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider

        self.name = model_name
        self.deployment = deployment
        self.supports_temperature = supports_temperature

        credential = DefaultAzureCredential(exclude_shared_token_cache_credential=True)
        token_provider = get_bearer_token_provider(
            credential, "https://cognitiveservices.azure.com/.default"
        )
        self.client = AzureOpenAI(
            azure_endpoint=endpoint,
            azure_ad_token_provider=token_provider,
            api_version=api_version,
        )

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        kwargs = {
            "model": self.deployment,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.supports_temperature:
            kwargs["temperature"] = temperature
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content.strip()

    def is_available(self) -> bool:
        try:
            self.generate("Say OK.", "test", temperature=0.0)
            return True
        except Exception as e:
            log.warning(f"{self.name} not available: {e}")
            return False


# ============================================================================
# Mock LLM client (for testing pipeline without API access)
# ============================================================================

# Realistic VID→simplification mappings for mock generation
_MOCK_VID_SIMPLIFICATIONS = {
    "avea loc": ("se desfășura", "se desfășoară"),
    "lua parte": ("participa", "participă"),
    "ține cont": ("considera", "consideră"),
    "ține seama": ("considera", "consideră"),
    "pune în pericol": ("amenința", "amenință"),
    "face parte": ("aparține", "aparține"),
    "da seama": ("realiza", "realizează"),
    "face ravagii": ("distruge totul", "distruge totul"),
    "purta semnătura": ("fi semnat de", "este semnată de"),
    "avea grijă": ("se ocupa", "se ocupă"),
    "avea nevoie": ("necesita", "necesită"),
    "lua foc": ("se aprinde", "se aprinde"),
    "lua măsuri": ("acționa", "acționează"),
    "pune în evidență": ("sublinia", "subliniază"),
    "da afară": ("concedia", "concediază"),
    "intra în vigoare": ("deveni valabil", "devine valabil"),
    "face față": ("rezista", "rezistă"),
    "pierde teren": ("regresa", "regresează"),
    "ține piept": ("rezista", "rezistă"),
    "face abstracție": ("ignora", "ignoră"),
    "pune capăt": ("opri", "oprește"),
    "sta de vorbă": ("discuta", "discută"),
    "lua act": ("constata", "constată"),
    "da buzna": ("năvăli", "năvălește"),
    "da dovadă": ("demonstra", "demonstrează"),
    "trece cu vederea": ("ignora", "ignoră"),
    "băga de seamă": ("observa", "observă"),
    "avea în vedere": ("lua în considerare", "ia în considerare"),
    "pune accent": ("sublinia", "subliniază"),
}

# Slight score personality per mock model — 4 models now
_MOCK_SCORE_PROFILES = {
    "mock_gpt-4o":  {"base": 4.0, "var": 0.7},
    "mock_gpt-5":   {"base": 4.2, "var": 0.6},
    "mock_gpt-5.2": {"base": 4.4, "var": 0.4},
    "mock_gpt-5.4": {"base": 4.5, "var": 0.3},
}


class MockLLMClient(BaseLLMClient):
    """Deterministic mock client that simulates LLM responses for testing."""

    def __init__(self, model_name: str):
        self.name = model_name
        self._call_count = 0
        self._profile = _MOCK_SCORE_PROFILES.get(model_name, {"base": 4.0, "var": 0.5})

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        self._call_count += 1
        # Detect if this is a generation or evaluation call
        if "Înlocuiește expresia idiomatică" in user_prompt:
            return self._mock_generation(user_prompt)
        elif "Evaluează calitatea" in user_prompt:
            return self._mock_evaluation(user_prompt)
        return '{"error": "unknown prompt type"}'

    def _mock_generation(self, prompt: str) -> str:
        # Extract VID and sentence from prompt
        vid = ""
        sentence = ""
        for line in prompt.split("\n"):
            if line.startswith("Expresia idiomatică (VID):"):
                vid = line.split(":", 1)[1].strip()
            elif line.startswith("Propoziția originală:"):
                sentence = line.split(":", 1)[1].strip()

        # Find a matching simplification
        replacement = None
        for vid_key, (lemma_repl, inflected_repl) in _MOCK_VID_SIMPLIFICATIONS.items():
            if vid_key in vid.lower() or vid.lower() in vid_key:
                replacement = inflected_repl
                break

        if not replacement:
            # Deterministic fallback based on hash
            seed = int(hashlib.md5((vid + self.name).encode()).hexdigest()[:8], 16)
            fallbacks = ["se întâmplă", "are loc", "se realizează", "se produce",
                         "funcționează", "se manifestă", "apare", "se observă"]
            replacement = fallbacks[seed % len(fallbacks)]

        simplified = sentence.replace(vid, replacement) if vid in sentence else sentence

        return json.dumps({
            "simplified_sentence": simplified,
            "replacement_text": replacement,
        }, ensure_ascii=False)

    def _mock_evaluation(self, prompt: str) -> str:
        # Deterministic but varied scores based on content + model name
        seed_text = prompt[:200] + self.name
        seed = int(hashlib.md5(seed_text.encode()).hexdigest()[:8], 16)

        base = self._profile["base"]
        var = self._profile["var"]

        def score(offset):
            raw = base + (((seed >> offset) % 100) / 100.0 - 0.5) * var * 2
            return max(1.0, min(5.0, round(raw, 1)))

        sem = score(0)
        gram = score(4)
        simp = score(8)
        flu = score(12)

        reasonings = [
            "Simplificarea păstrează sensul original și e gramatical corectă.",
            "Bună echivalență semantică, formulare naturală în română.",
            "Sensul e păstrat, dar formularea ar putea fi puțin mai naturală.",
            "Înlocuirea e corectă semantic, simplificarea e clară.",
            "Parafraza e adecvată, gramatica e corectă.",
        ]
        reasoning = reasonings[seed % len(reasonings)]

        return json.dumps({
            "semantic_equivalence": sem,
            "grammaticality": gram,
            "simplification_quality": simp,
            "fluency": flu,
            "reasoning": reasoning,
        }, ensure_ascii=False)

    def is_available(self) -> bool:
        return True


# ============================================================================
# Checkpoint helpers (JSONL-based resume)
# ============================================================================

def load_checkpoint(path: str) -> Dict[str, dict]:
    """Load JSONL checkpoint file as {key: record} dict."""
    data = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    key = record.get("_key", "")
                    if key:
                        data[key] = record
    return data


def append_checkpoint(path: str, record: dict):
    """Append a single record to JSONL checkpoint (thread-safe)."""
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _checkpoint_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)

_checkpoint_lock = threading.Lock()


# ============================================================================
# Phase 1: GENERATE simplifications
# ============================================================================

def parse_json_response(text: str) -> dict:
    """Extract JSON from an LLM response (handles markdown fences)."""
    # Try direct parse
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in the text
        match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}


def _generate_one(
    sample: VIDSample,
    candidate_name: str,
    model_name: str,
    temp: float,
    client: BaseLLMClient,
    retry_count: int,
    delay: float,
) -> dict:
    """Generate a single simplification (called from thread pool)."""
    user_prompt = GENERATION_USER_TEMPLATE.format(
        sentence=sample.sentence,
        vid_expression=sample.vid_expression,
        vid_lemmas=sample.vid_lemmas,
    )
    key = f"{sample.sample_id}|{candidate_name}"
    for attempt in range(retry_count + 1):
        try:
            raw = client.generate(GENERATION_SYSTEM_PROMPT, user_prompt, temperature=temp)
            parsed = parse_json_response(raw)
            if "simplified_sentence" in parsed:
                return {
                    "_key": key,
                    "sample_id": sample.sample_id,
                    "model": candidate_name,
                    "base_model": model_name,
                    "temperature": temp,
                    "simplified_sentence": parsed["simplified_sentence"],
                    "replacement_text": parsed.get("replacement_text", ""),
                    "raw_response": raw,
                }
            else:
                log.warning(f"    [{candidate_name}] Bad JSON for "
                            f"{sample.sample_id}: {raw[:100]}")
        except Exception as e:
            log.warning(f"    [{candidate_name}] Error (attempt "
                        f"{attempt+1}): {str(e)[:120]}")
            if attempt < retry_count:
                time.sleep(delay * (attempt + 1))
    # Error fallback
    return {
        "_key": key,
        "sample_id": sample.sample_id,
        "model": candidate_name,
        "base_model": model_name,
        "temperature": temp,
        "simplified_sentence": "",
        "replacement_text": "",
        "raw_response": "__ERROR__",
    }


def run_generation(
    samples: List[VIDSample],
    clients: Dict[str, BaseLLMClient],
    output_dir: str,
    retry_count: int = 2,
    delay: float = 0.5,
    multi_candidate: bool = False,
    max_workers: int = 8,
):
    """Phase 1: Generate simplifications from each LLM (parallel).

    If multi_candidate=True (Strategy 2), generates k=len(MULTI_CANDIDATE_TEMPS)
    candidates per model using varied temperatures → 4 models × 3 temps = 12
    candidates per sample.
    """
    temps = MULTI_CANDIDATE_TEMPS if multi_candidate else [0.3]
    mode_label = f"MULTI-CANDIDATE (k={len(temps)})" if multi_candidate else "SINGLE"
    combos = len(temps) * len(clients)
    log.info(f"=== PHASE 1: GENERATE [{mode_label}] "
             f"({len(samples)} samples × {combos} combos, workers={max_workers}) ===")

    checkpoint_path = os.path.join(output_dir, "phase1_generations.jsonl")
    existing = load_checkpoint(checkpoint_path)
    log.info(f"  Checkpoint: {len(existing)} existing generations")

    # Build task list (skip already done)
    tasks = []
    for model_name, client in clients.items():
        for temp_idx, temp in enumerate(temps):
            temp_suffix = f"_t{temp_idx}" if multi_candidate else ""
            candidate_name = f"{model_name}{temp_suffix}"
            for sample in samples:
                key = f"{sample.sample_id}|{candidate_name}"
                if key in existing:
                    continue
                tasks.append((sample, candidate_name, model_name, temp, client))

    log.info(f"  Tasks to run: {len(tasks)} (skipping {combos * len(samples) - len(tasks)} from checkpoint)")

    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _generate_one, sample, cand, model, temp, client, retry_count, delay
            ): (sample, cand)
            for sample, cand, model, temp, client in tasks
        }
        for future in as_completed(futures):
            result = future.result()
            key = result["_key"]
            append_checkpoint(checkpoint_path, result)
            existing[key] = result
            done += 1
            if result["raw_response"] == "__ERROR__":
                errors += 1
            if done % 50 == 0:
                log.info(f"    Generation progress: {done}/{len(tasks)} "
                         f"(errors: {errors})")

    log.info(f"\n  Phase 1 complete. Total generations: {len(existing)} "
             f"(new: {done}, errors: {errors})")
    return existing


# ============================================================================
# Phase 2: CROSS-EVALUATE
# ============================================================================

def _evaluate_one(
    sample: VIDSample,
    gen_cand: str,
    gen_rec: dict,
    eval_model_name: str,
    eval_client: BaseLLMClient,
    retry_count: int,
    delay: float,
) -> dict:
    """Evaluate a single generation (called from thread pool)."""
    eval_key = f"{sample.sample_id}|{gen_cand}|{eval_model_name}"
    user_prompt = EVALUATION_USER_TEMPLATE.format(
        original_sentence=sample.sentence,
        vid_expression=sample.vid_expression,
        simplified_sentence=gen_rec["simplified_sentence"],
        replacement_text=gen_rec.get("replacement_text", ""),
    )
    for attempt in range(retry_count + 1):
        try:
            raw = eval_client.generate(EVALUATION_SYSTEM_PROMPT, user_prompt)
            parsed = parse_json_response(raw)
            if "semantic_equivalence" in parsed:
                return {
                    "_key": eval_key,
                    "sample_id": sample.sample_id,
                    "generator_model": gen_cand,
                    "evaluator_model": eval_model_name,
                    "semantic_equivalence": float(parsed["semantic_equivalence"]),
                    "grammaticality": float(parsed["grammaticality"]),
                    "simplification_quality": float(parsed["simplification_quality"]),
                    "fluency": float(parsed["fluency"]),
                    "reasoning": parsed.get("reasoning", ""),
                }
        except Exception as e:
            log.warning(f"    [{eval_model_name}] Error: {str(e)[:120]}")
            if attempt < retry_count:
                time.sleep(delay * (attempt + 1))
    return {
        "_key": eval_key,
        "sample_id": sample.sample_id,
        "generator_model": gen_cand,
        "evaluator_model": eval_model_name,
        "semantic_equivalence": 0,
        "grammaticality": 0,
        "simplification_quality": 0,
        "fluency": 0,
        "reasoning": "__ERROR__",
    }


def run_evaluation(
    samples: List[VIDSample],
    generations: Dict[str, dict],
    clients: Dict[str, BaseLLMClient],
    output_dir: str,
    retry_count: int = 2,
    delay: float = 0.5,
    multi_candidate: bool = False,
    max_workers: int = 8,
):
    """Phase 2: Cross-evaluate (parallel) — each model evaluates OTHER
    base-models' outputs.
    """
    log.info(f"\n=== PHASE 2: CROSS-EVALUATE (workers={max_workers}) ===")

    checkpoint_path = os.path.join(output_dir, "phase2_evaluations.jsonl")
    existing = load_checkpoint(checkpoint_path)
    log.info(f"  Checkpoint: {len(existing)} existing evaluations")

    gen_candidate_names = sorted({
        rec["model"] for rec in generations.values()
        if rec.get("raw_response") != "__ERROR__" and rec.get("simplified_sentence")
    })

    def base_model_of(candidate_name: str) -> str:
        return re.sub(r"_t\d+$", "", candidate_name)

    sample_map = {s.sample_id: s for s in samples}

    log.info(f"  Generator candidates: {gen_candidate_names}")
    log.info(f"  Evaluator models: {list(clients.keys())}")

    # Build task list
    tasks = []
    for sample in samples:
        for gen_cand in gen_candidate_names:
            gen_key = f"{sample.sample_id}|{gen_cand}"
            gen_rec = generations.get(gen_key)
            if not gen_rec or gen_rec.get("raw_response") == "__ERROR__":
                continue
            if not gen_rec.get("simplified_sentence"):
                continue
            gen_base = base_model_of(gen_cand)
            for eval_model_name, eval_client in clients.items():
                if eval_model_name == gen_base:
                    continue
                eval_key = f"{sample.sample_id}|{gen_cand}|{eval_model_name}"
                if eval_key in existing:
                    continue
                tasks.append((sample, gen_cand, gen_rec, eval_model_name, eval_client))

    log.info(f"  Tasks to run: {len(tasks)}")

    done = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _evaluate_one, sample, gen_cand, gen_rec,
                eval_model_name, eval_client, retry_count, delay
            ): eval_key
            for sample, gen_cand, gen_rec, eval_model_name, eval_client in tasks
            for eval_key in [f"{sample.sample_id}|{gen_cand}|{eval_model_name}"]
        }
        for future in as_completed(futures):
            result = future.result()
            key = result["_key"]
            append_checkpoint(checkpoint_path, result)
            existing[key] = result
            done += 1
            if result.get("reasoning") == "__ERROR__":
                errors += 1
            if done % 100 == 0:
                log.info(f"    Evaluation progress: {done}/{len(tasks)} "
                         f"(errors: {errors})")

    log.info(f"\n  Phase 2 complete. Total evaluations: {len(existing)} "
             f"(new: {done}, errors: {errors})")
    return existing


# ============================================================================
# Phase 3: AGGREGATE & OUTPUT
# ============================================================================

def run_aggregation(
    samples: List[VIDSample],
    generations: Dict[str, dict],
    evaluations: Dict[str, dict],
    model_names: List[str],
    output_dir: str,
    min_overall: float = 3.5,
    min_evaluators: int = 2,
    max_variants: int = 3,
):
    """Phase 3: Aggregate scores, select up to max_variants DIFFERENT
    simplifications per sample that pass the quality threshold.

    Variants must have distinct replacement_text (case-insensitive) to ensure
    the golden set contains genuinely different alternatives.
    """
    log.info(f"\n=== PHASE 3: AGGREGATE (threshold: avg>={min_overall}, "
             f"consensus>={min_evaluators}, max_variants={max_variants}) ===")

    # All candidate names that produced valid generations
    gen_candidate_names = sorted({
        rec["model"] for rec in generations.values()
        if rec.get("raw_response") != "__ERROR__" and rec.get("simplified_sentence")
    })

    def base_model_of(candidate_name: str) -> str:
        return re.sub(r"_t\d+$", "", candidate_name)

    golden_entries: List[GoldenEntry] = []
    stats = {
        "total_candidates": 0, "passed_threshold": 0,
        "final_entries": 0, "samples_with_variants": {1: 0, 2: 0, 3: 0},
    }

    for sample in samples:
        # Collect all passing candidates for this sample
        passing: List[Tuple[float, GoldenEntry, str]] = []  # (score, entry, replacement_lower)

        for gen_cand in gen_candidate_names:
            gen_key = f"{sample.sample_id}|{gen_cand}"
            gen_rec = generations.get(gen_key)
            if not gen_rec or gen_rec.get("raw_response") == "__ERROR__":
                continue
            if not gen_rec.get("simplified_sentence"):
                continue

            stats["total_candidates"] += 1

            # Collect evaluations for this candidate
            gen_base = base_model_of(gen_cand)
            eval_scores = []
            for eval_model in model_names:
                if eval_model == gen_base:
                    continue  # skip same base model
                eval_key = f"{sample.sample_id}|{gen_cand}|{eval_model}"
                eval_rec = evaluations.get(eval_key)
                if not eval_rec or eval_rec.get("reasoning") == "__ERROR__":
                    continue
                if eval_rec["semantic_equivalence"] == 0:
                    continue
                eval_scores.append(eval_rec)

            if not eval_scores:
                continue

            avg_sem = sum(e["semantic_equivalence"] for e in eval_scores) / len(eval_scores)
            avg_gram = sum(e["grammaticality"] for e in eval_scores) / len(eval_scores)
            avg_simp = sum(e["simplification_quality"] for e in eval_scores) / len(eval_scores)
            avg_flu = sum(e["fluency"] for e in eval_scores) / len(eval_scores)
            avg_overall = (avg_sem + avg_gram + avg_simp + avg_flu) / 4

            consensus = 0
            for e in eval_scores:
                e_overall = (e["semantic_equivalence"] + e["grammaticality"] +
                             e["simplification_quality"] + e["fluency"]) / 4
                if e_overall >= 4.0:
                    consensus += 1

            if avg_overall >= min_overall and consensus >= min_evaluators:
                stats["passed_threshold"] += 1
                replacement = gen_rec.get("replacement_text", "").strip()
                entry = GoldenEntry(
                    sample_id=sample.sample_id,
                    original_sentence=sample.sentence,
                    vid_expression=sample.vid_expression,
                    vid_lemmas=sample.vid_lemmas,
                    simplified_sentence=gen_rec["simplified_sentence"],
                    replacement_text=replacement,
                    source_model=gen_cand,
                    avg_semantic=round(avg_sem, 2),
                    avg_grammaticality=round(avg_gram, 2),
                    avg_simplification=round(avg_simp, 2),
                    avg_fluency=round(avg_flu, 2),
                    avg_overall=round(avg_overall, 2),
                    evaluator_consensus=consensus,
                    version=sample.version,
                    split=sample.split,
                )
                passing.append((avg_overall, entry, replacement.lower()))

        # Sort by score descending, then pick up to max_variants with DISTINCT replacement_text
        passing.sort(key=lambda x: x[0], reverse=True)
        seen_replacements: set = set()
        variant_rank = 0

        for score, entry, repl_lower in passing:
            if variant_rank >= max_variants:
                break
            if repl_lower in seen_replacements:
                continue  # skip duplicate replacement
            seen_replacements.add(repl_lower)
            variant_rank += 1
            entry.variant_rank = variant_rank
            golden_entries.append(entry)

        if variant_rank > 0:
            stats["final_entries"] += variant_rank
            stats["samples_with_variants"][min(variant_rank, 3)] = \
                stats["samples_with_variants"].get(min(variant_rank, 3), 0) + 1

    golden_entries.sort(key=lambda e: (e.sample_id, e.variant_rank))

    # Write golden CSV
    csv_path = os.path.join(output_dir, "golden_vid_simplifications.csv")
    fieldnames = [
        "sample_id", "variant_rank",
        "original_sentence", "vid_expression", "vid_lemmas",
        "simplified_sentence", "replacement_text", "source_model",
        "avg_semantic", "avg_grammaticality", "avg_simplification",
        "avg_fluency", "avg_overall", "evaluator_consensus",
        "version", "split",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in golden_entries:
            writer.writerow(asdict(entry))

    # Write detailed JSONL
    jsonl_path = os.path.join(output_dir, "golden_vid_simplifications.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for entry in golden_entries:
            detail = asdict(entry)
            detail["all_generations"] = {}
            detail["all_evaluations"] = {}
            for gc in gen_candidate_names:
                gen_key = f"{entry.sample_id}|{gc}"
                gen_rec = generations.get(gen_key)
                if gen_rec and gen_rec.get("raw_response") != "__ERROR__":
                    detail["all_generations"][gc] = {
                        "simplified_sentence": gen_rec.get("simplified_sentence", ""),
                        "replacement_text": gen_rec.get("replacement_text", ""),
                    }
                gc_base = base_model_of(gc)
                for eval_model in model_names:
                    if eval_model == gc_base:
                        continue
                    eval_key = f"{entry.sample_id}|{gc}|{eval_model}"
                    eval_rec = evaluations.get(eval_key)
                    if eval_rec and eval_rec.get("reasoning") != "__ERROR__":
                        detail["all_evaluations"][f"{gc}->{eval_model}"] = {
                            "semantic_equivalence": eval_rec["semantic_equivalence"],
                            "grammaticality": eval_rec["grammaticality"],
                            "simplification_quality": eval_rec["simplification_quality"],
                            "fluency": eval_rec["fluency"],
                            "reasoning": eval_rec.get("reasoning", ""),
                        }
            f.write(json.dumps(detail, ensure_ascii=False) + "\n")

    log.info(f"\n  RESULTS:")
    log.info(f"    Total candidates (sample x model/temp): {stats['total_candidates']}")
    log.info(f"    Passed threshold:                       {stats['passed_threshold']}")
    log.info(f"    Golden entries total:                    {stats['final_entries']}")
    n_samples_covered = sum(stats["samples_with_variants"].values())
    log.info(f"    Samples covered:                        "
             f"{n_samples_covered}/{len(samples)} ({100*n_samples_covered/max(len(samples),1):.1f}%)")
    for k in (1, 2, 3):
        cnt = stats["samples_with_variants"].get(k, 0)
        if cnt:
            log.info(f"      with {k} variant(s): {cnt}")

    if golden_entries:
        scores = [e.avg_overall for e in golden_entries]
        log.info(f"    Score range: {min(scores):.2f} - {max(scores):.2f}")
        log.info(f"    Score mean:  {sum(scores)/len(scores):.2f}")

        model_counts = {}
        for e in golden_entries:
            model_counts[e.source_model] = model_counts.get(e.source_model, 0) + 1
        for m, c in sorted(model_counts.items()):
            log.info(f"    Best from {m}: {c} ({100*c/len(golden_entries):.1f}%)")

    log.info(f"\n  Output files:")
    log.info(f"    CSV:   {csv_path}")
    log.info(f"    JSONL: {jsonl_path}")

    return golden_entries


# ============================================================================
# Phase 4: HUMAN-IN-THE-LOOP — stratified sampling for manual validation
# ============================================================================

def run_hitl_export(
    golden_entries: List[GoldenEntry],
    samples: List[VIDSample],
    output_dir: str,
    hitl_size: int = 200,
    seed: int = 42,
):
    """Strategy 3: Export a stratified subset for manual human review.

    Sampling strategy — 3 buckets for diverse coverage:
      1. HIGH confidence  (top 25%  by avg_overall) — random subset
      2. BORDERLINE       (score near threshold)     — over-sampled
      3. DIVERSE VID types                           — ensure each VID lemma family is represented

    Outputs a CSV with an extra "review_status" column (blank) for annotators.
    """
    log.info(f"\n=== PHASE 4: HUMAN-IN-THE-LOOP (target {hitl_size} samples) ===")

    if not golden_entries:
        log.warning("  No golden entries to sample from.")
        return

    rng = random.Random(seed)

    # 1. Bucket by score
    sorted_entries = sorted(golden_entries, key=lambda e: e.avg_overall, reverse=True)
    n = len(sorted_entries)
    top_25 = sorted_entries[: n // 4]
    borderline = [e for e in sorted_entries if 3.5 <= e.avg_overall <= 4.0]
    rest = [e for e in sorted_entries if e not in top_25 and e not in borderline]

    # 2. Allocate budget across buckets
    n_borderline = min(len(borderline), hitl_size // 3)       # ~33% borderline
    n_top = min(len(top_25), hitl_size // 3)                  # ~33% high quality
    n_diverse = hitl_size - n_borderline - n_top              # rest for diversity

    selected = set()

    # Pick borderline
    border_sample = rng.sample(borderline, n_borderline) if n_borderline <= len(borderline) else borderline
    for e in border_sample:
        selected.add(e.sample_id)

    # Pick top
    top_sample = rng.sample(top_25, n_top) if n_top <= len(top_25) else top_25
    for e in top_sample:
        selected.add(e.sample_id)

    # 3. Diverse VID coverage — group by vid_lemmas, pick one per group
    lemma_groups: Dict[str, List[GoldenEntry]] = {}
    for e in sorted_entries:
        if e.sample_id in selected:
            continue
        lemma_groups.setdefault(e.vid_lemmas, []).append(e)

    lemma_keys = list(lemma_groups.keys())
    rng.shuffle(lemma_keys)
    for lk in lemma_keys:
        if len(selected) >= hitl_size:
            break
        entry = rng.choice(lemma_groups[lk])
        selected.add(entry.sample_id)

    # Fill remaining from overall pool if needed
    remaining = [e for e in sorted_entries if e.sample_id not in selected]
    rng.shuffle(remaining)
    for e in remaining:
        if len(selected) >= hitl_size:
            break
        selected.add(e.sample_id)

    # Build export
    hitl_entries = [e for e in sorted_entries if e.sample_id in selected]
    hitl_path = os.path.join(output_dir, "hitl_review_subset.csv")
    fieldnames = [
        "sample_id", "original_sentence", "vid_expression", "vid_lemmas",
        "simplified_sentence", "replacement_text", "source_model",
        "avg_overall", "evaluator_consensus",
        "review_status", "reviewer_notes",
    ]
    with open(hitl_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in hitl_entries:
            row = {
                "sample_id": entry.sample_id,
                "original_sentence": entry.original_sentence,
                "vid_expression": entry.vid_expression,
                "vid_lemmas": entry.vid_lemmas,
                "simplified_sentence": entry.simplified_sentence,
                "replacement_text": entry.replacement_text,
                "source_model": entry.source_model,
                "avg_overall": entry.avg_overall,
                "evaluator_consensus": entry.evaluator_consensus,
                "review_status": "",
                "reviewer_notes": "",
            }
            writer.writerow(row)

    # Stats
    score_counts = {"high (>4.0)": 0, "borderline (3.5-4.0)": 0, "low (<3.5)": 0}
    for e in hitl_entries:
        if e.avg_overall > 4.0:
            score_counts["high (>4.0)"] += 1
        elif e.avg_overall >= 3.5:
            score_counts["borderline (3.5-4.0)"] += 1
        else:
            score_counts["low (<3.5)"] += 1

    unique_lemmas = len({e.vid_lemmas for e in hitl_entries})

    log.info(f"  Exported {len(hitl_entries)} samples for human review")
    log.info(f"  Score distribution: {score_counts}")
    log.info(f"  Unique VID lemma types: {unique_lemmas}")
    log.info(f"  Output: {hitl_path}")
    log.info(f"\n  Instructions for reviewers:")
    log.info(f"    Fill 'review_status' with: ACCEPT / REJECT / EDIT")
    log.info(f"    If EDIT, write corrected sentence in 'reviewer_notes'")

    return hitl_entries


# ============================================================================
# Data loading
# ============================================================================

def load_vid_samples(csv_path: str, limit: int = 0) -> List[VIDSample]:
    """Load and deduplicate VID samples from CSV."""
    raw_rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_rows.append(row)

    # Deduplicate by (sentence, vid_expression) — keep first occurrence
    seen = set()
    samples = []
    for row in raw_rows:
        key = (row["sentence"].strip(), row["vid_expression"].strip())
        if key in seen:
            continue
        seen.add(key)
        sample_id = f"vid_{len(samples):04d}"
        samples.append(VIDSample(
            sample_id=sample_id,
            sentence=row["sentence"].strip(),
            vid_expression=row["vid_expression"].strip(),
            vid_lemmas=row.get("vid_lemmas", "").strip(),
            version=row.get("version", ""),
            split=row.get("split", ""),
        ))

    log.info(f"Loaded {len(raw_rows)} rows → {len(samples)} unique (sentence, VID) pairs")

    if limit > 0:
        samples = samples[:limit]
        log.info(f"  Limited to {limit} samples for testing")

    return samples


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Golden Dataset Pipeline for VID Lexical Simplification"
    )
    parser.add_argument(
        "--input_csv", type=str,
        default=str(PROJECT_ROOT / "outputs" / "vid_samples" / "vid_samples.csv"),
        help="Path to vid_samples.csv",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default=str(PROJECT_ROOT / "outputs" / "vid_golden"),
        help="Output directory for pipeline results",
    )
    parser.add_argument(
        "--phase", type=str, default="all",
        choices=["all", "generate", "evaluate", "aggregate", "hitl"],
        help="Which phase to run (hitl = export human review subset)",
    )
    parser.add_argument(
        "--models", type=str, default="gpt-4o,gpt-5,gpt-5.2,gpt-5.4",
        help="Comma-separated Azure OpenAI deployment names",
    )
    parser.add_argument("--multi-candidate", action="store_true",
                        help="Strategy 2: k=3 candidates per model (temps 0.2, 0.5, 0.8)")
    parser.add_argument("--limit", type=int, default=0, help="Limit samples (0 = all)")
    parser.add_argument("--min_overall", type=float, default=3.5, help="Min avg score threshold")
    parser.add_argument("--min_evaluators", type=int, default=2, help="Min evaluators with score>=4")
    parser.add_argument("--max-variants", type=int, default=3,
                        help="Max distinct simplification variants per sample in golden set (1-3)")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between API calls (sec)")
    parser.add_argument("--retries", type=int, default=2, help="Retry count per API call")
    parser.add_argument("--workers", type=int, default=8,
                        help="Max parallel API calls (default: 8)")
    parser.add_argument("--hitl-size", type=int, default=200,
                        help="Number of samples to export for human review")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock LLM clients (no API calls, for testing pipeline flow)")

    args = parser.parse_args()
    multi_candidate = getattr(args, "multi_candidate", False)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load samples
    samples = load_vid_samples(args.input_csv, limit=args.limit)
    if not samples:
        log.error("No samples loaded. Check input CSV path.")
        sys.exit(1)

    # Initialize LLM clients
    clients: Dict[str, BaseLLMClient] = {}

    if args.mock:
        # Mock mode: 4 simulated OpenAI models
        mock_names = ["mock_gpt-4o", "mock_gpt-5", "mock_gpt-5.2", "mock_gpt-5.4"]
        for mn in mock_names:
            clients[mn] = MockLLMClient(mn)
            log.info(f"  [{mn}] Mock client initialized")
    else:
        requested_models = [m.strip() for m in args.models.split(",")]
        for model_name in requested_models:
            config = MODEL_CONFIGS.get(model_name)
            if not config:
                log.warning(f"Unknown model '{model_name}'. "
                            f"Available: {list(MODEL_CONFIGS.keys())}")
                continue
            try:
                client = AzureGPTClient(
                    model_name=model_name,
                    deployment=config["deployment"],
                    supports_temperature=config.get("supports_temperature", True),
                )
                clients[model_name] = client
                log.info(f"  [{model_name}] Initialized (deployment={config['deployment']})")
            except Exception as e:
                log.warning(f"  [{model_name}] Not available: {e}")

    if not clients:
        log.error("No LLM clients available. Check Azure auth (az login).")
        sys.exit(1)

    mode_str = "MULTI-CANDIDATE" if multi_candidate else "SINGLE"
    log.info(f"\nMode: {mode_str}")
    log.info(f"Active models: {list(clients.keys())}")
    log.info(f"Samples: {len(samples)}")
    log.info(f"Output: {args.output_dir}\n")

    model_names = list(clients.keys())

    # ── Run phases ──────────────────────────────────────────────────
    golden = None

    if args.phase in ("all", "generate"):
        generations = run_generation(
            samples, clients, args.output_dir,
            retry_count=args.retries, delay=args.delay,
            multi_candidate=multi_candidate,
            max_workers=args.workers,
        )
    else:
        generations = load_checkpoint(
            os.path.join(args.output_dir, "phase1_generations.jsonl")
        )
        log.info(f"Loaded {len(generations)} generations from checkpoint")

    if args.phase in ("all", "evaluate"):
        evaluations = run_evaluation(
            samples, generations, clients, args.output_dir,
            retry_count=args.retries, delay=args.delay,
            multi_candidate=multi_candidate,
            max_workers=args.workers,
        )
    else:
        evaluations = load_checkpoint(
            os.path.join(args.output_dir, "phase2_evaluations.jsonl")
        )
        log.info(f"Loaded {len(evaluations)} evaluations from checkpoint")

    if args.phase in ("all", "aggregate"):
        max_variants = getattr(args, "max_variants", 3)
        golden = run_aggregation(
            samples, generations, evaluations, model_names,
            args.output_dir,
            min_overall=args.min_overall,
            min_evaluators=args.min_evaluators,
            max_variants=max_variants,
        )

    if args.phase in ("all", "hitl"):
        if golden is None:
            # Try loading from CSV output
            golden_csv = os.path.join(args.output_dir, "golden_vid_simplifications.csv")
            if os.path.exists(golden_csv):
                golden = []
                with open(golden_csv, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        golden.append(GoldenEntry(
                            sample_id=row["sample_id"],
                            original_sentence=row["original_sentence"],
                            vid_expression=row["vid_expression"],
                            vid_lemmas=row["vid_lemmas"],
                            simplified_sentence=row["simplified_sentence"],
                            replacement_text=row["replacement_text"],
                            source_model=row["source_model"],
                            avg_semantic=float(row["avg_semantic"]),
                            avg_grammaticality=float(row["avg_grammaticality"]),
                            avg_simplification=float(row["avg_simplification"]),
                            avg_fluency=float(row["avg_fluency"]),
                            avg_overall=float(row["avg_overall"]),
                            evaluator_consensus=int(row["evaluator_consensus"]),
                            variant_rank=int(row.get("variant_rank", 1)),
                            version=row.get("version", ""),
                            split=row.get("split", ""),
                        ))
                log.info(f"Loaded {len(golden)} golden entries from {golden_csv}")
            else:
                log.error("No golden entries found. Run aggregate phase first.")
                sys.exit(1)

        run_hitl_export(
            golden, samples, args.output_dir,
            hitl_size=args.hitl_size,
        )

    log.info("\nPipeline complete.")


if __name__ == "__main__":
    main()
