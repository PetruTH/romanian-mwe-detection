#!/usr/bin/env python3
"""
Out-of-domain VID simplification pipeline.

Takes RoBERT prediction results (CSV), filters VID-type MWEs,
deduplicates by sentence, and generates simplifications using an LLM.

Input:  results_05_fix_dashes_and_comprehension.csv (from run_robert_prediction.py)
Output: out_of_domain_vid_simplifications.csv + .jsonl

Usage:
    # Default (GPT-5.4, your Azure endpoint)
    python scripts/simplify_out_of_domain.py

    # Custom model
    python scripts/simplify_out_of_domain.py --model gpt-4o --workers 16

    # External endpoint with API key
    python scripts/simplify_out_of_domain.py --model Mistral-Large-3 \
        --endpoint "https://pact-ml-experiments-oai-scus.services.ai.azure.com/" \
        --api-key "..."

    # Limit samples
    python scripts/simplify_out_of_domain.py --limit 10
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_checkpoint_lock = threading.Lock()

# ── Prompt (same as golden pipeline) ─────────────────────────────────────

SYSTEM_PROMPT = """\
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

USER_TEMPLATE = """\
Propoziția originală: {sentence}
Expresia idiomatică (VID): {vid_expression}

Înlocuiește expresia idiomatică cu UN SINGUR VERB simplu (max 2 cuvinte dacă e reflexiv, ex: "se desfășoară").

Răspunde STRICT în format JSON:
{{"simplified_sentence": "propoziția cu VID-ul înlocuit", "replacement_text": "VERBUL care înlocuiește VID-ul (un singur cuvânt sau verb reflexiv)"}}"""


# ── Azure model client ───────────────────────────────────────────────────

class AzureModel:
    DEFAULT_ENDPOINT = "REDACTED"
    DEFAULT_API_VERSION = "2025-01-01-preview"

    def __init__(self, deployment, endpoint=None, api_version=None, api_key=None):
        from openai import AzureOpenAI

        self.name = deployment
        self.deployment = deployment
        self.supports_temperature = not deployment.startswith("gpt-5")

        endpoint = endpoint or self.DEFAULT_ENDPOINT
        api_version = api_version or self.DEFAULT_API_VERSION

        if api_key:
            self.client = AzureOpenAI(
                azure_endpoint=endpoint, api_key=api_key, api_version=api_version,
            )
        else:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            credential = DefaultAzureCredential(exclude_shared_token_cache_credential=True)
            token_provider = get_bearer_token_provider(
                credential, "https://cognitiveservices.azure.com/.default"
            )
            self.client = AzureOpenAI(
                azure_endpoint=endpoint,
                azure_ad_token_provider=token_provider,
                api_version=api_version,
            )

    def generate(self, sentence, vid_expression):
        user_prompt = USER_TEMPLATE.format(
            sentence=sentence, vid_expression=vid_expression,
        )
        kwargs = {
            "model": self.deployment,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.supports_temperature:
            kwargs["temperature"] = 0.3
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content.strip()


# ── Helpers ──────────────────────────────────────────────────────────────

def parse_json_response(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}


def extract_vid_expressions(mwe_detected: str) -> List[str]:
    """Extract VID expressions from mwe_detected field like '[VID] "sub semnul"'."""
    return re.findall(r'\[VID\]\s*"([^"]+)"', mwe_detected)


def load_and_dedup_vid_samples(csv_path: str, limit: int = 0) -> List[dict]:
    """Load RoBERT predictions, filter VID-only, dedup by (sentence, vid_expression)."""
    with open("C:\\Users\\petrucristea\\OneDrive - Microsoft\\Desktop\\llm\\disertatie\\romanian-mwe-detection\\outputs\\out_of_domain\\robert_predictions_deduped.csv", "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    log.info(f"Loaded {len(all_rows)} total rows from {csv_path}")

    # Filter rows with VID and extract expressions
    vid_samples = []
    seen = set()
    for row in all_rows:
        mwe = row.get("mwe_detected", "")
        if "VID" not in mwe:
            continue
        vids = extract_vid_expressions(mwe)
        for vid_expr in vids:
            key = (row["sentence"].strip(), vid_expr.strip())
            if key in seen:
                continue
            seen.add(key)
            vid_samples.append({
                "sample_id": f"ood_{len(vid_samples):04d}",
                "sentence": row["sentence"].strip(),
                "vid_expression": vid_expr.strip(),
                "source_file": row.get("source_file", ""),
            })

    vid_samples.sort(key=lambda x: x["sample_id"])
    log.info(f"VID rows: {sum(1 for r in all_rows if 'VID' in r.get('mwe_detected',''))}")
    log.info(f"After dedup: {len(vid_samples)} unique (sentence, VID) pairs")

    if limit > 0:
        vid_samples = vid_samples[:limit]
        log.info(f"Limited to {limit} samples")

    return vid_samples


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Simplify out-of-domain VIDs detected by RoBERT"
    )
    parser.add_argument("--input", type=str,
                        default=str(PROJECT_ROOT / "scripts" / "scripts" /
                                    "results_05_fix_dashes_and_comprehension.csv"),
                        help="Path to RoBERT predictions CSV")
    parser.add_argument("--model", type=str, default="gpt-5.4",
                        help="Azure deployment name")
    parser.add_argument("--endpoint", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-version", type=str, default=None)
    parser.add_argument("--output_dir", type=str,
                        default=str(PROJECT_ROOT / "outputs" / "out_of_domain"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--delay", type=float, default=0.1)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load and dedup
    samples = load_and_dedup_vid_samples(args.input, limit=args.limit)
    if not samples:
        log.error("No VID samples found.")
        sys.exit(1)

    # Init model
    api_key = getattr(args, "api_key", None) or os.environ.get("AZURE_API_KEY")
    model = AzureModel(
        deployment=args.model,
        endpoint=args.endpoint,
        api_version=getattr(args, "api_version", None),
        api_key=api_key,
    )
    log.info(f"Model: {model.name}")

    # Checkpoint
    model_safe = args.model.replace("/", "_")
    checkpoint_path = os.path.join(args.output_dir, f"ood_simplifications_{model_safe}.jsonl")
    existing = {}
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["sample_id"]] = rec
        log.info(f"Checkpoint: {len(existing)} existing")

    # Generate simplifications
    todo = [s for s in samples if s["sample_id"] not in existing]
    log.info(f"To generate: {len(todo)} (skipping {len(samples) - len(todo)} from checkpoint)")

    def _simplify_one(sample):
        sid = sample["sample_id"]
        result = {
            "sample_id": sid,
            "sentence": sample["sentence"],
            "vid_expression": sample["vid_expression"],
            "source_file": sample["source_file"],
            "simplified_sentence": "",
            "replacement_text": "",
            "valid_json": False,
            "error": "",
        }
        for attempt in range(args.retries + 1):
            try:
                raw = model.generate(sample["sentence"], sample["vid_expression"])
                parsed = parse_json_response(raw)
                if "simplified_sentence" in parsed:
                    result["simplified_sentence"] = parsed["simplified_sentence"]
                    result["replacement_text"] = parsed.get("replacement_text", "")
                    result["valid_json"] = True
                    break
            except Exception as e:
                result["error"] = str(e)[:200]
                if attempt < args.retries:
                    time.sleep(args.delay * (attempt + 1))
        return result

    errors = 0
    new_results = []

    if args.workers > 1 and len(todo) > 1:
        log.info(f"Parallel generation (workers={args.workers})")
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_simplify_one, s): s for s in todo}
            for future in as_completed(futures):
                result = future.result()
                if not result["valid_json"]:
                    errors += 1
                with _checkpoint_lock:
                    with open(checkpoint_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(result, ensure_ascii=False) + "\n")
                existing[result["sample_id"]] = result
                new_results.append(result)
                done += 1
                if done % 10 == 0:
                    log.info(f"  Progress: {done}/{len(todo)} (errors: {errors})")
    else:
        for i, sample in enumerate(todo):
            result = _simplify_one(sample)
            if not result["valid_json"]:
                errors += 1
            with open(checkpoint_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            existing[result["sample_id"]] = result
            new_results.append(result)
            if (i + 1) % 10 == 0:
                log.info(f"  Progress: {i+1}/{len(todo)} (errors: {errors})")
            time.sleep(args.delay)

    log.info(f"\nDone: {len(new_results)} new, {errors} errors")

    # Merge all results in order
    all_results = [existing[s["sample_id"]] for s in samples if s["sample_id"] in existing]

    # Write CSV
    csv_path = os.path.join(args.output_dir, f"ood_vid_simplifications_{model_safe}.csv")
    fieldnames = [
        "sample_id", "sentence", "vid_expression",
        "simplified_sentence", "replacement_text",
        "valid_json", "source_file",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)
    log.info(f"CSV: {csv_path}")

    # Summary
    valid = sum(1 for r in all_results if r.get("valid_json"))
    single_verb = sum(1 for r in all_results
                      if r.get("replacement_text") and len(r["replacement_text"].split()) <= 2)
    print("\n" + "=" * 60)
    print(f"OUT-OF-DOMAIN VID SIMPLIFICATION — {args.model}")
    print("=" * 60)
    print(f"  Total unique VID samples:  {len(samples)}")
    print(f"  Simplifications generated: {len(all_results)}")
    print(f"  Valid JSON rate:           {100*valid/max(len(all_results),1):.1f}%")
    print(f"  Single verb rate:          {100*single_verb/max(len(all_results),1):.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
