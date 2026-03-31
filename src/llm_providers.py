"""
LLM Provider Abstraction Layer
===============================

Unified interface for multiple LLM backends used in VID simplification.

Supported backends:
  - openai    : Azure OpenAI (default) — gpt-4o, gpt-5.x
  - huggingface : HuggingFace transformers (local or Hub)
  - gemini    : Google Gemini API
  - claude    : Anthropic Claude API
  - local     : Local server (OpenAI-compatible, e.g. vLLM, Ollama)

Usage:
    provider = create_provider(model_type="openai", model_name="gpt-5.4")
    result = provider.simplify(sentence, vid_expression, vid_lemmas)
"""

import json
import re
import logging
from abc import ABC, abstractmethod
from typing import Optional

log = logging.getLogger(__name__)

# ── Shared prompts ───────────────────────────────────────────────────────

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
{lemmas_line}
Înlocuiește expresia idiomatică cu UN SINGUR VERB simplu (max 2 cuvinte dacă e reflexiv, ex: "se desfășoară").

Răspunde STRICT în format JSON:
{{"simplified_sentence": "propoziția cu VID-ul înlocuit", "replacement_text": "VERBUL care înlocuiește VID-ul (un singur cuvânt sau verb reflexiv)"}}"""


def _build_user_prompt(sentence: str, vid_expression: str, vid_lemmas: str = "") -> str:
    lemmas_line = f"Lemele VID: {vid_lemmas}\n" if vid_lemmas else ""
    return USER_TEMPLATE.format(
        sentence=sentence,
        vid_expression=vid_expression,
        lemmas_line=lemmas_line,
    )


def parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, handling markdown fences."""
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


# ── Base class ───────────────────────────────────────────────────────────

class LLMProvider(ABC):
    """Abstract base for all LLM providers."""

    name: str = "base"

    @abstractmethod
    def generate_raw(self, system: str, user: str) -> str:
        """Send system+user prompt, return raw text response."""

    def simplify(self, sentence: str, vid_expression: str, vid_lemmas: str = "") -> dict:
        """Generate a VID simplification. Returns parsed dict or {}."""
        user_prompt = _build_user_prompt(sentence, vid_expression, vid_lemmas)
        raw = self.generate_raw(SYSTEM_PROMPT, user_prompt)
        return parse_json_response(raw)


# ── Azure OpenAI ─────────────────────────────────────────────────────────

class AzureOpenAIProvider(LLMProvider):
    """Azure OpenAI backend (default)."""

    DEFAULT_ENDPOINT = "REDACTED"
    DEFAULT_API_VERSION = "2025-01-01-preview"

    def __init__(self, model_name: str = "gpt-5.4", **kwargs):
        from openai import AzureOpenAI

        self.name = model_name
        self.deployment = kwargs.get("deployment", model_name)
        self.supports_temperature = not model_name.startswith("gpt-5")

        endpoint = kwargs.get("endpoint") or self.DEFAULT_ENDPOINT
        api_version = kwargs.get("api_version") or self.DEFAULT_API_VERSION
        api_key = kwargs.get("api_key")

        if api_key:
            self.client = AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=api_version,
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

    def generate_raw(self, system: str, user: str) -> str:
        kwargs = {
            "model": self.deployment,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.supports_temperature:
            kwargs["temperature"] = 0.3
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content.strip()


# ── HuggingFace ──────────────────────────────────────────────────────────

class HuggingFaceProvider(LLMProvider):
    """HuggingFace transformers (local causal LM)."""

    def __init__(self, model_name: str, **kwargs):
        import torch
        from transformers import AutoTokenizer, pipeline

        self.name = model_name.split("/")[-1]
        device = kwargs.get("device", "auto")

        log.info(f"Loading HuggingFace model: {model_name} (device={device})")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        self.pipe = pipeline(
            "text-generation",
            model=model_name,
            tokenizer=tokenizer,
            device_map=device,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        )
        log.info(f"Model loaded: {model_name}")

    def generate_raw(self, system: str, user: str) -> str:
        prompt = f"{system}\n\n{user}"
        outputs = self.pipe(
            prompt,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.3,
            num_return_sequences=1,
            return_full_text=False,
        )
        return outputs[0]["generated_text"].strip()


# ── Google Gemini ────────────────────────────────────────────────────────

class GeminiProvider(LLMProvider):
    """Google Gemini API backend."""

    def __init__(self, model_name: str = "gemini-2.0-flash", **kwargs):
        import google.generativeai as genai
        import os

        api_key = kwargs.get("api_key") or os.environ.get("GEMINI_API_KEY", "")
        genai.configure(api_key=api_key)
        self.name = model_name
        self.model = genai.GenerativeModel(model_name)

    def generate_raw(self, system: str, user: str) -> str:
        response = self.model.generate_content(
            f"{system}\n\n{user}",
            generation_config={"temperature": 0.3},
        )
        return response.text.strip()


# ── Anthropic Claude ─────────────────────────────────────────────────────

class ClaudeProvider(LLMProvider):
    """Anthropic Claude API backend."""

    def __init__(self, model_name: str = "claude-sonnet-4-20250514", **kwargs):
        import anthropic
        import os

        api_key = kwargs.get("api_key") or os.environ.get("ANTHROPIC_API_KEY", "")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.name = model_name
        self.model_name = model_name

    def generate_raw(self, system: str, user: str) -> str:
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=512,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=0.3,
        )
        return message.content[0].text.strip()


# ── Local / OpenAI-compatible ────────────────────────────────────────────

class LocalProvider(LLMProvider):
    """Local server with OpenAI-compatible API (vLLM, Ollama, LM Studio)."""

    def __init__(self, model_name: str = "local-model", **kwargs):
        from openai import OpenAI

        base_url = kwargs.get("base_url") or "http://localhost:11434/v1"
        api_key = kwargs.get("api_key") or "not-needed"

        self.name = model_name
        self.model_name = model_name
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate_raw(self, system: str, user: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()


# ── Factory ──────────────────────────────────────────────────────────────

_PROVIDERS = {
    "openai": AzureOpenAIProvider,
    "huggingface": HuggingFaceProvider,
    "gemini": GeminiProvider,
    "claude": ClaudeProvider,
    "local": LocalProvider,
}


def create_provider(
    model_type: str = "openai",
    model_name: str = "gpt-5.4",
    **kwargs,
) -> LLMProvider:
    """
    Create an LLM provider.

    Args:
        model_type: One of openai, huggingface, gemini, claude, local
        model_name: Model name / deployment name
        **kwargs: Extra args passed to the provider (api_key, endpoint, device, etc.)
    """
    cls = _PROVIDERS.get(model_type)
    if cls is None:
        raise ValueError(
            f"Unknown model_type={model_type!r}. "
            f"Supported: {', '.join(_PROVIDERS.keys())}"
        )
    return cls(model_name=model_name, **kwargs)
