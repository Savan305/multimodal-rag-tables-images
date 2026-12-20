"""Language-model access: providers, prompts and the offline answer builder.

Providers (same small interface, `LLMProvider.generate`):
  * offline - no model; the answer is built from the matching content
  * ollama  - local Ollama server (text model, plus an optional vision model)
  * gemini  - Google Gemini REST API (free tier, key in .env)

`LLMService` is what the rest of the backend uses. It knows the prompts:
describing images, summarising tables and answering questions.
To add a provider: subclass LLMProvider and add it to `build_llm_provider`.
"""

from __future__ import annotations

import base64
import logging
import re
from abc import ABC, abstractmethod
from typing import Optional

from backend.config import Settings
from backend.errors import ProviderError
from backend.models import ContextItem, Usage
from backend.processing.image_processor import VISION_PROMPT, parse_vision_reply
from backend.rag.embeddings import content_terms
from backend.services.http_client import post_json

log = logging.getLogger(__name__)

NOT_FOUND_TEXT = "I couldn't find this in your documents."

SYSTEM_PROMPT = (
    "You answer questions about the user's documents. "
    "Answer ONLY from the provided context. Do not use outside knowledge and never invent facts. "
    "Quote exact numbers exactly as they appear in the context (same digits, commas, units and symbols); "
    "do not round or reformat them. "
    "If the context does not contain the answer, reply exactly: " + NOT_FOUND_TEXT + " "
    "Keep the answer short. After the answer, cite the context entries you used like [1] or [2]."
)

# Rough token cost of one image, used only for cost estimates.
_IMAGE_TOKEN_CHARS = 4000


# --------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------


class LLMProvider(ABC):
    name: str = "base"
    supports_vision: bool = False
    is_remote: bool = False  # True when text leaves this computer (cost estimates)

    def __init__(self) -> None:
        self.usage = Usage()

    def check_config(self) -> Optional[str]:
        """Return a human-readable problem, or None when the setup looks fine."""
        return None

    @abstractmethod
    def generate(self, system: str, prompt: str, images: Optional[list[bytes]] = None) -> str:
        """Return the model's text answer. Raise ProviderError with a clear message on failure."""


class OfflineLLM(LLMProvider):
    """Placeholder used when LLM_PROVIDER=offline. It never generates text."""

    name = "offline"

    def generate(self, system: str, prompt: str, images: Optional[list[bytes]] = None) -> str:
        raise ProviderError("LLM generation is turned off (LLM_PROVIDER=offline).")


class OllamaLLM(LLMProvider):
    """Local Ollama. `vision_model` (OLLAMA_VISION_MODEL) enables image understanding."""

    name = "ollama"

    def __init__(self, model: str, vision_model: str, base_url: str, timeout: float) -> None:
        super().__init__()
        self.model, self.vision_model = model, vision_model.strip()
        self.base_url, self.timeout = base_url.rstrip("/"), timeout
        self.supports_vision = bool(self.vision_model)

    def generate(self, system: str, prompt: str, images: Optional[list[bytes]] = None) -> str:
        use_images = bool(images) and self.supports_vision
        model = self.vision_model if use_images else self.model
        message: dict = {"role": "user", "content": prompt}
        if use_images:
            message["images"] = [base64.b64encode(b).decode("ascii") for b in images or []]
        self.usage.record(len(system) + len(prompt) + (_IMAGE_TOKEN_CHARS * len(images or []) if use_images else 0))
        data = post_json(
            f"{self.base_url}/api/chat",
            {
                "model": model,
                "messages": [{"role": "system", "content": system}, message],
                "stream": False,
                "options": {"temperature": 0},
            },
            service="Ollama",
            timeout=self.timeout,
            connect_hint=(
                f"Is Ollama running at {self.base_url}? Start it with 'ollama serve' "
                f"(or open the Ollama app) and run 'ollama pull {model}'."
            ),
        )
        text = (data.get("message") or {}).get("content", "")
        if not text.strip():
            raise ProviderError("Ollama returned an empty answer.")
        return text.strip()


class GeminiLLM(LLMProvider):
    """Google Gemini over REST. All current Gemini models accept images."""

    name = "gemini"
    supports_vision = True
    is_remote = True

    def __init__(self, model: str, api_key: str, timeout: float) -> None:
        super().__init__()
        self.model, self.api_key, self.timeout = model, api_key.strip(), timeout

    def check_config(self) -> Optional[str]:
        if not self.api_key:
            return "LLM_PROVIDER is 'gemini' but GEMINI_API_KEY is empty. Add your key to .env."
        return None

    def generate(self, system: str, prompt: str, images: Optional[list[bytes]] = None) -> str:
        problem = self.check_config()
        if problem:
            raise ProviderError(problem)
        parts: list[dict] = [{"text": prompt}]
        for image in images or []:
            parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image).decode("ascii")}})
        self.usage.record(len(system) + len(prompt) + _IMAGE_TOKEN_CHARS * len(images or []))
        data = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 2048},
            },
            service="Gemini",
            timeout=self.timeout,
            headers={"x-goog-api-key": self.api_key},
            connect_hint="Check your internet connection.",
        )
        candidates = data.get("candidates") or []
        texts = [
            p.get("text", "")
            for p in ((candidates[0].get("content") or {}).get("parts") or [])
        ] if candidates else []
        text = "".join(texts).strip()
        if not text:
            raise ProviderError("Gemini returned no answer (the request may have been blocked or was empty).")
        return text


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Create the provider chosen by LLM_PROVIDER."""
    model = settings.resolved_llm_model
    if settings.llm_provider == "ollama":
        return OllamaLLM(model, settings.ollama_vision_model, settings.ollama_base_url, settings.llm_timeout_seconds)
    if settings.llm_provider == "gemini":
        return GeminiLLM(model, settings.gemini_api_key, settings.llm_timeout_seconds)
    return OfflineLLM()


# --------------------------------------------------------------------------
# Offline answer builder (used when LLM_PROVIDER=offline)
# --------------------------------------------------------------------------

_PIPE = re.compile(r"(?<!\\)\|")


def _markdown_rows(markdown: str) -> list[list[str]]:
    rows = []
    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith("|"):
            rows.append([c.strip().replace("\\|", "|") for c in _PIPE.split(line.strip("|"))])
    return rows


def _md_line(cells: list[str]) -> str:
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def pick_table_rows(markdown: str, question: str, limit: int = 3) -> str:
    """Header + the rows that share the most words with the question (or the first rows)."""
    rows = [r for r in _markdown_rows(markdown) if not all(set(c) <= set("-: ") for c in r)]
    if len(rows) < 2:
        return markdown
    header, body = rows[0], rows[1:]
    terms = set(content_terms(question))
    scored = [(len(terms & set(content_terms(" ".join(r)))), i, r) for i, r in enumerate(body)]
    best = max(s for s, _, _ in scored)
    chosen = [r for s, _, r in scored if s == best and best > 0][:limit] or body[:limit]
    lines = [_md_line(header), _md_line(["---"] * len(header))] + [_md_line(r) for r in chosen]
    return "\n".join(lines)


def pick_sentences(text: str, question: str, limit: int = 2) -> str:
    """The sentences of a text chunk that best match the question.

    A word that appears in many sentences of the chunk counts less than a rare one,
    so 'headquarters' beats 'company' when the question asks where the company is based.
    """
    terms = set(content_terms(question))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if not sentences:
        return text
    sentence_terms = [set(content_terms(s)) for s in sentences]
    spread = {t: sum(1 for st in sentence_terms if t in st) for t in terms}
    scored = sorted(
        (sum(1.0 / spread[t] for t in terms & st), -i) for i, st in enumerate(sentence_terms)
    )[::-1][:limit]
    keep = sorted(-i for _, i in scored)
    return " ".join(sentences[i] for i in keep)


def build_extractive_answer(question: str, contexts: list[ContextItem], note: str = "") -> str:
    """Answer made only from stored content, with page and table/figure references."""
    blocks: list[str] = []
    for ctx in contexts:
        where = f"**{ctx.document_name}**, page {ctx.page_number}"
        if ctx.content_type == "table":
            title = f" ({ctx.title})" if ctx.title else ""
            blocks.append(f"{where}, table {ctx.item_id}{title}:\n\n{pick_table_rows(ctx.text, question)}")
        elif ctx.content_type in ("image", "chart"):
            label = "chart" if ctx.content_type == "chart" else "image"
            blocks.append(f"{where}, {label} {ctx.item_id}:\n\n{ctx.text[:600]}")
        else:
            blocks.append(f"{where}, text {ctx.item_id}:\n\n{pick_sentences(ctx.text, question)}")
    footer = note or (
        "Note: LLM generation is turned off (LLM_PROVIDER=offline), so this is the best matching "
        "content from your documents, not a written answer."
    )
    return "\n\n".join(blocks) + f"\n\n_{footer}_"


# --------------------------------------------------------------------------
# Service used by the rest of the backend
# --------------------------------------------------------------------------

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def is_not_found_reply(text: str) -> bool:
    """True when the model said it could not find the answer (a short reply with the fixed sentence)."""
    plain = text.lower().replace("\u2019", "'")
    return len(plain) < 200 and (
        "couldn't find this in your documents" in plain or "could not find this in your documents" in plain
    )


class LLMService:
    """High-level actions on top of a provider. All prompts live here."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    @property
    def generation_enabled(self) -> bool:
        return self.provider.name != "offline"

    @property
    def has_vision(self) -> bool:
        return self.generation_enabled and self.provider.supports_vision

    def describe_image(self, png: bytes, caption: str = "") -> tuple[str, str]:
        """Ask the vision model for (kind, description). kind is 'chart' or 'image'."""
        prompt = VISION_PROMPT + (f"\nCaption printed next to it: {caption}" if caption else "")
        reply = self.provider.generate("You describe images from documents accurately.", prompt, [png])
        return parse_vision_reply(reply)

    def summarize_table(self, markdown: str, title: str = "") -> str:
        prompt = (
            "Write 1-2 plain sentences saying what this table shows: the topic, units, time period, and what the "
            "rows and columns are. Do not copy numbers you are unsure about and do not invent any.\n\n"
            f"Title: {title or 'unknown'}\n\n{markdown[:4000]}"
        )
        return self.provider.generate("You summarise tables accurately.", prompt).strip()

    def answer(self, question: str, contexts: list[ContextItem]) -> tuple[str, list[int]]:
        """Ask the model. Returns (answer text, numbers of the context entries it cited)."""
        entries, images = [], []
        for ctx in contexts:
            head = f"[{ctx.index}] Document: {ctx.document_name} | Page {ctx.page_number} | {ctx.content_type} {ctx.item_id}"
            if ctx.title:
                head += f" | Title: {ctx.title}"
            if ctx.content_type == "table":
                body = ctx.text[:6000]
            elif ctx.content_type in ("image", "chart"):
                body = "Description: " + ctx.text[:1500]
                if ctx.image_bytes and self.has_vision:
                    body += " (the image itself is attached)"
                    images.append(ctx.image_bytes)
            else:
                body = ctx.text[:2500]
            entries.append(f"{head}\n{body}")
        prompt = "Context:\n\n" + "\n\n".join(entries) + f"\n\nQuestion: {question}\nAnswer:"
        reply = self.provider.generate(SYSTEM_PROMPT, prompt, images or None)
        if is_not_found_reply(reply):
            return NOT_FOUND_TEXT, []
        cited: list[int] = []
        for match in _CITATION.finditer(reply):
            cited += [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        clean = re.sub(r"\s*" + _CITATION.pattern, "", reply).strip()
        valid = {c.index for c in contexts}
        return clean, [n for n in dict.fromkeys(cited) if n in valid]
