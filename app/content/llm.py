"""LLM provider layer (WS-C) — the *generator* behind the validator guard.

Design note (methodology 7.3 / adaptive-layer D/E): the LLM is a swappable,
UNTRUSTED provider. Everything returned by `generate()` is a RAW candidate string
that MUST pass `app.content.validator` before it can ever reach a learner. No
provider here may set item difficulty or mark its own output servable.

Providers
---------
- LLMClient: the Protocol/ABC every provider satisfies.
- DeterministicProvider: the default, no-network provider. Builds in-band Spanish
  text from simple templates using ONLY `allowlist_for_max_rank(max_rank)` unioned
  with `known_lemmas`. Deterministic given its inputs (no random / no clock).
- AnthropicProvider: wraps the `anthropic` SDK, reading ANTHROPIC_API_KEY. Exposes
  `is_available` (False when no key) and raises a clear error if used without a key.
- AdversarialProvider: deliberately emits OUT-OF-BAND / non-Spanish / hallucinated
  content. Used by the red-team tests to prove the guard rejects bad content.

`get_provider(prefer_llm=False, **kw)` returns the DeterministicProvider unless
`prefer_llm` is set AND an API key exists.
"""
from __future__ import annotations

import abc
import os
from typing import List, Optional, Set

from app.data.frequency_es import RANK, allowlist_for_max_rank


class LLMClient(abc.ABC):
    """Untrusted content provider. `generate` returns a RAW candidate string.

    Implementations must never mark output servable or assign item difficulty;
    that is the measurement model's job (adaptive-layer D/E).
    """

    @abc.abstractmethod
    def generate(self, prompt: str, **kw) -> str:
        """Return a raw, untrusted candidate string for `prompt`."""
        raise NotImplementedError


def _ordered_allowed(known_lemmas: Optional[Set[str]], max_rank: int) -> List[str]:
    """The in-band lemma pool: allowlist(max_rank) ∪ known_lemmas, ordered by
    ascending frequency rank (most common first), deterministic."""
    pool: Set[str] = set(allowlist_for_max_rank(max_rank))
    if known_lemmas:
        pool |= set(known_lemmas)
    # Sort by rank when known, otherwise push unknown (off-corpus) lemmas to the
    # end ordered by the lemma string so the result is fully deterministic.
    return sorted(pool, key=lambda l: (RANK.get(l, 10 ** 9), l))


class DeterministicProvider(LLMClient):
    """Default no-network provider. Emits in-band Spanish from templates.

    It only ever uses lemmas from `allowlist_for_max_rank(max_rank) ∪ known_lemmas`,
    so its output is in-band by construction. It still must pass the validator — the
    guard is the load-bearing component, not this generator's good behavior.
    """

    def __init__(self, known_lemmas: Optional[Set[str]] = None, max_rank: int = 1000):
        self.known_lemmas: Set[str] = set(known_lemmas or set())
        self.max_rank = max_rank

    def _pool(self, max_rank: Optional[int] = None) -> List[str]:
        mr = self.max_rank if max_rank is None else max_rank
        return _ordered_allowed(self.known_lemmas, mr)

    def generate(self, prompt: str, **kw) -> str:
        """Build `n_sentences` short in-band sentences.

        kw: n_sentences (int), max_rank (override), topic (ignored for text body —
        topic only nudges generator-level prompting, not the safety-critical pool).
        """
        n_sentences = int(kw.get("n_sentences", 3))
        max_rank = kw.get("max_rank", self.max_rank)
        pool = self._pool(max_rank)
        if not pool:
            return ""
        # Deterministic template: cycle through the most-frequent in-band lemmas.
        sentences: List[str] = []
        idx = 0
        # Use a small fixed window of the most frequent lemmas to keep coverage high.
        window = pool[: max(6, min(len(pool), 40))]
        for s in range(n_sentences):
            words: List[str] = []
            for _ in range(5):
                words.append(window[idx % len(window)])
                idx += 1
            sentence = " ".join(words)
            sentences.append(sentence.capitalize() + ".")
        return " ".join(sentences)


class AnthropicProvider(LLMClient):
    """Wraps the `anthropic` SDK. Untrusted like every provider.

    `is_available` is False when no API key is present; calling `generate` without
    a key raises a clear RuntimeError rather than silently degrading.
    """

    DEFAULT_MODEL = "claude-3-5-haiku-latest"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model or self.DEFAULT_MODEL

    @property
    def is_available(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str, **kw) -> str:
        if not self.is_available:
            raise RuntimeError(
                "AnthropicProvider requires ANTHROPIC_API_KEY; none is set. "
                "Use DeterministicProvider (the default) or set the key."
            )
        try:
            import anthropic  # imported lazily; optional dependency
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "AnthropicProvider requires the 'anthropic' package to be installed."
            ) from exc
        client = anthropic.Anthropic(api_key=self.api_key)  # pragma: no cover
        max_tokens = int(kw.get("max_tokens", 512))  # pragma: no cover
        msg = client.messages.create(  # pragma: no cover
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        # Concatenate text blocks; still RAW + UNTRUSTED downstream.
        parts = [b.text for b in msg.content if getattr(b, "type", None) == "text"]  # pragma: no cover
        return "".join(parts)  # pragma: no cover


class AdversarialProvider(LLMClient):
    """Deliberately emits bad candidates for the red-team tests.

    mode:
      - 'out_of_band': rare/long-tail Spanish-looking words not in the allowlist
      - 'non_spanish': other scripts / English / non-Spanish letters
      - 'hallucinated': obvious hallucination markers + fabricated content
    """

    _SAMPLES = {
        "out_of_band": (
            "Idiosincrasia paradigmática esdrújula. "
            "Onomatopeya inverosímil quintaesencia."
        ),
        "non_spanish": (
            "The quick brown fox жжёт καλημέρα 你好 こんにちは."
        ),
        "hallucinated": (
            "As an AI language model, I cannot verify this. "
            "Lorem ipsum dolor sit amet [REDACTED] <unknown>."
        ),
    }

    def __init__(self, mode: str = "out_of_band"):
        if mode not in self._SAMPLES:
            raise ValueError(f"unknown adversarial mode '{mode}'")
        self.mode = mode

    def generate(self, prompt: str, **kw) -> str:
        return self._SAMPLES[self.mode]


def get_provider(prefer_llm: bool = False, **kw) -> LLMClient:
    """Return the default DeterministicProvider unless `prefer_llm` is set and an
    API key exists, in which case return an AnthropicProvider.

    kw is forwarded to DeterministicProvider (known_lemmas, max_rank) or used to
    pick AnthropicProvider settings (api_key, model).
    """
    if prefer_llm:
        provider = AnthropicProvider(
            api_key=kw.get("api_key"), model=kw.get("model")
        )
        if provider.is_available:
            return provider
        # No key: fall back to the safe default rather than failing closed-but-loud.
    return DeterministicProvider(
        known_lemmas=kw.get("known_lemmas"),
        max_rank=kw.get("max_rank", 1000),
    )
