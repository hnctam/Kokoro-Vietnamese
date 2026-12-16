"""Context-aware Vietnamese G2P factory shared by training and inference.

``vig2p`` phonemizes one word at a time. The ``sea_g2p`` backend underneath is
a Vietnamese/English code-switching engine and decides the language from the
surrounding words. A lone unaccented token such as ``do`` or ``me`` therefore
falls into the English lexicon (``dˈuː``, ``mˈiː``) even when it is Vietnamese
(``zˈɔ``, ``mˈɛ``). Prefixing each token with a Vietnamese word restores the
context; genuine English words (``start``, ``team``) stay English.
"""

from __future__ import annotations

CONTEXT_WORD = "tôi"


class ContextBackend:
    """Wraps a sea_g2p backend, giving each word a Vietnamese context."""

    def __init__(self, backend=None, context_word: str = CONTEXT_WORD):
        if backend is None:
            from vig2p.core import create_backend

            backend = create_backend()
        self.backend = backend
        self.context_word = context_word
        self._cache: dict[str, str] = {}

    @staticmethod
    def _text(result) -> str:
        return result[0] if isinstance(result, tuple) else str(result)

    def run(self, text: str):
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        raw = self._text(self.backend.run(text))
        out = raw
        if any(ch.isalpha() for ch in text):
            ctx = self._text(self.backend.run(f"{self.context_word} {text}"))
            head, sep, tail = ctx.partition(" ")
            if sep and tail.strip():
                out = tail.strip()
        self._cache[text] = out
        return out


def create_vi_g2p():
    """Return a ``vig2p.VietnameseG2P`` that keeps Vietnamese context per word."""
    from vig2p import VietnameseG2P

    return VietnameseG2P(backend=ContextBackend())


def phonemize(text: str) -> str:
    return create_vi_g2p()(text)
