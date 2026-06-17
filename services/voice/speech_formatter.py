"""
services/voice/speech_formatter.py

Cleans model output before it is handed to Piper TTS.

Piper will speak punctuation and special characters literally or crash
on non-ASCII. This formatter removes everything that sounds unnatural
in speech or breaks TTS.

Designed to be called on SHORT chunks (single sentences), not entire
responses — so it can be applied per-sentence in the streaming pipeline.

Known Piper issues this file addresses:
  - Non-ASCII characters crash the subprocess
  - Emojis get spoken as "grinning face" or crash
  - Markdown (**, *, #, `code`) gets spoken literally
  - URLs become word soup
  - Parenthetical asides sound unnatural
  - Number formatting needs natural speech form
  - List bullets become "dash dash" or similar
"""

from __future__ import annotations

import re
import unicodedata

# ── Emoji detection ────────────────────────────────────────────────────── #
# Covers most emoji blocks without requiring the `emoji` library
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # misc symbols and pictographs
    "\U0001F680-\U0001F6FF"  # transport and map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)

# Markdown patterns
_BOLD_ITALIC_RE   = re.compile(r"\*{1,3}(.+?)\*{1,3}")   # **text** *text* ***text***
_CODE_INLINE_RE   = re.compile(r"`+(.+?)`+", re.S)        # `code`
_CODE_BLOCK_RE    = re.compile(r"```[\s\S]+?```")          # ```block```
_HEADING_RE       = re.compile(r"^#{1,6}\s+", re.M)       # # Heading
_BULLET_RE        = re.compile(r"^\s*[-*•·]\s+", re.M)    # - item / * item
_NUMBERED_RE      = re.compile(r"^\s*\d+[.)]\s+", re.M)   # 1. item
_BLOCKQUOTE_RE    = re.compile(r"^>\s*", re.M)             # > quote
_HR_RE            = re.compile(r"^[-*_]{3,}\s*$", re.M)   # --- or ***
_LINK_RE          = re.compile(r"\[([^\]]+)\]\([^)]+\)")  # [text](url)
_URL_RE           = re.compile(r"https?://\S+")            # bare URLs

# Parenthetical whispers "(by the way ...)" — optional, controlled by flag
_PARENS_RE        = re.compile(r"\(([^)]{1,120})\)")

# Number formatting for natural speech
_DECIMAL_RE       = re.compile(r"(\d+)\.(\d+)")           # 3.14 → 3 point 14
_PERCENT_RE       = re.compile(r"(\d+)\s*%")              # 45% → 45 percent
_CURRENCY_RE      = re.compile(r"₹\s*(\d[\d,]*)")         # ₹500 → 500 rupees
_DOLLAR_RE        = re.compile(r"\$\s*(\d[\d,]*)")        # $10 → 10 dollars

# Clean up spacing artifacts
_MULTI_SPACE_RE   = re.compile(r" {2,}")
_MULTI_PUNCT_RE   = re.compile(r"([.!?]){2,}")            # ... → .


class SpeechFormatter:
    """
    Cleans a text string for natural TTS output.

    Usage:
        formatter = SpeechFormatter()
        speech_text = formatter.format(raw_llm_output)
    """

    def __init__(
        self,
        remove_parens: bool = False,
        keep_code_content: bool = True,
    ) -> None:
        """
        remove_parens:     if True, drop parenthetical asides entirely.
                           if False (default), keep the inner text.
        keep_code_content: if True (default), inline code backticks are
                           removed but the content is kept.
                           if False, code is dropped.
        """
        self.remove_parens    = remove_parens
        self.keep_code_content = keep_code_content

    def format(self, text: str) -> str:
        if not text:
            return ""

        t = text

        # ── Remove code blocks first (before other markdown) ──────── #
        t = _CODE_BLOCK_RE.sub(" ", t)

        # ── Inline code ─────────────────────────────────────────────── #
        if self.keep_code_content:
            t = _CODE_INLINE_RE.sub(r"\1", t)
        else:
            t = _CODE_INLINE_RE.sub(" ", t)

        # ── Markdown structural elements ────────────────────────────── #
        t = _HEADING_RE.sub("", t)
        t = _HR_RE.sub("", t)
        t = _BLOCKQUOTE_RE.sub("", t)
        t = _BULLET_RE.sub("", t)
        t = _NUMBERED_RE.sub("", t)
        t = _BOLD_ITALIC_RE.sub(r"\1", t)          # keep inner text
        t = _LINK_RE.sub(r"\1", t)                 # keep link label
        t = _URL_RE.sub("a link", t)               # URLs → "a link"

        # ── Parentheticals ───────────────────────────────────────────── #
        if self.remove_parens:
            t = _PARENS_RE.sub(" ", t)
        else:
            t = _PARENS_RE.sub(r" \1 ", t)         # keep content without parens

        # ── Numbers and symbols → speech-friendly forms ──────────────── #
        t = _CURRENCY_RE.sub(r"\1 rupees", t)
        t = _DOLLAR_RE.sub(r"\1 dollars", t)
        t = _PERCENT_RE.sub(r"\1 percent", t)
        t = _DECIMAL_RE.sub(r"\1 point \2", t)

        # ── Emojis ───────────────────────────────────────────────────── #
        t = _EMOJI_RE.sub(" ", t)

        # ── Non-ASCII safety for Piper ───────────────────────────────── #
        # Replace common lookalike / punctuation chars with ASCII equivalents
        t = t.replace("\u2018", "'").replace("\u2019", "'")  # curly apostrophes
        t = t.replace("\u201c", "").replace("\u201d", "")    # curly quotes → drop
        t = t.replace("\u2013", ", ").replace("\u2014", ", ")  # en/em dash → pause
        t = t.replace("\u2026", "... ")                       # ellipsis
        t = t.replace("\u00b7", " ")                          # middle dot

        # Strip any remaining non-ASCII characters
        t = t.encode("ascii", errors="ignore").decode("ascii")

        # ── Punctuation normalisation ─────────────────────────────────── #
        t = _MULTI_PUNCT_RE.sub(r"\1", t)

        # ── Whitespace ───────────────────────────────────────────────── #
        # Collapse multiple spaces, strip leading/trailing
        t = _MULTI_SPACE_RE.sub(" ", t)
        t = "\n".join(line.strip() for line in t.splitlines())
        t = re.sub(r"\n{2,}", "\n", t)
        t = t.strip()

        return t

    def is_speakable(self, text: str) -> bool:
        """
        Returns True if the text has speakable content after formatting.
        Use this to skip empty or whitespace-only segments.
        """
        cleaned = self.format(text)
        return bool(cleaned and any(c.isalpha() for c in cleaned))