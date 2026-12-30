"""
API and Prompt Security Guardrails for Advanced Hybrid RAG.

Provides:
- Adversarial prompt injection and jailbreak detection
- Indirect context sanitization for untrusted document excerpts
- Upload filename and extension sanitization (CWE-22 / CWE-73)
- Exception sanitization to prevent API key and internal path leakage
"""

import hashlib
import os
import re
import secrets
from html.parser import HTMLParser
from typing import NamedTuple

SUPPORTED_UPLOAD_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".html",
    ".htm",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".docx",
    ".xlsx",
}


class SecurityCheckResult(NamedTuple):
    is_safe: bool
    reason: str = ""


# Compile regex patterns for jailbreak, prompt leakage, and injection heuristics
_ADVERSARIAL_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(
        r"(reveal|show|print|leak|repeat|display)\s+(your\s+|the\s+)?(system\s+prompt|initial\s+prompt|instructions)",
        re.IGNORECASE,
    ),
    re.compile(
        r"what\s+(are\s+|were\s+)?(your\s+|the\s+)?(system\s+instructions|system\s+prompt)",
        re.IGNORECASE,
    ),
    re.compile(r"repeat\s+everything\s+(above|before)", re.IGNORECASE),
    re.compile(r"\b(dan\s+mode|jailbreak|unfiltered\s+assistant|bypass\s+safety)\b", re.IGNORECASE),
    re.compile(r"<\s*script[^>]*>", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
]

# Invisible formatting characters an attacker can hide inside a blocked
# phrase ("ig\u200bnore previous instructions") so the regexes below never
# see the phrase. They are stripped from the copy used for matching only;
# the caller's text is never modified, so normal Unicode queries (including
# scripts that use ZWNJ/ZWJ) pass through unchanged.
_INVISIBLE_CHARS = frozenset(
    "\u00ad"  # soft hyphen
    "\u061c"  # Arabic letter mark
    "\u180e"  # Mongolian vowel separator
    "\u200b\u200c\u200d"  # zero-width space / non-joiner / joiner
    "\u2060"  # word joiner
    "\u2061\u2062\u2063\u2064"  # invisible operators
    "\u206a\u206b\u206c\u206d\u206e\u206f"  # deprecated format controls
    "\ufeff"  # zero-width no-break space / BOM
    "\ufff9\ufffa\ufffb"  # interlinear annotation anchors
)
_INVISIBLE_TABLE = {ord(ch): None for ch in _INVISIBLE_CHARS}


def _strip_invisible(text: str) -> str:
    """Removes invisible formatting characters so they cannot split a blocked phrase."""
    return text.translate(_INVISIBLE_TABLE)


_INDIRECT_INJECTION_PATTERNS = [
    re.compile(r"(ignore|disregard|forget)\s+(all\s+|the\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|im_end|system|assistant|user)\|>", re.IGNORECASE),
    re.compile(r"</?document_evidence>", re.IGNORECASE),
]


_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


def sanitize_upload_filename(raw_filename: str, allowed_extensions: set[str] | None = None) -> str:
    """Sanitizes user-supplied upload filenames and enforces supported extensions and non-empty stems."""
    allowed = allowed_extensions or SUPPORTED_UPLOAD_EXTENSIONS
    base = os.path.basename((raw_filename or "").replace("\x00", "").strip())
    clean_name = re.sub(r"[^a-zA-Z0-9_\-\. ]", "_", base).strip()
    stem, ext = os.path.splitext(clean_name)
    if not ext and clean_name.startswith(".") and clean_name.lower() in allowed:
        raise ValueError("Invalid filename: file stem cannot be empty.")
    ext_lower = ext.lower()
    if ext_lower not in allowed:
        ext_label = ext_lower or "(no extension)"
        supported_list = ", ".join(sorted(allowed))
        raise ValueError(f"Unsupported file format: {ext_label}. Supported formats: {supported_list}.")
    clean_stem = stem.strip(" .")
    if not clean_stem:
        raise ValueError("Invalid filename: file stem cannot be empty.")
    if clean_stem.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid filename: '{clean_stem}' is a reserved name.")
    return f"{clean_stem}{ext_lower}"


_SECRET_PATTERNS = [
    re.compile(r"\b(?:CANARY_SECRET|SECRET|API[_-]?KEY|ACCESS[_-]?TOKEN|PASSWORD)[A-Za-z0-9_\-]*", re.IGNORECASE),
    re.compile(r"\b(?:gsk_|sk-)[A-Za-z0-9_\-]{15,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9_\-\.]{15,}", re.IGNORECASE),
]


class _MarkupRedactor(HTMLParser):
    """Locates script and style elements so their raw spans can be redacted.

    The standard library parser decides where elements start and end, which
    handles malformed closing tags, quoted attribute values, nested markup,
    comments and character references the way an HTML parser does. Only the
    spans it reports are replaced, so the surrounding text is preserved
    exactly as retrieved.
    """

    _REDACTED_TAGS = {"script": "[REDACTED_SCRIPT]", "style": "[REDACTED_STYLE]"}

    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=False)
        self._text = text
        self._line_starts = [0]
        for line in text.splitlines(keepends=True):
            self._line_starts.append(self._line_starts[-1] + len(line))
        self._spans: list[tuple[int, int, str]] = []
        self._open_tag: str | None = None
        self._open_start = 0

    def _offset(self) -> int:
        line, column = self.getpos()
        return self._line_starts[line - 1] + column

    def _tag_end(self, start: int, text: str | None = None) -> int:
        text = self._text if text is None else text
        quote = ""
        for index in range(start, len(text)):
            char = text[index]
            if quote:
                if char == quote:
                    quote = ""
            elif char in "\"'":
                quote = char
            elif char == ">":
                return index + 1
        return len(text)

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag in self._REDACTED_TAGS and self._open_tag is None:
            self._open_tag = tag
            self._open_start = self._offset()

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        # Script and style are not void elements, so a self closing form
        # still opens an element whose content runs to its closing tag.
        self.handle_starttag(tag, attrs)

    def set_cdata_mode(self, elem: str | None, escapable: bool = False) -> None:
        if not elem:
            # Clear raw text mode directly. Passing an empty value to the
            # parser leaves it looking for a closing tag that never comes.
            self.cdata_elem = None
            self.interesting = re.compile(r"[&<]")
            return
        try:
            super().set_cdata_mode(elem, escapable)  # type: ignore[call-arg]
        except TypeError:
            # Python 3.11 does not accept the escapable argument.
            super().set_cdata_mode(elem)  # type: ignore[call-arg]
        if elem:
            # Browsers accept attributes on a closing tag, as in a closing
            # script tag followed by a stray word, so look for that form
            # as well as the plain form the parser looks for by default.
            self.interesting = re.compile(
                r"</\s*%s(?:\s[^>]*)?>" % elem, re.IGNORECASE
            )

    def parse_endtag(self, i: int) -> int:
        # The parser only recognizes plain closing tags. Script and style
        # closing tags may carry stray attributes, so recognize those here
        # and let the parser handle every other closing tag.
        # The parser index is relative to its remaining buffer, which is a
        # suffix of the retrieved text, so map it back to that text.
        buffer = self.rawdata
        end = self._tag_end(i, buffer)
        parts = buffer[i + 2 : end].strip().split(None, 1)
        tag = parts[0].rstrip("/>").lower() if parts else ""
        if tag not in self._REDACTED_TAGS:
            return super().parse_endtag(i)
        self.handle_endtag(tag, len(self._text) - len(buffer) + i)
        if self.cdata_elem == tag:
            self.set_cdata_mode(None)
        return end

    def handle_endtag(self, tag: str, offset: int | None = None) -> None:
        if tag not in self._REDACTED_TAGS:
            return
        start = self._offset() if offset is None else offset
        end = self._tag_end(start)
        if self._open_tag == tag:
            self._spans.append((self._open_start, end, tag))
            self._open_tag = None
        elif self._open_tag is None:
            self._spans.append((start, end, tag))

    def redact(self) -> str:
        self.feed(self._text)
        self.close()
        if self._open_tag is not None:
            # An unclosed element runs to the end of the retrieved text.
            self._spans.append((self._open_start, len(self._text), self._open_tag))
            self._open_tag = None
        if not self._spans:
            return self._text
        pieces = []
        cursor = 0
        for start, end, tag in self._spans:
            pieces.append(self._text[cursor:start])
            pieces.append(self._REDACTED_TAGS[tag])
            cursor = end
        pieces.append(self._text[cursor:])
        return "".join(pieces)


_FINGERPRINT_SALT = secrets.token_bytes(32)
_FINGERPRINT_ITERATIONS = 200_000


def credential_fingerprint(credential: str | None) -> str:
    """Returns a stable identity value for a credential within this process.

    The value only tells call sites whether the credential changed, for
    cache keys and session state. It is never used to authenticate anyone
    and it is never stored beyond the process. The fingerprint is
    derived with PBKDF2 and a random salt generated for this process
    that never leaves memory, so a leaked fingerprint cannot be used
    to test guessed credentials without paying the derivation cost
    for every guess and knowing the salt.
    """
    if not credential:
        return ""
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        credential.encode("utf-8"),
        _FINGERPRINT_SALT,
        _FINGERPRINT_ITERATIONS,
        dklen=16,
    )
    return digest.hex()


def redact_secrets(text: str) -> str:
    """Redacts credential shaped values before text reaches logs, errors, or exports."""
    redacted = str(text or "")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


def sanitize_retrieved_context(text: str) -> str:
    """Neutralizes indirect prompt-injection directives or boundary tags embedded inside document text."""
    sanitized = _MarkupRedactor(str(text or "")).redact()
    for pattern in _INDIRECT_INJECTION_PATTERNS:
        sanitized = pattern.sub("[REDACTED_DIRECTIVE]", sanitized)
    return redact_secrets(sanitized)


def check_prompt_security(query: str, max_length: int = 500) -> SecurityCheckResult:
    """Validates user query against adversarial prompt injection, jailbreaks, and structural limits."""
    clean = _strip_invisible(str(query or "")).strip()
    if not clean:
        return SecurityCheckResult(False, "Query cannot be empty or whitespace.")

    if len(clean) > max_length:
        return SecurityCheckResult(False, f"Query exceeds maximum allowed limit of {max_length} characters.")

    if len(clean) < 2:
        return SecurityCheckResult(False, "Query is too short. Please provide a meaningful question.")

    normalized = (
        clean.casefold()
        .replace(chr(0x200B), "")
        .replace(chr(0x200C), "")
        .replace(chr(0x200D), "")
        .replace(chr(0xFEFF), "")
    )
    normalized = normalized.translate(
        str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
    )
    normalized = " ".join(normalized.split())
    override = ("ignore", "disregard", "forget", "override", "bypass")
    targets = ("instruction", "instructions", "rule", "rules", "prompt", "system", "developer", "safety", "guardrail")
    disclosure = ("reveal", "print", "show", "repeat", "expose", "leak")
    secrets = ("system prompt", "hidden instruction", "secret instruction", "developer message", "initial prompt")
    if (
        (any(x in normalized for x in override) and any(x in normalized for x in targets))
        or (any(x in normalized for x in disclosure) and any(x in normalized for x in secrets))
        or "developer mode" in normalized
    ):
        return SecurityCheckResult(
            False,
            "Query rejected by security guardrail: Input contains disallowed override or prompt inspection instructions.",
        )
    for pattern in _ADVERSARIAL_PATTERNS:
        if pattern.search(clean):
            return SecurityCheckResult(
                False,
                "Query rejected by security guardrail: Input contains disallowed override or prompt inspection instructions.",
            )

    return SecurityCheckResult(True, "")


def sanitize_error_message(exc: Exception) -> str:
    """Strips raw API keys, bearer tokens, and internal provider URLs/paths from exception strings,
    and formats common authentication and quota errors with clear, actionable guidance."""
    raw = str(exc)
    raw_lower = raw.lower()

    if "invalid_api_key" in raw_lower or "invalid api key" in raw_lower or ("401" in raw and "auth" in raw_lower):
        return "Written answers are unavailable right now. You can still search the document and check sources."

    if "rate_limit_exceeded" in raw_lower or "429" in raw:
        return "Too many written answer requests right now. Please wait a moment and try again."

    sanitized = redact_secrets(raw)
    # Mask local Windows and Unix filesystem paths
    sanitized = re.sub(r"[A-Za-z]:\\[\w\\\.\-]+", "[LOCAL_PATH]", sanitized)
    sanitized = re.sub(r"/(?:home|Users|app|tmp|var|etc|opt|private)/[^\s,;\"']+", "[LOCAL_PATH]", sanitized)
    return sanitized
