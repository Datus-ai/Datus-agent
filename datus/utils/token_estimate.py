# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""The one local token estimate, shared by context budgets and result previews.

It is the same for every model and leans high. Usage reported by the model
always takes precedence where it is available.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, List

from pydantic import BaseModel

from datus.utils.image_content import is_image_block

#: Letters and whitespace pack several characters into a token. Digits, symbols
#: and CJK characters are counted one by one.
CHARS_PER_TOKEN = 3
#: Fixed allowance for one image or file, whatever its encoded size.
MEDIA_TOKENS = 4096

# Chinese, Japanese and Korean scripts with their punctuation and full-width forms.
_CJK = (
    "\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef\U00020000-\U0003ffff"
)
_LETTERS_AND_SPACE = re.compile(rf"[^\W\d_{_CJK}]+|\s+")
#: Encrypted payloads carried by model reasoning, opaque to the token count.
_ENCRYPTED_REASONING = {"reasoning": "encrypted_content", "thinking": "signature", "redacted_thinking": "data"}


def _is_file_block(block: dict) -> bool:
    kind = block.get("type")
    source = block.get("source")
    return (
        kind == "input_file"
        or (kind == "file" and "file" in block)
        or (kind == "document" and isinstance(source, dict) and source.get("type") != "text")
    )


def _text_view(value: Any, media: List[dict]) -> Any:
    """Move media blocks to ``media`` and drop encrypted reasoning.

    Only message envelopes are walked. Tool schemas, tool arguments and
    structured results are business data and stay text.
    """
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_text_view(item, media) for item in value]
    if not isinstance(value, dict):
        return value
    if is_image_block(value) or _is_file_block(value):
        media.append(value)
        return {key: value[key] for key in ("filename", "title") if key in value}
    kind = value.get("type")
    encrypted = _ENCRYPTED_REASONING.get(kind) if isinstance(kind, str) else None
    return {
        key: _text_view(item, media)
        if key in ("messages", "input", "content", "output") and isinstance(item, (list, tuple))
        else item
        for key, item in value.items()
        if key != encrypted
    }


def estimate_tokens(value: Any) -> int:
    """Estimate the tokens of a text, a list of messages or a whole request."""
    media: List[dict] = []
    text = value
    if not isinstance(value, str):
        text = json.dumps(_text_view(value, media), ensure_ascii=False, separators=(",", ":"), default=str)
    single = len(_LETTERS_AND_SPACE.sub("", text))
    return math.ceil(single + (len(text) - single) / CHARS_PER_TOKEN) + MEDIA_TOKENS * len(media)
