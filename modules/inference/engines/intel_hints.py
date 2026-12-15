"""Name hints for INTEL-WHISPER (prototype, off unless INTEL_HOTWORDS_FILE is set).

A names file (one name per line, at most MAX_NAMES used) is joined into GenAI ``hotwords``,
which reach every 30 s window, unlike ``initial_prompt`` (first window only). For measuring
whether character names spelled out up front fix their spelling; see the name-hints proposal.
"""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

MAX_NAMES = 15


def names(path: str) -> list[str]:
    """The first MAX_NAMES non-empty lines of ``path``, or none when it can't be read."""
    try:
        with open(path, encoding="utf-8") as handle:
            lines = [line.strip() for line in handle]
    except OSError as error:
        logger.warning("[Intel] Name hints file %s unreadable: %s", path, error)
        return []
    return [line for line in lines if line][:MAX_NAMES]


def apply(gen_config: Any) -> None:
    """Set ``gen_config.hotwords`` from INTEL_HOTWORDS_FILE, when set and readable."""
    path = os.environ.get("INTEL_HOTWORDS_FILE", "").strip()
    hints = names(path) if path else []
    if hints:
        gen_config.hotwords = ", ".join(hints)
        logger.info("[Intel] Name hints as hotwords: %d names.", len(hints))
