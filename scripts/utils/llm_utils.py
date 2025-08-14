# scripts/utils/llm_utils.py
import time

import requests

from .. import config
from .utils import get_logger

logger = get_logger(__name__)


# def llama3_call(prompt: str, system: str) -> str:
#     """Performs a call to the Ollama API and returns the response."""
#     try:
#         res = requests.post(
#             config.OLLAMA_URL,
#             json={
#                 "model": config.LLM_MODEL,
#                 "prompt": prompt,
#                 "system": system,
#                 "stream": False,
#             },
#             timeout=180,  # Increased timeout for complex generation
#         )
#         res.raise_for_status()
#         return res.json().get("response", "").strip()
#     except requests.exceptions.RequestException as e:
#         logger.error(f"LLM call failed: {e}", exc_info=True)
#         return "[LLM Error: Could not connect to the language model.]"

# def llama3_call(prompt: str, system: str) -> str:
#     for attempt in range(3):
#         try:
#             res = requests.post(
#                 config.OLLAMA_URL,
#                 json={"model": config.LLM_MODEL, "prompt": prompt, "system": system, "stream": False},
#                 timeout=180,
#             )
#             res.raise_for_status()
#             return res.json().get("response", "").strip()
#         except requests.exceptions.RequestException as e:
#             logger.error(f"LLM call failed (attempt {attempt+1}/3): {e}", exc_info=True)
#             if attempt < 2:
#                 time.sleep(1.5 * (attempt + 1))
#             else:
#                 return "[LLM Error: Could not connect to the language model.]"


def ensure_llm_up() -> None:
    """
    Quick check that Ollama is reachable before long work begins.
    Raises RuntimeError with a friendly message if not reachable.
    """
    base = config.OLLAMA_URL
    # Derive a light endpoint (works for modern Ollama): /api/tags
    tags_url = base.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        res = requests.get(tags_url, timeout=5)
        res.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Ollama is not reachable at {tags_url}. " f"Start it with 'ollama serve' in another terminal."
        ) from e


def llama3_call(prompt: str, system: str) -> str:
    """Robust Ollama call with config-driven timeout/retries + backoff."""
    retries = int(getattr(config, "LLM_MAX_RETRIES", 3))
    timeout = int(getattr(config, "LLM_TIMEOUT_SECONDS", 180))
    backoff = float(getattr(config, "LLM_RETRY_BACKOFF_S", 1.5))

    for attempt in range(retries):
        try:
            res = requests.post(
                config.OLLAMA_URL,
                json={"model": config.LLM_MODEL, "prompt": prompt, "system": system, "stream": False},
                timeout=timeout,
            )
            res.raise_for_status()
            return res.json().get("response", "").strip()
        except requests.exceptions.RequestException as e:
            logger.error(f"LLM call failed (attempt {attempt+1}/{retries}): {e}", exc_info=True)
            if attempt < (retries - 1):
                time.sleep(backoff * (attempt + 1))
            else:
                return "[LLM Error: Could not connect to the language model.]"
