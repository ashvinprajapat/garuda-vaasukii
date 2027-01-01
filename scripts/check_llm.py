"""
Safe live health checker for GARUDA's configured free LLM providers.
Tests Groq, Gemini, and OpenRouter (:free) individually without printing ANY secret values.

Usage:
    python scripts/check_llm.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.services.llm_service import (  # noqa: E402
    _call_gemini,
    _call_openai_compatible,
    _provider_catalog,
)


def main() -> int:
    catalog = [p for p in _provider_catalog() if p["id"] in ("groq", "gemini", "openrouter")]
    prompt = 'Reply with the single word READY.'
    system = "You are a health check responder. Reply with READY only."

    print("GARUDA LLM Provider Check (secrets are NEVER printed)")
    print("-" * 72)
    any_ok = False
    for p in catalog:
        pid = p["id"]
        model = p["model"]
        if not p["configured"]:
            reason = p.get("blocked_reason") or "API key not set in .env"
            print(f"{pid:<12} | {model:<26} | SKIPPED | {reason}")
            continue

        t0 = time.perf_counter()
        if p["type"] == "gemini":
            res = _call_gemini(p, prompt, system, 0.0, 256, False, 20)
        else:
            res = _call_openai_compatible(p, prompt, system, 0.0, 256, False, 20)
        ms = round((time.perf_counter() - t0) * 1000)

        if res.ok and res.text:
            any_ok = True
            reply = res.text.replace("\n", " ")[:32]
            print(f"{pid:<12} | {model:<26} | OK      | {ms}ms | reply='{reply}'")
        else:
            err = (res.error or "unknown error")[:120]
            print(f"{pid:<12} | {model:<26} | FAILED  | {ms}ms | {err}")

    print("-" * 72)
    if any_ok:
        print("Result: At least one free LLM provider is live and working.")
        return 0
    print("Result: No provider responded OK yet (running in honest Heuristic Mode).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
