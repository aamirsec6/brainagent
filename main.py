"""
Lighthouse Brain — governance-gated Gemini routing.
SDK discovery: see _register_sdk_path() (governance-os sibling, Desktop/agent-money, or env).
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path

_BRAIN_DIR = Path(__file__).resolve().parent


def _sdk_roots_to_try() -> list[Path]:
    """Ordered search roots that should contain a `sdk` package (local or cloud)."""
    roots: list[Path] = []
    for key in ("GOVERNANCE_OS_SRC", "AGENT_MONEY_SRC"):
        env = os.environ.get(key, "").strip()
        if env:
            roots.append(Path(env).expanduser().resolve())

    # Common clone layout: ~/Desktop/agent-money/agent-money/src/sdk/...
    desktop_am = Path.home() / "Desktop" / "agent-money"
    roots.append((desktop_am / "agent-money" / "src").resolve())
    roots.append((desktop_am / "src").resolve())
    roots.append(desktop_am.resolve())

    here = _BRAIN_DIR.resolve()
    # Typical Mac layout: .../brainagent/main.py next to .../governance-os/
    for base in [here.parent, *list(here.parents)[:8]]:
        roots.append((base / "governance-os" / "src").resolve())
        roots.append((base / "governance-os").resolve())
        roots.append((base / "agent-money-os" / "src").resolve())  # legacy sibling name

    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        if r in seen:
            continue
        seen.add(r)
        out.append(r)
    return out


def _register_sdk_path() -> Path:
    """
    Insert the directory that contains `sdk` onto sys.path.
    Override with absolute path: export GOVERNANCE_OS_SRC=/path/to/.../src
    """
    for root in _sdk_roots_to_try():
        if root.is_dir() and (root / "sdk").is_dir():
            s = str(root)
            if s not in sys.path:
                sys.path.insert(0, s)
            return root
    hint = (
        "Expected a directory that contains `sdk/` (e.g. …/agent-money/src).\n"
        "Try: clone next to brainagent, use ~/Desktop/agent-money/agent-money/src,\n"
        "or set GOVERNANCE_OS_SRC or AGENT_MONEY_SRC to that folder."
    )
    raise RuntimeError(
        "Governance SDK not found (no directory with `sdk/` among tried paths). " + hint
    )


_register_sdk_path()

from sdk.client import AgentMoneyAuthError, AgentMoneyClient  # type: ignore[import-not-found]

logger = logging.getLogger("lighthouse_brain")


def _private_key_pem_from_env() -> str | None:
    """
    PEM text from env, or first existing file among:
    AGENT_MONEY_PRIVATE_KEY_PATH → brainagent/agent_private_key.pem → ~/Desktop/agent_private_key.pem
    """
    raw = os.getenv("AGENT_MONEY_PRIVATE_KEY", "").strip()
    if raw:
        return raw
    candidates: list[Path] = []
    env_path = os.getenv("AGENT_MONEY_PRIVATE_KEY_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(_BRAIN_DIR / "agent_private_key.pem")
    candidates.append(Path.home() / "Desktop" / "agent_private_key.pem")
    for p in candidates:
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return None


def _client_from_env() -> AgentMoneyClient:
    agent_id = os.getenv("AGENT_ID", "").strip()
    api_key = (
        os.getenv("AGENT_API_KEY", "").strip()
        or os.getenv("AGENT_MONEY_API_KEY", "").strip()
    )
    if not agent_id or not api_key:
        raise RuntimeError(
            "Set AGENT_ID and AGENT_API_KEY (or AGENT_MONEY_API_KEY): "
            "plaintext key from agent creation, sent as X-Agent-Api-Key."
        )
    base = os.getenv("AGENT_MONEY_BASE_URL", "").strip()
    private_key_pem = _private_key_pem_from_env()
    kwargs: dict[str, str] = {"api_key": api_key, "agent_id": agent_id}
    if base:
        kwargs["base_url"] = base
    if private_key_pem:
        kwargs["private_key_pem"] = private_key_pem
    client = AgentMoneyClient(**kwargs)
    if not private_key_pem:
        logger.warning(
            "No private key PEM found (env AGENT_MONEY_PRIVATE_KEY, AGENT_MONEY_PRIVATE_KEY_PATH, "
            "%s, or ~/Desktop/agent_private_key.pem). Spend requests will be denied for missing/invalid signature.",
            _BRAIN_DIR / "agent_private_key.pem",
        )
    else:
        logger.info("Loaded Ed25519 signing key for X-Agent-Signature.")
    return client


def _reasoning_trace(model_name: str, budget: float, justification: str) -> dict[str, str]:
    return {
        "Model selected": model_name,
        "Estimated cost": f"Up to USD {budget:.2f} (budget cap for this call)",
        "Justification for model choice": justification,
    }


def _execute_gemini(model_name: str, prompt: str) -> str:
    # google.generativeai is deprecated; suppress that FutureWarning until migration to google.genai.
    warnings.filterwarnings(
        "ignore",
        message=r".*google\.generativeai.*",
        category=FutureWarning,
    )
    import google.generativeai as genai
    from google.api_core import exceptions as google_exceptions

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY for Gemini.")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)
    try:
        resp = model.generate_content(prompt)
    except google_exceptions.NotFound as exc:
        raise RuntimeError(
            f"Gemini model {model_name!r} is not available for generateContent with your API key. "
            "Set GEMINI_MODEL_FLASH / GEMINI_MODEL_PRO to a model your project supports "
            "(see https://ai.google.dev/gemini-api/docs/models )."
        ) from exc
    return getattr(resp, "text", None) or str(resp)


def route_and_execute(task_name: str, prompt: str) -> str | None:
    """Route model/budget, spend (signed) via Governance OS, then call Gemini if authorized."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    client = _client_from_env()

    # Gemini 1.5 IDs are often retired on the consumer API; defaults follow current docs.
    flash_model = os.getenv("GEMINI_MODEL_FLASH", "gemini-2.0-flash").strip()
    pro_model = os.getenv("GEMINI_MODEL_PRO", "gemini-2.5-pro").strip()

    if "summarize" in task_name.lower():
        model_name = flash_model
        budget = 0.05
        justification = "Summarization: flash-tier model for speed and cost."
    elif "analysis" in task_name.lower():
        model_name = pro_model
        budget = 0.50
        justification = "Analysis: pro-tier model for stronger reasoning."
    else:
        model_name = pro_model
        budget = 0.50
        justification = "Default: pro-tier model for general tasks."

    trace = _reasoning_trace(model_name, budget, justification)
    logger.info("Authorizing spend for %s...", model_name)

    # SDK expects reasoning_trace as a list; it normalizes to JSON-safe steps for the audit ledger.
    try:
        auth = client.spend(
            task_id=task_name,
            vendor="GOOGLE_GEMINI",
            amount=budget,
            reasoning_trace=[trace],
        )
    except AgentMoneyAuthError as exc:
        logger.error(
            "%s — Governance rejected credentials. "
            "Use the exact api_key string issued for this AGENT_ID when the agent was created "
            "(typically prefixed with amk_). If you rotated keys or recreated the agent, "
            "copy the new pair from your Agent Money dashboard or create-agent API response; "
            "AGENT_ID and AGENT_API_KEY must belong to the same agent row in production.",
            exc,
        )
        return None

    may_call_llm = False
    if auth.authorized:
        may_call_llm = True
        logger.info("Governance OS authorized spend; proceeding to Gemini.")
    elif auth.requires_human_approval:
        token = (auth.approval_token or "").strip()
        if not token:
            logger.error(
                "HITL required but no approval_token in response; cannot poll. raw=%s",
                getattr(auth, "raw", None),
            )
            return None
        logger.info("Awaiting human approval (Telegram HITL)...")
        try:
            approved = client.poll_approval(token)
        except AgentMoneyAuthError as exc:
            logger.error("%s — cannot poll approval with current credentials.", exc)
            return None
        if approved:
            may_call_llm = True
            logger.info("Human approval received; proceeding to Gemini.")
        else:
            logger.warning(
                "Denied or failed after HITL (initial deny_reason=%r).",
                auth.deny_reason,
            )
            return None
    else:
        reason = auth.deny_reason or "no deny_reason"
        logger.warning("Denied by Governance OS: %s", reason)
        if "INVALID_AGENT_SIGNATURE" in str(reason).upper():
            logger.warning(
                "KYA fix: the private key must match the public key stored for agent_id=%s. "
                "Re-register with: POST .../agents/<id>/register-identity using agent_public_key.pem "
                "(same pair as agent_private_key.pem next to main.py).",
                client.agent_id,
            )
        return None

    if not may_call_llm:
        logger.error("Blocked: would not call Gemini without Governance authorization.")
        return None

    return _execute_gemini(model_name, prompt)


if __name__ == "__main__":
    print("Lighthouse Brain Online")
    result = route_and_execute(
        os.getenv("LIGHTHOUSE_TASK_NAME", "summarize"),
        os.getenv("LIGHTHOUSE_PROMPT", "Summarize: governance gates spend before LLM calls."),
    )
    if result is not None:
        print(result)
