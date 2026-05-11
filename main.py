"""
Lighthouse Brain — Autonomous API Procurement Agent.

Imports the Agent Money SDK from the sibling repo:
  <parent-of-this-folder>/agent-money-os/src/
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import google.generativeai as genai

# --- SDK path: sibling `agent-money-os/src` (contains package `sdk`) ---
_BRAIN_DIR = Path(__file__).resolve().parent
_SDK_SRC = _BRAIN_DIR.parent / "agent-money-os" / "src"
if _SDK_SRC.is_dir() and str(_SDK_SRC) not in sys.path:
    sys.path.insert(0, str(_SDK_SRC))

try:
    from sdk.client import AgentMoneyClient
except ImportError as e:  # pragma: no cover - clearer failure at clone time
    raise ImportError(
        f"Could not import AgentMoneyClient. Expected SDK at {_SDK_SRC}. "
        "Clone agent-money-os next to this repo or adjust _SDK_SRC in main.py."
    ) from e

logger = logging.getLogger("lighthouse_brain")

# Environment variable holding the agent Ed25519 (or platform) private key for X-Agent-Signature.
_AGENT_PRIVATE_KEY_ENV = "AGENT_MONEY_PRIVATE_KEY"
_GEMINI_KEY_ENV = "GOOGLE_API_KEY"


def _bootstrap_logging() -> None:
    if not logging.root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )


def _truthy(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str) and value.lower() in ("true", "1", "yes"):
        return True
    return False


def _governance_authorized(payload: Mapping[str, Any]) -> bool:
    return _truthy(payload.get("authorized"))


def _requires_hitl(payload: Mapping[str, Any]) -> bool:
    if payload.get("requires_human_approval") is True:
        return True
    status = str(payload.get("status") or "").lower()
    return status == "requires_human_approval"


def _deny_reason(payload: Mapping[str, Any]) -> str | None:
    for key in ("deny_reason", "denial_reason", "reason"):
        v = payload.get(key)
        if v:
            return str(v)
    return None


def _route_model_and_budget(task_name: str) -> tuple[str, float, str]:
    """
    Returns (gemini_model_id, budget_usd, justification).
    """
    t = task_name.lower()
    if "summarize" in t:
        return (
            "gemini-1.5-flash",
            0.05,
            "Task name indicates summarization; flash is sufficient and lowest cost.",
        )
    if "analysis" in t:
        return (
            "gemini-1.5-pro",
            0.50,
            "Task name indicates deeper analysis; pro improves reasoning quality vs flash.",
        )
    return (
        "gemini-1.5-flash",
        0.05,
        "Default route: no strong complexity signal; flash keeps spend minimal.",
    )


def _instantiate_client(private_key: str) -> AgentMoneyClient:
    """Construct AgentMoneyClient using only parameters the installed SDK accepts."""
    base_url = os.environ.get("AGENT_MONEY_BASE_URL") or os.environ.get(
        "AGENT_MONEY_API_URL"
    )
    sig = inspect.signature(AgentMoneyClient.__init__)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    for name, p in params.items():
        if name == "self":
            continue
        if name in ("private_key", "agent_private_key", "signing_key", "secret_key"):
            kwargs[name] = private_key
        elif name in ("base_url", "api_url", "host", "governance_url"):
            if base_url:
                kwargs[name] = base_url
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw:
        kwargs.setdefault("private_key", private_key)
        if base_url:
            kwargs.setdefault("base_url", base_url)
    if not kwargs:
        kwargs["private_key"] = private_key
        if base_url and "base_url" in params:
            kwargs["base_url"] = base_url
    return AgentMoneyClient(**kwargs)  # type: ignore[misc]


def _build_reasoning_trace(
    model: str, budget: float, justification: str
) -> dict[str, str]:
    return {
        "Model selected": model,
        "Estimated cost": f"Up to USD {budget:.2f} (budget cap for this call)",
        "Justification for model choice": justification,
    }


def _call_spend(
    client: AgentMoneyClient,
    *,
    task_name: str,
    budget: float,
    reasoning_trace: dict[str, str],
) -> dict[str, Any]:
    """
    Invoke client.spend with a shape compatible with common SDK variants.
    """
    spend_fn = getattr(client, "spend", None)
    if spend_fn is None:
        raise RuntimeError("AgentMoneyClient has no spend() method")

    # Try keyword-rich call first, then minimal (amount + reasoning_trace only).
    for kwargs in (
        {
            "amount": budget,
            "task_name": task_name,
            "reasoning_trace": reasoning_trace,
        },
        {
            "amount": budget,
            "reasoning_trace": reasoning_trace,
        },
    ):
        try:
            out = spend_fn(**kwargs)
            break
        except TypeError:
            continue
    else:
        out = spend_fn(budget, reasoning_trace)

    if not isinstance(out, Mapping):
        raise TypeError(f"spend() must return a mapping, got {type(out)}")
    return dict(out)


def _call_poll_approval(client: AgentMoneyClient, spend_payload: Mapping[str, Any]) -> dict[str, Any]:
    poll = getattr(client, "poll_approval", None)
    if poll is None:
        raise RuntimeError("AgentMoneyClient has no poll_approval() method")

    # Common id field names across APIs
    id_candidates: dict[str, Any] = {}
    for key in (
        "approval_request_id",
        "request_id",
        "spend_id",
        "id",
        "transaction_id",
    ):
        if key in spend_payload and spend_payload[key] is not None:
            id_candidates[key] = spend_payload[key]

    attempts: list[dict[str, Any] | tuple[Any, ...]] = [
        {"spend_response": spend_payload},
        {"payload": spend_payload},
        dict(spend_payload),
        {**id_candidates},
        (spend_payload,),
    ]
    last_err: TypeError | None = None
    for args in attempts:
        try:
            if isinstance(args, tuple):
                out = poll(*args)
            else:
                out = poll(**args)
            if not isinstance(out, Mapping):
                raise TypeError(f"poll_approval() must return a mapping, got {type(out)}")
            return dict(out)
        except TypeError as e:
            last_err = e
            continue
    raise TypeError(
        "poll_approval() signature mismatch; pass the id your SDK expects. "
        f"Last error: {last_err}"
    )


def _execute_gemini(model: str, prompt: str) -> str:
    api_key = os.environ.get(_GEMINI_KEY_ENV) or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"Set {_GEMINI_KEY_ENV} or GEMINI_API_KEY for google-generativeai."
        )
    genai.configure(api_key=api_key)
    gm = genai.GenerativeModel(model)
    resp = gm.generate_content(prompt)
    text = getattr(resp, "text", None)
    if text:
        return text
    # Fallback when response is blocked or has no simple .text
    return str(resp)


def route_and_execute(task_name: str, prompt: str) -> str | None:
    """
    Route to a cost-appropriate Gemini model, obtain Governance authorization,
    then run the LLM call. Never calls Gemini without prior authorized spend.
    """
    _bootstrap_logging()

    pk = os.environ.get(_AGENT_PRIVATE_KEY_ENV)
    if not pk:
        raise RuntimeError(
            f"Missing {_AGENT_PRIVATE_KEY_ENV}: AgentMoneyClient must be initialized "
            "with the agent private key to sign requests (X-Agent-Signature)."
        )

    client = _instantiate_client(pk)

    model, budget, justification = _route_model_and_budget(task_name)
    reasoning_trace = _build_reasoning_trace(model, budget, justification)

    spend_payload = _call_spend(
        client,
        task_name=task_name,
        budget=budget,
        reasoning_trace=reasoning_trace,
    )

    if _governance_authorized(spend_payload):
        logger.info("Governance OS authorized spend; proceeding to Gemini.")
    elif _requires_hitl(spend_payload):
        logger.info("Spend requires human approval; polling Telegram HITL.")
        spend_payload = _call_poll_approval(client, spend_payload)
        if not _governance_authorized(spend_payload):
            reason = _deny_reason(spend_payload) or "No deny_reason provided."
            logger.warning("Governance denied or did not authorize after poll: %s", reason)
            return None
        logger.info("Human approval received; proceeding to Gemini.")
    else:
        reason = _deny_reason(spend_payload) or "Spend not authorized."
        logger.warning("Governance denied spend: %s", reason)
        return None

    if not _governance_authorized(spend_payload):
        logger.error("Invariant violated: LLM blocked (not authorized).")
        return None

    return _execute_gemini(model, prompt)


if __name__ == "__main__":
    _bootstrap_logging()
    out = route_and_execute(
        task_name=os.environ.get("LIGHTHOUSE_TASK_NAME", "summarize"),
        prompt=os.environ.get("LIGHTHOUSE_PROMPT", "Summarize: agent governance is good."),
    )
    if out is not None:
        print(out)
