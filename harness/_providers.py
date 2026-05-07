# harness/_providers.py -- model provider adapters, Apache-2.0
from __future__ import annotations

import hashlib
from typing import Any


class ModelResponse:
    __slots__ = ("text", "snapshot_id", "raw")

    def __init__(self, text: str, snapshot_id: str | None, raw: dict):
        self.text = text
        self.snapshot_id = snapshot_id
        self.raw = raw


def call_model(
    provider: str,
    model_id: str,
    messages: list[dict],
    seed: int | None,
    sampling_params: dict,
) -> ModelResponse:
    if provider == "anthropic":
        return _call_anthropic(model_id, messages, seed, sampling_params)
    if provider == "openai":
        return _call_openai(model_id, messages, seed, sampling_params)
    if provider == "local":
        return _call_local(model_id, messages, seed, sampling_params)
    raise ValueError(f"Unknown provider: {provider!r}. Supported: anthropic, openai, local")


def _call_anthropic(model_id, messages, seed, sampling_params):
    try:
        import anthropic
    except ImportError:
        raise ImportError("anthropic package required for provider=anthropic: pip install anthropic")

    client = anthropic.Anthropic()
    system = None
    user_messages = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            user_messages.append(m)

    kwargs: dict[str, Any] = {
        "model": model_id,
        "max_tokens": sampling_params.get("maxTokens", 1024),
        "messages": user_messages,
        "temperature": sampling_params.get("temperature", 1.0),
    }
    if system:
        kwargs["system"] = system
    if "topP" in sampling_params:
        kwargs["top_p"] = sampling_params["topP"]

    resp = client.messages.create(**kwargs)
    text = resp.content[0].text if resp.content else ""

    # Use the model field from the response as the snapshot id when available
    snapshot_id = getattr(resp, "model", None) or model_id

    raw = {
        "id": resp.id,
        "model": getattr(resp, "model", model_id),
        "stop_reason": resp.stop_reason,
        "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
    }
    return ModelResponse(text=text, snapshot_id=snapshot_id, raw=raw)


def _call_openai(model_id, messages, seed, sampling_params):
    try:
        import openai
    except ImportError:
        raise ImportError("openai package required for provider=openai: pip install openai")

    client = openai.OpenAI()
    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": sampling_params.get("maxTokens", 1024),
        "temperature": sampling_params.get("temperature", 1.0),
    }
    if seed is not None:
        kwargs["seed"] = seed
    if "topP" in sampling_params:
        kwargs["top_p"] = sampling_params["topP"]

    resp = client.chat.completions.create(**kwargs)
    text = resp.choices[0].message.content or "" if resp.choices else ""
    snapshot_id = getattr(resp, "system_fingerprint", None) or model_id
    raw = {
        "id": resp.id,
        "model": resp.model,
        "finish_reason": resp.choices[0].finish_reason if resp.choices else None,
        "system_fingerprint": getattr(resp, "system_fingerprint", None),
    }
    return ModelResponse(text=text, snapshot_id=snapshot_id, raw=raw)


def _call_local(model_id, messages, seed, sampling_params):
    """Deterministic local provider for testing/CI.

    Evaluates simple arithmetic expressions when the prompt matches
    "Calculate: <expr>." pattern. For all other prompts, returns a fixed
    deterministic response based on a hash of the prompt content.
    Outputs are byte-identical on every re-run with the same inputs.
    """
    import ast
    import operator as op
    import re

    last_user = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
    )

    # Arithmetic pattern: "Calculate: <expr>."
    arith_match = re.search(r"Calculate:\s*(.+?)\s*\.\s*Reply", last_user)
    if arith_match:
        expr = arith_match.group(1).strip()
        try:
            text = str(_safe_arith(expr))
        except Exception:
            text = expr
        raw = {"provider": "local", "model": model_id, "expr": expr}
        return ModelResponse(text=text, snapshot_id=f"local-{model_id}", raw=raw)

    # Sentiment classification pattern: look for positive/negative/neutral in text
    sentiment_match = re.search(r'"([^"]+)"', last_user)
    if sentiment_match and any(lbl in last_user for lbl in ("positive", "negative", "neutral")):
        # Deterministic: hash the text to pick a label
        text_content = sentiment_match.group(1)
        h = int(hashlib.sha256(text_content.encode("utf-8")).hexdigest(), 16) % 3
        text = ["positive", "negative", "neutral"][h]
        raw = {"provider": "local", "model": model_id}
        return ModelResponse(text=text, snapshot_id=f"local-{model_id}", raw=raw)

    # Default: deterministic hash-based response
    prompt_text = " ".join(m.get("content", "") for m in messages)
    h = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:8]
    text = f"[local:{h}]"
    raw = {"provider": "local", "model": model_id, "prompt_hash": h}
    return ModelResponse(text=text, snapshot_id=f"local-{model_id}", raw=raw)


def _safe_arith(expr: str):
    """Safely evaluate simple arithmetic (+, -, *, /) with no side effects."""
    import ast
    import operator as op

    _ops = {
        ast.Add: op.add,
        ast.Sub: op.sub,
        ast.Mult: op.mul,
        ast.Div: op.truediv,
    }

    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ops:
            return _ops[type(node.op)](_eval(node.left), _eval(node.right))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    tree = ast.parse(expr, mode="eval")
    result = _eval(tree.body)
    # Return int if result is a whole number
    if isinstance(result, float) and result == int(result):
        return int(result)
    return result
