# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026, Loan Bernat

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import json

JUDGE_MAX_RETRIES = 2
JUDGE_LOG_PREVIEW_CHARS = 500


@dataclass(frozen=True)
class JudgeParseResult:
    verdict: bool
    payload: Dict[str, Any]
    response_format: str


@dataclass(frozen=True)
class JudgeLogContext:
    raw_response: str
    answer: str
    rule: str


def preview_for_log(value: Any, max_chars: int = JUDGE_LOG_PREVIEW_CHARS) -> str:
    if value is None:
        text = "<None>"
    elif isinstance(value, str):
        text = value
    else:
        text = repr(value)

    text = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...<truncated {len(text) - max_chars} chars>"


def parse_judge_response(raw_response: Any) -> JudgeParseResult:
    response_format = "json"
    if isinstance(raw_response, dict):
        result_dict = raw_response
        response_format = "dict"
    else:
        raw_text = str(raw_response).strip()
        try:
            result_dict = json.loads(raw_text)
        except json.JSONDecodeError as json_error:
            result_dict, response_format = _parse_non_plain_json_response(raw_text, json_error)

    if not isinstance(result_dict, dict):
        raise ValueError(f"expected JSON object, got {_json_type_name(result_dict)}")
    if "verdict" not in result_dict:
        keys = ", ".join(str(k) for k in result_dict.keys())
        raise ValueError(f"missing required key 'verdict'; keys=[{keys}]")

    verdict, verdict_format = _coerce_judge_verdict(result_dict["verdict"])
    if verdict_format is not None:
        response_format = f"{response_format}+{verdict_format}"

    return JudgeParseResult(
        verdict=verdict,
        payload=result_dict,
        response_format=response_format,
    )


def build_judge_log_context(task_ref: Any, tool_infos: Any, raw_response: Any) -> JudgeLogContext:
    try:
        rule = task_ref.get_stage_rule(tool_infos.current_task_stage)
    except Exception as err:
        rule = f"<failed to read stage rule: {err}>"

    answer = getattr(getattr(tool_infos, "answer", None), "say", "")
    return JudgeLogContext(
        raw_response=preview_for_log(raw_response),
        answer=preview_for_log(answer),
        rule=preview_for_log(rule),
    )


def log_judge_verdict(logger: Any, node_id: int, tool_infos: Any, result: JudgeParseResult) -> None:
    logger.info(
        (
            "Judge verdict node=%d stage=%d step=%d verdict=%s "
            "response_format=%s explanation=%s"
        ),
        node_id,
        tool_infos.current_task_stage,
        tool_infos.current_agent_step,
        result.verdict,
        result.response_format,
        preview_for_log(result.payload.get("explanation", "")),
    )


def log_judge_retry(
    logger: Any,
    node_id: int,
    tool_infos: Any,
    err: Exception,
    context: JudgeLogContext,
    *,
    attempt: int,
    max_attempts: int,
    retry: int,
    max_retries: int,
) -> None:
    logger.warning(
        (
            "Judge response rejected node=%d stage=%d step=%d attempt=%d/%d "
            "retry=%d/%d cause=%s raw_response=%s answer=%s rule=%s. Retrying."
        ),
        node_id,
        tool_infos.current_task_stage,
        tool_infos.current_agent_step,
        attempt,
        max_attempts,
        retry,
        max_retries,
        f"{err.__class__.__name__}: {err}",
        context.raw_response,
        context.answer,
        context.rule,
    )


def log_judge_final_failure(
    logger: Any,
    node_id: int,
    tool_infos: Any,
    err: Exception,
    context: JudgeLogContext,
    *,
    attempt: int,
    max_attempts: int,
) -> None:
    logger.warning(
        (
            "Judge response rejected node=%d stage=%d step=%d attempt=%d/%d "
            "cause=%s raw_response=%s answer=%s rule=%s. Marking it as failed."
        ),
        node_id,
        tool_infos.current_task_stage,
        tool_infos.current_agent_step,
        attempt,
        max_attempts,
        f"{err.__class__.__name__}: {err}",
        context.raw_response,
        context.answer,
        context.rule,
    )


def _parse_non_plain_json_response(
    raw_text: str,
    json_error: json.JSONDecodeError,
) -> Tuple[Dict[str, Any], str]:
    fenced_json = _strip_json_code_fence(raw_text)
    if fenced_json is not None:
        try:
            return json.loads(fenced_json), "json_code_fence"
        except json.JSONDecodeError as fenced_error:
            raise ValueError(
                "invalid JSON response: "
                f"{json_error.msg} at char {json_error.pos}; "
                "code-fence body is also invalid: "
                f"{fenced_error.msg} at char {fenced_error.pos}"
            ) from fenced_error

    legacy_verdict = _parse_legacy_judge_verdict(raw_text)
    if legacy_verdict is not None:
        return (
            {
                "explanation": "legacy one-word judge response",
                "verdict": legacy_verdict,
            },
            "legacy_good_bad",
        )

    raise ValueError(
        f"invalid JSON response: {json_error.msg} at char {json_error.pos}"
    ) from json_error


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "str"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _strip_json_code_fence(text: str) -> Optional[str]:
    lines = text.strip().splitlines()
    if len(lines) < 3:
        return None
    if not lines[0].strip().startswith("```"):
        return None
    if lines[-1].strip() != "```":
        return None
    return "\n".join(lines[1:-1]).strip()


def _parse_legacy_judge_verdict(text: str) -> Optional[bool]:
    normalized = text.strip().strip("\"'").strip().rstrip(".").lower()
    if normalized == "good":
        return True
    if normalized == "bad":
        return False
    return None


def _coerce_judge_verdict(verdict_value: Any) -> Tuple[bool, Optional[str]]:
    if isinstance(verdict_value, bool):
        return verdict_value, None

    if isinstance(verdict_value, str):
        normalized = verdict_value.strip().lower()
        if normalized in {"true", "good"}:
            return True, "string_verdict"
        if normalized in {"false", "bad"}:
            return False, "string_verdict"

    raise ValueError(
        "expected 'verdict' to be a boolean, got "
        f"{_json_type_name(verdict_value)} value={preview_for_log(verdict_value, 120)!r}"
    )
