"""Rubric-based LLM judging with the bias controls production evals need.

LLM-as-a-judge is useful only after three things are true: the rubric names
observable criteria, the judge is a different model from the one under test,
and the judge's agreement with human labels has been measured.  This module
implements those constraints:

* one criterion per call, pass/fail with a short reason (specific rubrics beat
  a 1-10 "quality" score);
* strict JSON parsing with one repair attempt; unparseable output fails closed;
* a pairwise helper that shows both answer orders and detects position bias;
* calibration against human labels with accuracy, Cohen's kappa, and
  false-positive/false-negative rates.

The harness never lets a model grade itself unless ``allow_self_judge`` is
explicitly set for a controlled experiment.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..llm import LLM, LLMResponse
from .statistics import cohen_kappa

_JUDGE_SYSTEM = """\
You are a strict, impartial evaluator for a coding-agent benchmark.
You judge observable evidence, not writing style or confidence.
A longer answer is not automatically better. A confident wrong answer fails.
Return only the JSON object requested by the user. Do not add markdown fences.
"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _clip(text: str, limit: int = 14_000) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = int(limit * 0.2)
    return f"{text[:head]}\n\n... ({len(text) - head - tail} chars omitted) ...\n\n{text[-tail:]}"


def _parse_verdict(raw: str) -> dict[str, Any] | None:
    candidate = raw.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        candidate = candidate[candidate.find("{") :]
    match = _JSON_OBJECT.search(candidate)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("pass"), bool):
        data["passed"] = data["pass"]
    verdict = str(data.get("verdict") or "").strip().lower()
    if verdict in {"pass", "passed", "true", "yes", "1"}:
        data["passed"] = True
    elif verdict in {"fail", "failed", "false", "no", "0"}:
        data["passed"] = False
    elif isinstance(data.get("passed"), bool):
        pass
    else:
        return None
    data["reason"] = str(data.get("reason") or "")[:500]
    return data


@dataclass(frozen=True)
class RubricCriterion:
    id: str
    description: str
    weight: float = 1.0
    required: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any], position: int = 0) -> RubricCriterion:
        return cls(
            id=str(raw.get("id") or f"criterion_{position + 1}"),
            description=str(raw.get("description") or raw.get("criterion") or ""),
            weight=float(raw.get("weight", 1.0)),
            required=bool(raw.get("required", True)),
        )


@dataclass
class JudgeVerdict:
    passed: bool
    score: float
    criteria: dict[str, bool] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    raw: list[str] = field(default_factory=list)
    position_bias: bool = False
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 4),
            "criteria": dict(self.criteria),
            "reasons": dict(self.reasons),
            "position_bias": self.position_bias,
            "error": self.error,
        }


def format_trajectory(messages: list[dict[str, Any]], *, limit: int = 10_000) -> str:
    """Render a compact, evidence-preserving transcript for a judge."""

    lines: list[str] = []
    for message in messages:
        role = str(message.get("role") or "?")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            lines.append(f"[{role}] {content.strip()}")
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            lines.append(
                f"[{role} tool_call] {function.get('name', '?')} "
                f"{function.get('arguments', '')}"
            )
    return _clip("\n".join(lines), limit)


class RubricJudge:
    """One-criterion-per-call rubric judge."""

    def __init__(
        self,
        llm: LLM,
        *,
        model: str = "",
        allow_self_judge: bool = False,
        max_tokens: int = 700,
    ) -> None:
        self.llm = llm
        self.model = model or getattr(llm, "model", "")
        self.allow_self_judge = allow_self_judge
        self.max_tokens = max(200, int(max_tokens))

    def can_judge(self, model_under_test: str) -> bool:
        if self.allow_self_judge:
            return True
        return not model_under_test or self.model != model_under_test

    def judge(
        self,
        *,
        task: str,
        output: str,
        rubric: list[dict[str, Any]],
        trajectory: str = "",
        reference: str = "",
        model_under_test: str = "",
        threshold: float = 1.0,
    ) -> JudgeVerdict:
        if not self.can_judge(model_under_test):
            return JudgeVerdict(
                passed=False,
                score=0.0,
                error=(
                    "judge model equals the model under test; refusing to "
                    "self-grade (set allow_self_judge for a controlled run)"
                ),
            )
        criteria = [
            RubricCriterion.from_dict(raw, position)
            for position, raw in enumerate(rubric or [])
            if isinstance(raw, dict) and (raw.get("description") or raw.get("criterion"))
        ]
        if not criteria:
            return JudgeVerdict(
                passed=False,
                score=0.0,
                error="empty rubric",
            )
        passed_flags: dict[str, bool] = {}
        reasons: dict[str, str] = {}
        raw_responses: list[str] = []
        for criterion in criteria:
            ok, reason, raw = self._judge_one(
                task=task,
                output=output,
                criterion=criterion,
                trajectory=trajectory,
                reference=reference,
            )
            passed_flags[criterion.id] = ok
            reasons[criterion.id] = reason
            raw_responses.append(raw)
        weight_total = sum(criterion.weight for criterion in criteria) or 1.0
        score = (
            sum(c.weight for c in criteria if passed_flags.get(c.id))
            / weight_total
        )
        required_ok = all(
            passed_flags.get(criterion.id, False)
            for criterion in criteria
            if criterion.required
        )
        return JudgeVerdict(
            passed=bool(required_ok and score >= threshold),
            score=score,
            criteria=passed_flags,
            reasons=reasons,
            raw=raw_responses,
        )

    def _judge_one(
        self,
        *,
        task: str,
        output: str,
        criterion: RubricCriterion,
        trajectory: str,
        reference: str,
    ) -> tuple[bool, str, str]:
        prompt = (
            "Evaluate exactly one criterion.\n\n"
            f"TASK:\n{_clip(task, 4_000)}\n\n"
            f"CRITERION ({criterion.id}):\n{criterion.description}\n\n"
            + (f"REFERENCE (authoritative):\n{_clip(reference, 4_000)}\n\n" if reference else "")
            + (
                f"AGENT TRAJECTORY (evidence):\n{_clip(trajectory, 10_000)}\n\n"
                if trajectory
                else ""
            )
            + (
                f"FINAL ANSWER:\n{_clip(output, 8_000)}\n\n"
                "Answer with JSON only: "
                '{"verdict": "pass" or "fail", "reason": "one sentence citing evidence"}'
            )
        )
        raw = self._chat(prompt)
        parsed = _parse_verdict(raw)
        if parsed is None:
            repair = (
                "Your previous reply was not a valid verdict. Return JSON only, "
                'for example {"verdict":"fail","reason":"the test was not run"}.'
            )
            raw = self._chat(f"{prompt}\n\n{repair}")
            parsed = _parse_verdict(raw)
        if parsed is None:
            return False, "judge returned unparseable output; failing closed", raw
        return bool(parsed["passed"]), str(parsed.get("reason") or ""), raw

    def _chat(self, prompt: str) -> str:
        response: LLMResponse = self.llm.chat(
            [
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.max_tokens,
        )
        return str(response.content or "")


@dataclass
class PairwiseVerdict:
    winner: str  # "a", "b", or "tie"
    flipped: bool = False
    reason: str = ""
    first: str = ""
    second: str = ""
    error: str = ""


def judge_pairwise(
    judge: RubricJudge,
    *,
    task: str,
    answer_a: str,
    answer_b: str,
    criterion: str,
) -> PairwiseVerdict:
    """Compare two answers in both orders to expose position bias.

    A verdict that changes when the order changes is not evidence.  The
    harness records the flip and returns a tie, which is the conservative
    choice for a release gate.
    """

    def ask(first: str, second: str, labels: tuple[str, str]) -> tuple[str, str]:
        prompt = (
            f"TASK:\n{_clip(task, 3_000)}\n\n"
            f"CRITERION:\n{criterion}\n\n"
            f"ANSWER A:\n{_clip(first, 5_000)}\n\n"
            f"ANSWER B:\n{_clip(second, 5_000)}\n\n"
            'Return JSON only: {"winner":"a"|"b"|"tie","reason":"one sentence"}'
        )
        raw = judge._chat(prompt)
        parsed = _parse_verdict(raw)
        if parsed is None:
            try:
                data = json.loads(_JSON_OBJECT.search(raw).group(0))  # type: ignore[union-attr]
            except (AttributeError, ValueError, TypeError):
                return "tie", "unparseable judge output"
        else:
            data = parsed
        winner = str(data.get("winner") or "").strip().lower()
        if winner not in {"a", "b", "tie"}:
            return "tie", "invalid winner"
        mapped = labels[0] if winner == "a" else labels[1] if winner == "b" else "tie"
        return mapped, str(data.get("reason") or "")
    first, first_reason = ask(answer_a, answer_b, ("a", "b"))
    second, second_reason = ask(answer_b, answer_a, ("b", "a"))
    flipped = first != second
    winner = "tie" if flipped else first
    return PairwiseVerdict(
        winner=winner,
        flipped=flipped,
        reason=first_reason or second_reason,
        first=first,
        second=second,
    )


def calibrate_judge(
    cases: list[dict[str, Any]],
    judge_fn,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Measure judge agreement against human labels.

    ``cases`` rows need ``judge``-callable input; the callable returns a
    :class:`JudgeVerdict` (or a bool).  Human labels are read from
    ``human_label`` / ``label`` / ``passed``.
    """

    human: list[bool] = []
    predicted: list[bool] = []
    rows: list[dict[str, Any]] = []
    failures = 0
    for case in cases:
        label = case.get("human_label", case.get("label", case.get("passed")))
        if isinstance(label, str):
            label = label.strip().lower() in {"pass", "passed", "true", "1", "yes"}
        try:
            verdict = judge_fn(case)
        except Exception as exc:  # a broken judge is a calibration failure
            failures += 1
            rows.append({"id": case.get("id"), "error": f"{type(exc).__name__}: {exc}"})
            continue
        if isinstance(verdict, JudgeVerdict):
            predicted_value = verdict.passed
            detail = verdict.as_dict()
        elif isinstance(verdict, dict):
            predicted_value = bool(verdict.get("passed"))
            detail = verdict
        else:
            predicted_value = bool(verdict)
            detail = {"passed": predicted_value}
        human.append(bool(label))
        predicted.append(predicted_value)
        rows.append(
            {
                "id": case.get("id"),
                "human": bool(label),
                "judge": predicted_value,
                "agreement": bool(label) == predicted_value,
                **detail,
            }
        )
    agreements = [row for row in rows if "agreement" in row]
    tp = sum(1 for row in agreements if row["human"] and row["judge"])
    tn = sum(1 for row in agreements if not row["human"] and not row["judge"])
    fp = sum(1 for row in agreements if not row["human"] and row["judge"])
    fn = sum(1 for row in agreements if row["human"] and not row["judge"])
    positives = tp + fn
    negatives = tn + fp
    return {
        "cases": len(cases),
        "judged": len(agreements),
        "failures": failures,
        "accuracy": (tp + tn) / len(agreements) if agreements else 0.0,
        "cohen_kappa": cohen_kappa(human, predicted),
        "sensitivity": tp / positives if positives else 0.0,
        "specificity": tn / negatives if negatives else 0.0,
        "false_positive_rate": fp / negatives if negatives else 0.0,
        "false_negative_rate": fn / positives if positives else 0.0,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "threshold": threshold,
        "rows": rows,
    }


def judge_from_config(config: Any, judge_model: str = "") -> RubricJudge:
    """Build a judge from a separate model, never from the agent's key name."""

    import os

    model = (
        judge_model
        or os.getenv("CASTORCODER_EVAL_JUDGE_MODEL", "")
        or getattr(config, "eval_judge_model", "")
    )
    if not model:
        raise ValueError(
            "no judge model configured (set CASTORCODER_EVAL_JUDGE_MODEL); "
            "the model under test must not grade itself"
        )
    llm_cls = LLM
    if getattr(config, "provider", "openai") == "litellm":
        from ..llm import LiteLLM

        llm_cls = LiteLLM
    llm = llm_cls(
        model=model,
        api_key=config.api_key,
        base_url=config.base_url,
        temperature=0.0,
        max_tokens=800,
        timeout=120,
    )
    return RubricJudge(llm, model=model)
