from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from llmopt.models import RunResult
from llmopt.storage import atomic_text


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_report(result: RunResult) -> str:
    lines = [
        f"# {result.task}", "", f"**Result:** {result.status}", "", result.reason, "",
        f"Elapsed: {result.elapsed_seconds:.1f} seconds.  ",
        f"Selected candidate: {result.selected_candidate or 'none'}.  ",
        f"Accepted candidate: {result.accepted_candidate or 'none'}.", "",
        "## Attempts", "",
        "| Candidate | Outcome | Timing decision | Search speedup | Reason |",
        "| --- | --- | --- | --- | --- |",
    ]
    for candidate in result.candidates:
        speedup = "—"
        verdict = "—"
        if candidate.evaluation:
            interval = candidate.evaluation.speedup
            speedup = f"{interval.estimate:.3f}× [{interval.low:.3f}, {interval.high:.3f}]"
            verdict = candidate.evaluation.verdict or "not recorded"
        lines.append(
            f"| {candidate.candidate_id} | {candidate.status} | {verdict} | {speedup} | {_cell(candidate.reason)} |"
        )
    if result.fallbacks:
        locked = (f"Locked {result.selected_candidate} after {len(result.fallbacks)} fallback(s)"
                  if result.selected_candidate not in {item.candidate_id for item in result.fallbacks}
                  else "No eligible candidate passed fresh behavior checks")
        lines.extend(["", f"{locked}; refused by fresh behavior checks before the lock:", ""])
        lines.extend(f"- {item.candidate_id}: {_cell(item.reason)[:600]}" for item in result.fallbacks)
    remeasured = [item.candidate_id for item in result.candidates if item.search_remeasurements]
    if remeasured:
        lines.extend(["", "One additional search measurement batch was attempted for: " + ", ".join(remeasured) + "."])
    if any(candidate.probes for candidate in result.candidates):
        lines.extend([
            "", "## Search probes", "",
            "Extra inputs were chosen from the task's declared pool. They do not change the main speedup average.", "",
            "| Candidate | Probe | Outcome | Reason |",
            "| --- | --- | --- | --- |",
        ])
        for candidate in result.candidates:
            for probe in candidate.probes:
                lines.append(
                    f"| {candidate.candidate_id} | {probe.case.name} | {probe.status} | {_cell(probe.reason)} |"
                )
    if result.validation:
        evaluation = result.validation
        interval = evaluation.speedup
        lines.extend([
            "", "## Fresh validation", "",
            f"Weighted geometric-mean speedup: **{interval.estimate:.3f}×**, "
            f"{evaluation.confidence:.0%} paired-bootstrap interval "
            f"[{interval.low:.3f}, {interval.high:.3f}].", "",
            f"Timing decision: **{evaluation.verdict or 'not recorded'}**.", "",
            "| Workload | Original | Candidate | Speedup interval | Peak RSS ratio | Pairs |",
            "| --- | ---: | ---: | --- | ---: | ---: |",
        ])
        for case in evaluation.cases:
            interval = case.speedup
            lines.append(
                f"| {case.name} | {case.original_seconds * 1000:.3f} ms | "
                f"{case.candidate_seconds * 1000:.3f} ms | "
                f"{interval.estimate:.3f}× [{interval.low:.3f}, {interval.high:.3f}] | "
                f"{case.memory_ratio:.3f} | {case.pairs} |"
            )
        if evaluation.reasons:
            lines.extend(["", "Guardrails: " + " ".join(evaluation.reasons)])
    if result.probe_validation:
        evaluation = result.probe_validation
        lines.extend([
            "", "## Fresh probe guardrails", "",
            f"Decision: **{evaluation.verdict or 'not recorded'}**. "
            "Every discovered probe is checked against the locked candidate. "
            "These cases must pass slowdown, timing-stability, and memory limits; "
            "they do not need a separate minimum aggregate gain.", "",
            "| Probe | Speedup interval | Peak RSS ratio | Pairs |",
            "| --- | --- | ---: | ---: |",
        ])
        for case in evaluation.cases:
            interval = case.speedup
            lines.append(
                f"| {case.name} | {interval.estimate:.3f}× [{interval.low:.3f}, {interval.high:.3f}] | "
                f"{case.memory_ratio:.3f} | {case.pairs} |"
            )
        if evaluation.reasons:
            lines.extend(["", "Guardrails: " + " ".join(evaluation.reasons)])
    if result.scaling:
        scaling = result.scaling
        slope = "not computed" if scaling.log_log_slope is None else f"{scaling.log_log_slope:+.3f}"
        lines.extend([
            "", "## Scaling across input sizes", "",
            f"Verdict: **{scaling.status}**. "
            "This is advisory and did not affect acceptance. It describes only the sizes measured "
            "here, holding every other workload parameter fixed.", "",
            f"Log-log slope of the point estimates: {slope} (descriptive, not a decision).", "",
            "| Case | Size | Slowdown limit | Minimum speedup |",
            "| --- | ---: | --- | --- |",
        ])
        for assessment in scaling.cases:
            lines.append(
                f"| {assessment.name} | {assessment.size:g} | {assessment.slowdown} "
                f"| {assessment.minimum_speedup} |"
            )
        if scaling.reasons:
            lines.extend(["", "Findings: " + " ".join(scaling.reasons)])
        if scaling.warnings:
            lines.extend(["", "Notes: " + " ".join(scaling.warnings)])
        if scaling.excluded:
            lines.extend([
                "", "Excluded from the size family (different workload shape, unmeasured, or a "
                "repeated size): " + ", ".join(scaling.excluded) + ".",
            ])
    cost = "not estimated" if result.estimated_usd is None else f"${result.estimated_usd:.6f}"
    lines.extend([
        "", "## Model usage", "",
        f"Known input tokens: {result.input_tokens_known:,}. "
        f"Known output tokens: {result.output_tokens_known:,}. "
        f"Complete accounting: {result.token_usage_complete}. Estimated cost: {cost}.",
        "", "## Interpretation", "",
        "Speedup is original time divided by candidate time. Each timing sample is the median "
        f"of one {result.timing_engine} worker's values; confidence intervals resample matched process pairs, "
        "not individual loop iterations. Cases are a fixed workload set, not a population sample.",
        "Search intervals guide exploration and candidate selection. An optional search remeasurement "
        "uses one preconfigured fresh batch; its result replaces the initial search evidence. "
        "Acceptance requires one fresh validation batch on the fixed workload and, when probes were discovered, "
        "one separate fresh guardrail batch on those probes. Neither final batch is retried. "
        "Inconclusive evidence never passes.",
        "", "Peak RSS is measured in separate processes and includes the interpreter, imports, "
        "prepared inputs, and output. It is not incremental allocation size and does not include "
        "descendant-process memory. Passing tests and observations is not a proof of equivalence.",
    ])
    if result.certificate:
        # v2 certificate (validation/certificate.json); absent for v1 runs.
        certificate = result.certificate
        parts = ", ".join(f"{name} {status}" for name, status in (certificate.get("parts") or {}).items())
        lines.extend([
            "", "## Certificate", "",
            f"Verdict: **{certificate.get('verdict')}** (mode {certificate.get('mode', '?')})"
            + (f", refuted by {', '.join(certificate.get('refuted_by') or [])}" if certificate.get("refuted_by") else "")
            + ".", "", str(certificate.get("summary", "")), "", f"Parts: {parts}.",
            *(["", *[f"- {_cell(str(reason))}" for reason in certificate.get("reasons") or []]]
              if certificate.get("reasons") else []),
            "", "Certified = small-scope proof up to k, timed code bound to the checked code, and no gap in "
            "the patch-local mutation analysis. It is graded evidence, not a proof on every input.",
        ])
    if result.warnings:
        lines.extend(["", "## Run notes", "", "\n\n".join(result.warnings)])
    lines.extend([
        "", "## Artifacts", "",
        "`result.json` contains structured outcomes. `selection.json` records the locked choice. "
        "`accepted.patch` is empty unless fresh validation passed. Each candidate has a proposal, "
        "diff, checks, and raw measurements. `measurement-selection.json` identifies the search batch used; "
        "any initial and remeasurement batches are retained separately. Probe choices, reasons, "
        "and outcomes are retained under each candidate; validation/probe-cases.json records their union. "
        "`jobs/` retains worker logs and raw timing JSON.", "",
    ])
    return "\n".join(lines)


def aggregate_runs(paths: list[Path], destination: Path) -> None:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "run", "task", "status", "accepted_candidate", "delivered_speedup",
        "validation_low", "validation_high", "attempts", "elapsed_seconds", "estimated_usd",
    ])
    for path in paths:
        result = RunResult.model_validate(json.loads(path.read_text(encoding="utf-8")))
        delivered = 1.0
        low: float | str = ""
        high: float | str = ""
        if result.status == "improved" and result.validation:
            delivered = result.validation.speedup.estimate
            low, high = result.validation.speedup.low, result.validation.speedup.high
        writer.writerow([
            str(path.parent), result.task, result.status, result.accepted_candidate or "",
            delivered, low, high, len(result.candidates), result.elapsed_seconds,
            result.estimated_usd if result.estimated_usd is not None else "",
        ])
    atomic_text(destination, output.getvalue())
