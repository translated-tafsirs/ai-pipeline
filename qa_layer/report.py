from __future__ import annotations

from .schemas import CheckResult, Issue, QAReport


def summarize_issues(checks: dict[str, CheckResult]) -> list[str]:
    summary: list[str] = []

    for check_name, result in checks.items():
        for issue in result.issues:
            summary.append(
                f"{issue.severity.upper()} {issue.code}: {issue.message}"
            )

    return summary


def assess_report(
    report: QAReport,
    critical_codes: tuple[str, ...],
    high_codes: tuple[str, ...],
) -> QAReport:
    all_issues = [
        issue
        for result in report.checks.values()
        for issue in result.issues
    ]

    codes = {issue.code for issue in all_issues}
    severities = {issue.severity for issue in all_issues}

    if codes & set(critical_codes) or "critical" in severities:
        report.overall_risk = "high"
        report.recommended_action = "revise"
        report.confidence = 0.90

    elif codes & set(high_codes) or "high" in severities:
        report.overall_risk = "high"
        report.recommended_action = "revise"
        report.confidence = 0.75

    elif "medium" in severities:
        report.overall_risk = "medium"
        report.recommended_action = "review"
        report.confidence = 0.60

    elif "low" in severities or "info" in severities:
        report.overall_risk = "low"
        report.recommended_action = "review"
        report.confidence = 0.45

    else:
        report.overall_risk = "low"
        report.recommended_action = "pass"
        report.confidence = 0.70

    report.status = (
        "flagged"
        if report.recommended_action != "pass"
        else "passed"
    )

    report.critic_summary = summarize_issues(report.checks)
    return report