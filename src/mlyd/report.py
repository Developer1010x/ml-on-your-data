"""Turn results into Markdown (for report.md) that also reads well in a terminal."""

import re

from mlyd.io import clean

DIRECTION = {
    "brier": "lower is better",
    "log_loss": "lower is better",
    "mae": "lower is better",
    "rmse": "lower is better",
}


def escape(text: str) -> str:
    """Names come from untrusted files, so characters that Markdown or HTML would act on are escaped."""
    return re.sub(r"([\\`*\[\]<>|])", r"\\\1", text)


def cell(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return number(value)
    return escape(clean(value))


def number(value: float | None) -> str:
    if value is None or value != value:
        return "-"
    size = abs(value)
    if size >= 1e6 or 0 < size < 1e-3:
        return f"{value:.2e}"
    return f"{value:.1f}" if size >= 1000 else f"{value:.2f}" if size >= 10 else f"{value:.3f}"


def table(headers: list[str], rows: list[list], escaped: bool = False) -> str:
    """Set escaped if the rows are already safe text."""
    body = [headers, *[row if escaped else [cell(v) for v in row] for row in rows]]
    widths = [max(len(r[i]) for r in body) for i in range(len(headers))]
    lines = ["| " + " | ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)) + " |" for r in body]
    lines.insert(1, "|" + "|".join("-" * (w + 2) for w in widths) + "|")
    return "\n".join(lines)


def with_ci(value: float | None, ci: list[float] | None) -> str:
    return number(value) + (f" [{number(ci[0])}, {number(ci[1])}]" if ci else "")


def scores_section(test: dict, title: str) -> list[str]:
    names = list(next(iter(test["scores"].values())))
    headers = ["model", *[f"{n} (lower is better)" if n in DIRECTION else n for n in names]]
    rows = [
        [cell(model), *[with_ci(scores[n], test["ci"].get(model, {}).get(n)) for n in names]]
        for model, scores in test["scores"].items()
    ]
    return [f"## {title}", "Brackets hold 95% bootstrap intervals.", table(headers, rows, True)]


def cv_section(result: dict) -> list[str]:
    metric = result["metric"]
    direction = DIRECTION.get(metric, "higher is better")
    names = list(result["cv"][result["ranking"][0]]["mean"])
    rows = []
    for name in result["ranking"]:
        mean, sd = result["cv"][name]["mean"], result["cv"][name]["sd"]
        rows.append([name, *[f"{number(mean[m])} ± {number(sd[m])}" for m in names]])
    out = [
        "## Cross-validation on the training rows",
        f"Mean ± standard deviation over folds, ranked by {metric} ({direction}). "
        "The winner's score here is slightly optimistic, because it was picked for being the best.",
        table(["model", *names], rows),
    ]
    if "f1" in names and result.get("threshold") not in (None, 0.5):
        out.append("In this table, f1 and balanced accuracy use a cut-off of 0.5, not the tuned one.")
    effects = result.get("hybrid_effect")
    if effects:
        out += [
            "## Did the hybrid steps help?",
            table(
                ["hybrid", "compared with", f"mean improvement in {metric}", "folds improved"],
                [
                    [
                        e["hybrid"],
                        e["compared_with"],
                        f"{e['improvement']:+.4f}",
                        f"{e['folds_improved']} of {e['folds']}",
                    ]
                    for e in effects
                ],
            ),
        ]
    return out


def candidates_section(result: dict) -> list[str]:
    rows = result["candidates"]
    headers = list(rows[0])
    return [
        "## What was compared",
        table([h.replace("_", " ") for h in headers], [[r[h] for h in headers] for r in rows]),
    ]


def render(result: dict, heading: str) -> str:
    parts = [f"# {heading}"]
    facts = [f"Task: {result['task']}"]
    if result.get("target"):
        facts.append(f"Target: {cell(result['target'])}")
    if result.get("split"):
        facts.append(f"Split: {result['split']}")
    facts.append("Rows: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in result["rows"].items()))
    if result.get("class_counts"):
        pairs = zip(result["classes"], result["class_counts"], strict=True)
        facts.append("Classes: " + ", ".join(f"{cell(c)} {n}" for c, n in pairs))
        if len(result["classes"]) == 2:
            facts.append(f"Positive class: {cell(result['classes'][1])}")
    if result.get("chosen"):
        facts.append(f"Chosen: {result['chosen']}")
    if result.get("threshold") is not None:
        facts.append(f"Decision threshold: {number(result['threshold'])}")
    parts.append("\n".join(f"- {f}" for f in facts))
    if result.get("verdict"):
        parts += ["## Verdict", escape(result["verdict"])]
    if result.get("test"):
        parts += scores_section(result["test"], "Held-out rows")
    if result.get("flagged"):
        f = result["flagged"]
        parts.append(
            f"Flagged {f['rows']} rows: {f['precision']:.1%} of them are labelled anomalies "
            f"(base rate {f['base_rate']:.1%}), which is {f['recall']:.1%} of all anomalies."
        )
    if result.get("calibration"):
        c = result["calibration"]
        parts += [
            f"## Calibration ({c['method']})",
            table(
                ["cross-validated score (lower is better)", "before", "after"],
                [[k, c["cv_before"][k], c["cv_after"][k]] for k in c["cv_before"]],
            ),
        ]
    if result.get("cv"):
        parts += cv_section(result)
    if result.get("candidates"):
        parts += candidates_section(result)
    if result.get("simulation"):
        rows = result["simulation"]
        parts += [
            f"## {rows[0]['repeats']} random draws of labels per row, scored by {result['metric']} on held-out rows",
            table(
                ["labels", "method", "mean", "sd", "gain over supervised", "better in", "worse in", "effect"],
                [
                    [r["labels"], r["method"], r["mean"], r["sd"], f"{r['gain']:+.3f}"]
                    + [r["times_better"], r["times_worse"], r["effect"]]
                    for r in rows
                ],
            ),
        ]
    if result.get("profile"):
        names = list(dict.fromkeys(n for p in result["profile"] for n in p["typical"]))[:12]
        parts += [
            "## Typical row in each cluster",
            "Medians for numbers, most common value for categories.",
            table(
                ["cluster", "rows", *[cell(n) for n in names]],
                [[p["cluster"], p["rows"], *[p["typical"].get(n) for n in names]] for p in result["profile"]],
            ),
        ]
    if result["task"] == "reduce":
        parts.append(
            f"Stability {number(result['stability'])} (overlap of the component spaces from two halves of the data, "
            f"1 is identical). Trustworthiness {number(result['trustworthiness'])} (close neighbours preserved)."
        )
    dropped = [c for c in result.get("schema", []) if c["kind"] == "dropped"]
    if dropped:
        shown = "; ".join(f"{cell(c['name'])} ({c['why']})" for c in dropped[:15])
        more = f"; and {len(dropped) - 15} more" if len(dropped) > 15 else ""
        parts += ["## Columns not used", shown + more]
    if result.get("notes"):
        parts += ["## Notes", "\n".join(f"- {n}" for n in result["notes"])]
    return "\n\n".join(parts) + "\n"


def markdown(meta: dict) -> str:
    text = render(meta["result"], "Model report")
    return text + f"\nSeed {meta['seed']}. Settings, versions and column details are in meta.json.\n"


def check_text(report: dict) -> str:
    rows = [[c["name"], c["kind"], c["unique"], f"{c['missing']:.1%}", c["why"]] for c in report["schema"][:60]]
    parts = [
        "# Data report",
        f"- Rows: {report['rows']}\n- Exact duplicate rows: {report['duplicate_rows']}"
        f"\n- Rows with repeated inputs: {report['duplicate_inputs']}",
    ]
    target = report.get("target")
    if target:
        extra = {k: v for k, v in target.items() if k in ("classes", "min", "median", "max", "missing")}
        shown = ", ".join(f"{k} {cell(str(v)) if isinstance(v, dict) else cell(v)}" for k, v in extra.items())
        parts[-1] += f"\n- Target: {cell(target['name'])} ({target['task']}): {shown}"
    parts += ["## Columns", table(["column", "used as", "distinct", "empty", "note"], rows)]
    if len(report["schema"]) > 60:
        parts.append(f"... and {len(report['schema']) - 60} more columns.")
    parts.append("## Warnings")
    parts.append("\n".join(f"- {w}" for w in report["warnings"]) or "None. This does not prove the data is sound.")
    return "\n\n".join(parts) + "\n"
