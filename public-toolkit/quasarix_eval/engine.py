"""Deterministic binary evaluation. Inputs are records, never executable models."""
import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict

MAX_ROWS = 10000
MAX_BYTES = 2 * 1024 * 1024
ROLES = ("reused_development", "curated_demo", "exploratory", "independent")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse_csv(data):
    if len(data) > MAX_BYTES:
        raise ValueError("CSV exceeds 2 MiB")
    try:
        text = data.decode("utf-8-sig")
        # Match the browser's strict quote handling, including embedded newlines.
        quoted = closed = field_started = False
        i = 0
        while i < len(text):
            c = text[i]
            if quoted:
                if c == '"':
                    if i + 1 < len(text) and text[i+1] == '"':
                        i += 1
                    else:
                        quoted, closed = False, True
            elif c == '"':
                if field_started or closed:
                    raise ValueError("Malformed CSV quoting")
                quoted = True
            elif c in ",\r\n":
                field_started = closed = False
            else:
                if closed:
                    raise ValueError("Malformed CSV quoting")
                field_started = True
            i += 1
        if quoted:
            raise ValueError("Malformed CSV quoting")
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not {"id", "grade", "score"} <= set(fields):
            raise ValueError("Unique id, grade and score columns are required")
        if set(fields) - {"id", "grade", "score", "score2", "group", "split", "source", "sha256", "pixel_sha256"}:
            raise ValueError("Unsupported columns")
        rows, ids = [], set()
        for row in reader:
            if len(rows) >= MAX_ROWS or None in row or any(v is None for v in row.values()):
                raise ValueError("Too many rows or malformed CSV")
            key = row["id"].strip()
            if not key or len(key) > 128 or key in ids:
                raise ValueError("Missing, long or duplicate id")
            ids.add(key)
            grade = row["grade"].strip()
            if grade not in ("", "0", "1", "2", "3", "4"):
                raise ValueError("Grade must be blank or 0–4")
            item = {"id": key, "grade": int(grade) if grade else None}
            for name in ("score", "score2"):
                value = row.get(name, "").strip()
                if value and not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value, flags=re.ASCII):
                    raise ValueError("Invalid score")
                try:
                    number = float(value) if value else None
                except ValueError as exc:
                    raise ValueError("Invalid score") from exc
                if number is not None and (not math.isfinite(number) or not 0 <= number <= 1):
                    raise ValueError("Score must be finite and within 0–1")
                item[name] = number
            for name in ("group", "split", "source"):
                value = row.get(name, "").strip()
                if len(value) > 128:
                    raise ValueError("Metadata field exceeds 128 characters")
                item[name] = value
            for name in ("sha256", "pixel_sha256"):
                value = row.get(name, "").strip().lower()
                if value and not re.fullmatch(r"[0-9a-f]{64}", value):
                    raise ValueError("Invalid declared SHA-256")
                item[name] = value
            rows.append(item)
        return rows
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Malformed UTF-8 CSV") from exc


def ratio(a, b):
    return a / b if b else None


def ranking(pairs):
    """ROC AUC and average precision with tied scores grouped together."""
    pos = sum(y for y, _ in pairs)
    neg = len(pairs) - pos
    if not pos or not neg:
        return None, None, [], []
    buckets = defaultdict(lambda: [0, 0])
    for y, score in pairs:
        buckets[score][y] += 1
    tp = fp = 0
    auc = ap = 0.0
    roc, pr = [[0.0, 0.0]], [[0.0, 1.0]]
    for score in sorted(buckets, reverse=True):
        dn, dp = buckets[score]
        auc += dn * (tp + dp / 2)
        tp += dp
        fp += dn
        ap += (dp / pos) * (tp / (tp + fp))
        roc.append([fp / neg, tp / pos])
        pr.append([tp / pos, tp / (tp + fp)])
    return auc / (pos * neg), ap, roc, pr


def calculate(rows, threshold=0.5, score_key="score"):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    if score_key not in ("score", "score2"):
        raise ValueError("Invalid score column")
    eligible = [r for r in rows if r["grade"] is not None and r[score_key] is not None]
    cm = [[0, 0], [0, 0]]
    grades, sources, source_grades = {}, {}, {}
    pairs = []
    histogram = [0] * 10
    bins = defaultdict(list)
    for r in eligible:
        y, s = int(r["grade"] >= 2), r[score_key]
        pred = int(s >= threshold)
        cm[y][pred] += 1
        pairs.append((y, s))
        histogram[min(int(s * 10), 9)] += 1
        bins[min(int(s * 10), 9)].append((y, s))
        for table, key in ((grades, str(r["grade"])), (sources, r["source"] or "unspecified")):
            cell = table.setdefault(key, {"n": 0, "errors": 0})
            cell["n"] += 1
            cell["errors"] += int(y != pred)
        cell = source_grades.setdefault(r["source"] or "unspecified", {}).setdefault(str(r["grade"]), {"n": 0, "errors": 0})
        cell["n"] += 1
        cell["errors"] += int(y != pred)
    (tn, fp), (fn, tp) = cm
    n = len(eligible)
    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    auc, ap, roc, pr = ranking(pairs)
    return {
        "submitted": len(rows), "scored": sum(r[score_key] is not None for r in rows),
        "labeled": sum(r["grade"] is not None for r in rows), "scored_labeled": n, "excluded": len(rows) - n,
        "missing_grade": sum(r["grade"] is None for r in rows),
        "missing_score": sum(r[score_key] is None for r in rows),
        "coverage": ratio(n, len(rows)), "threshold": threshold,
        "confusion": cm, "accuracy": ratio(tp + tn, n),
        "sensitivity": sens, "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2 if sens is not None and spec is not None else None,
        "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": auc, "average_precision": ap,
        "brier": sum((s-y)**2 for y, s in pairs) / n if n else None,
        "by_grade": grades, "by_source": sources, "by_source_grade": source_grades, "histogram": histogram,
        "ece_10_bin": sum(len(v)/n * abs(sum(s for _, s in v)/len(v) - sum(y for y, _ in v)/len(v)) for v in bins.values()) if n else None,
        "reliability": [{"bin": k, "n": len(v), "mean_score": sum(s for _, s in v)/len(v),
                         "positive_fraction": sum(y for y, _ in v)/len(v)} for k, v in sorted(bins.items())],
        "roc": roc, "pr": pr,
    }


def integrity(rows):
    groups = defaultdict(set)
    for r in rows:
        if r["group"] and r["split"]:
            groups[r["group"]].add(r["split"])
    def hash_audit(key):
        buckets = defaultdict(list)
        for r in rows:
            if r[key]:
                buckets[r[key]].append(r)
        repeated = [v for v in buckets.values() if len(v) > 1]
        return {"status": "available" if buckets else "unavailable", "rows_with_hash": sum(map(len, buckets.values())),
                "repeated_groups": len(repeated), "rows_in_repeated_groups": sum(map(len, repeated)),
                "groups_crossing_splits": sum(len({r["split"] for r in v if r["split"]}) > 1 for v in repeated),
                "groups_conflicting_grades": sum(len({r["grade"] for r in v if r["grade"] is not None}) > 1 for v in repeated),
                "groups_conflicting_binary_labels": sum(len({r["grade"] >= 2 for r in v if r["grade"] is not None}) > 1 for v in repeated)}
    return {"rows": len(rows), "missing_grade": sum(r["grade"] is None for r in rows),
            "missing_score": sum(r["score"] is None for r in rows),
            "groups_crossing_splits": sum(len(s) > 1 for s in groups.values()),
            "rows_without_group": sum(not r["group"] for r in rows),
            "rows_without_split": sum(not r["split"] for r in rows),
            "declared_hashes": {k: hash_audit(k) for k in ("sha256", "pixel_sha256")},
            "duplicate_ids": 0, "scope": "Declared metadata only; hashes are not computed or verified from images. Similarity and patient identity are not checked."}


def group_interval(rows, threshold=0.5, draws=500, seed=42, paired=False):
    """Patient-group bootstrap, conditional on complete declared grouping."""
    keys = ("score", "score2") if paired else ("score",)
    usable = [r for r in rows if r["grade"] is not None and all(r[k] is not None for k in keys)]
    groups = defaultdict(list)
    for r in usable:
        if not r["group"]:
            return {"status": "unavailable", "reason": "Incomplete group identifiers"}
        groups[r["group"]].append(r)
    if len(groups) < 2:
        return {"status": "unavailable", "reason": "Fewer than two groups"}
    if not 1 <= draws <= 5000:
        raise ValueError("Bootstrap draws must be 1–5000")
    blocks = []
    for k in sorted(groups, key=lambda s: s.encode("utf-16-be", errors="surrogatepass")):
        counts = [0] * 8
        for r in groups[k]:
            y = int(r["grade"] >= 2)
            counts[2*y + int(r["score"] >= threshold)] += 1
            if paired:
                counts[4 + 2*y + int(r["score2"] >= threshold)] += 1
        blocks.append(counts)
    state = seed & 0xffffffff
    def draw_index(n):
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xffffffff
        return (state * n) >> 32
    values = {k: [] for k in ("accuracy", "sensitivity", "specificity", "balanced_accuracy")}
    def rates(c):
        tn, fp, fn, tp = c
        sens, spec = ratio(tp, tp+fn), ratio(tn, tn+fp)
        return {"accuracy": ratio(tp+tn, tn+fp+fn+tp), "sensitivity": sens, "specificity": spec,
                "balanced_accuracy": (sens+spec)/2 if sens is not None and spec is not None else None}
    for _ in range(draws):
        sample = [blocks[draw_index(len(blocks))] for _ in blocks]
        totals = [sum(x[i] for x in sample) for i in range(8 if paired else 4)]
        a = rates(totals[:4])
        b = rates(totals[4:]) if paired else None
        for key in values:
            v = (b[key]-a[key] if b[key] is not None and a[key] is not None else None) if paired else a[key]
            if v is not None:
                values[key].append(v)
    def quantile(vs, p):
        i = (len(vs)-1)*p
        lo = int(i)
        return vs[lo] + (vs[min(lo+1, len(vs)-1)]-vs[lo])*(i-lo)
    intervals = {}
    for key, vs in values.items():
        vs.sort()
        intervals[key] = {"interval": [quantile(vs,.025), quantile(vs,.975)] if vs else None,
                          "valid_draws": len(vs)}
    return {"status": "complete", "metric": "accuracy_difference_model2_minus_model1" if paired else "accuracy",
            "interval": intervals["accuracy"]["interval"], "metric_intervals": intervals,
            "draws": draws, "seed": seed, "groups": len(blocks), "unit": "declared group"}


def subgroup_intervals(rows, threshold=0.5, draws=500, seed=42):
    usable = [r for r in rows if r["grade"] is not None and r["score"] is not None]
    sources = sorted({r["source"] or "unspecified" for r in usable}, key=lambda s: s.encode("utf-16-be"))
    if len(sources) > 10:
        return {"status": "unavailable", "reason": "More than 10 sources; use a smaller declared cohort"}
    groups = [("grade", str(g), [r for r in usable if r["grade"] == g]) for g in range(5)]
    groups += [("source", s, [r for r in usable if (r["source"] or "unspecified") == s]) for s in sources]
    return {"status": "complete", "groups": [{"kind": kind, "value": value, "n": len(sub),
             "interval": group_interval(sub, threshold, min(draws, 200), seed)}
            for kind, value, sub in groups if sub]}


def report(data, threshold=0.5, role="exploratory", model="user supplied", seed=42, sweep=False, model_sha256=None, frozen=False, draws=500):
    if role not in ROLES or not model or len(model) > 100:
        raise ValueError("Invalid role or model name")
    if not isinstance(draws, int) or not 1 <= draws <= 5000:
        raise ValueError("Bootstrap draws must be 1–5000")
    if model_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", model_sha256):
        raise ValueError("Model SHA-256 must be 64 lowercase hexadecimal characters")
    rows = parse_csv(data)
    result = {"schema": "quasarix-evaluation/1.2", "tool_version": "1.2.0",
              "input_sha256": sha256(data), "role": role, "model": model, "model_sha256": model_sha256,
              "verification": "User-supplied labels and scores are unverified",
              "threshold": threshold, "threshold_kind": "frozen_declared" if frozen else "declared",
              "seed": seed, "integrity": integrity(rows), "metrics": calculate(rows, threshold),
              "accuracy_interval": group_interval(rows, threshold, draws=draws, seed=seed),
              "subgroup_intervals": subgroup_intervals(rows, threshold, draws, seed)}
    if any(r["score2"] is not None for r in rows):
        if any(r["grade"] is not None and (r["score"] is None or r["score2"] is None) for r in rows):
            raise ValueError("Comparison requires both scores on every labeled row")
        result["model2"] = calculate(rows, threshold, "score2")
        result["paired_differences"] = {k: result["model2"][k] - result["metrics"][k]
            if result["model2"][k] is not None and result["metrics"][k] is not None else None
            for k in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "roc_auc", "average_precision", "brier")}
        result["paired_accuracy_interval"] = group_interval(rows, threshold, draws=draws, seed=seed, paired=True)
    if sweep:
        result["threshold_sweep_kind"] = "exploratory"
        result["threshold_sweep"] = [{"threshold": i/20, "confusion": calculate(rows, i/20)["confusion"]}
                                     for i in range(21)]
    return result
