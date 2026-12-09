"""Python Analysis Tool: *structured* analysis (no arbitrary code execution) over retrieved/tool data."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median


def count_by(items: list[dict], key: str) -> dict:
    c = Counter(str(i.get(key, "unknown")) for i in items)
    return dict(c.most_common())


def top_n(items: list[dict], key: str, n: int = 5) -> list:
    return list(count_by(items, key).items())[:n]


def stats(items: list[dict], key: str) -> dict:
    vals = [float(i[key]) for i in items if isinstance(i.get(key), (int, float))]
    if not vals:
        return {"count": 0}
    return {"count": len(vals), "min": min(vals), "max": max(vals), "mean": round(mean(vals), 2), "median": median(vals)}


def trend_by_month(items: list[dict], key: str = "date") -> dict:
    c = Counter(str(i.get(key, ""))[:7] for i in items if i.get(key))
    return dict(sorted(c.items()))


def group_avg(items: list[dict], key: str, value_key: str) -> dict:
    g: dict[str, list[float]] = defaultdict(list)
    for i in items:
        if isinstance(i.get(value_key), (int, float)):
            g[str(i.get(key, "unknown"))].append(float(i[value_key]))
    return {k: round(mean(v), 2) for k, v in sorted(g.items())}


def run_analysis(op: str, items: list[dict], field: str, n: int = 5, value_field: str | None = None) -> dict:
    if op == "count_by":
        return {"op": op, "field": field, "n_records": len(items), "result": count_by(items, field)}
    if op == "top_n":
        return {"op": op, "field": field, "n_records": len(items), "result": top_n(items, field, n)}
    if op == "stats":
        return {"op": op, "field": field, "n_records": len(items), "result": stats(items, field)}
    if op == "trend_by_month":
        return {"op": op, "field": field, "n_records": len(items), "result": trend_by_month(items, field)}
    if op == "group_avg" and value_field:
        return {"op": op, "field": field, "value_field": value_field, "n_records": len(items), "result": group_avg(items, field, value_field)}
    raise ValueError(f"unsupported analysis op '{op}'")
