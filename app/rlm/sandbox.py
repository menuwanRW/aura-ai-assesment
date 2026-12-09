"""Restricted execution of LLM-generated search plans.

The plan is plain Python written by the model. Before it runs we (1) parse it, (2) reject dangerous syntax via an
AST allow-list (imports, while loops, dunder/underscore names, try/with, 'format' tricks, eval/exec...), and
(3) exec it with a tiny builtins table and only the RLM helper functions in scope.
PRODUCTION NOTE: this is defence-in-depth for a POC; real deployments should run plans in a container/gVisor/Firecracker."""
from __future__ import annotations

import ast

MAX_CODE = 4000
_FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await,
                    ast.ClassDef, ast.Try, ast.With, ast.Delete, ast.Yield, ast.YieldFrom, ast.Raise)
_FORBIDDEN_NAMES = {"eval", "exec", "open", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars",
                    "type", "object", "input", "breakpoint", "super", "memoryview"}
_FORBIDDEN_ATTRS = {"format", "format_map", "mro"}


def _safe_range(*a):
    r = range(*a)
    if len(r) > 10_000:
        raise ValueError("range too large")
    return r


SAFE_BUILTINS = {
    "len": len, "sorted": sorted, "sum": sum, "min": min, "max": max, "enumerate": enumerate, "zip": zip,
    "set": set, "list": list, "dict": dict, "str": str, "int": int, "float": float, "round": round, "any": any,
    "all": all, "abs": abs, "tuple": tuple, "bool": bool, "reversed": reversed, "range": _safe_range,
    "True": True, "False": False, "None": None,
}


def validate_plan(code: str) -> tuple[bool, str]:
    if not code or not code.strip():
        return False, "empty plan"
    if len(code) > MAX_CODE:
        return False, "plan too long"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error: {exc.msg}"
    final_called = False
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            return False, f"forbidden syntax: {type(node).__name__}"
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in _FORBIDDEN_NAMES):
            return False, f"forbidden name: {node.id}"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS):
            return False, f"forbidden attribute: {node.attr}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "FINAL":
            final_called = True
    return (True, "ok") if final_called else (False, "plan never calls FINAL(...)")


def run_plan_sync(code: str, helpers: dict, variables: dict) -> None:
    glb = {"__builtins__": SAFE_BUILTINS, **helpers, **variables}
    exec(compile(code, "<rlm-plan>", "exec"), glb)  # noqa: S102 - validated + restricted above
