"""Pure model-authored supplemental verifiers with a checked AST and per-call timeout."""

import ast
import re
import signal
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from textwrap import dedent, indent

TZ = timezone(timedelta(hours=8))
SAFE = {
    "any": any,
    "all": all,
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "abs": abs,
    "round": round,
    "next": next,
    "iter": iter,
    "list": list,
    "tuple": tuple,
    "set": set,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "isinstance": isinstance,
    "dict": dict,
}
API = {"get", "before", "new", "msgs", "notes", "number_in", "ts", "ymd"}
REGEX = {"findall", "search", "fullmatch", "match", "sub", "split"}
METHODS = {
    "get",
    "items",
    "keys",
    "values",
    "lower",
    "casefold",
    "strip",
    "rstrip",
    "lstrip",
    "split",
    "splitlines",
    "startswith",
    "endswith",
    "replace",
    "count",
    "isdigit",
    "isdecimal",
    "upper",
    "find",
    "join",
    "issubset",
    "issuperset",
    "isdisjoint",
    "difference",
    "intersection",
    "union",
    "symmetric_difference",
}
NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.If,
    ast.IfExp,
    ast.Expr,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.UAdd,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Pass,
    ast.For,
    ast.Break,
    ast.Continue,
)


def extract(completion, *, argument_factory=None):
    fence = chr(96) * 3
    fences = re.findall(
        fence + r"(?:python|py)?\s*\n(.*?)" + fence, completion, re.S | re.I
    )
    if fences:
        completion = fences[0]
    completion = dedent(completion.strip("\n")).strip()
    if completion.startswith("def "):
        mod = ast.parse(completion)
        if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
            raise ValueError("Expected one verifier function")
        fn = mod.body[0]
        args = fn.args
        completion = "\n".join(ast.unparse(x) for x in fn.body)
        if args.args:
            if (
                argument_factory is None
                or len(args.args) != 1
                or args.posonlyargs
                or args.kwonlyargs
                or args.vararg
                or args.kwarg
            ):
                raise ValueError("Expected a verifier body or one episode argument")
            completion = f"{args.args[0].arg} = {argument_factory}()\n" + completion
    return completion


def compile_patch(src, *, extra_calls=()):
    allowed_calls = API | set(SAFE) | set(extra_calls)
    t = ast.parse("def check():\n" + indent(src, "    "))
    nodes = list(ast.walk(t))
    if len(nodes) > 1100 or not any(isinstance(n, ast.Return) for n in nodes):
        raise ValueError("invalid body")
    owners = set()
    assigned = {}
    for n in nodes:
        if isinstance(n, ast.Assign):
            for target in n.targets:
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, []).append(n.value)
    for name, values in assigned.items():
        if all(
            isinstance(
                v,
                (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp),
            )
            or isinstance(v, ast.Call)
            and isinstance(v.func, ast.Name)
            and v.func.id in ("list", "dict", "set")
            for v in values
        ):
            owners.add(name)

    def method(n):
        return (
            n.attr in METHODS
            or isinstance(n.value, ast.Name)
            and (
                n.value.id == "re"
                and n.attr in REGEX
                or n.value.id in owners
                and n.attr in ("add", "append")
            )
        )

    for n in nodes:
        if type(n) not in NODES:
            raise ValueError("unsupported syntax: " + type(n).__name__)
        if isinstance(n, ast.FunctionDef) and n is not t.body[0]:
            raise ValueError("nested function")
        if isinstance(n, ast.Name) and n.id.startswith("__"):
            raise ValueError("reserved variable")
        if isinstance(n, ast.Constant) and (
            not isinstance(n.value, (str, int, float, bool, type(None)))
            or isinstance(n.value, str)
            and len(n.value) > 600
        ):
            raise ValueError("unbounded literal")
        if isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(
            n.ctx, ast.Store
        ):
            if (
                not isinstance(n, ast.Subscript)
                or not isinstance(n.value, ast.Name)
                or n.value.id not in owners
            ):
                raise ValueError("mutating input")
        if isinstance(n, ast.Attribute) and not method(n):
            raise ValueError("unsupported method " + n.attr)
        if isinstance(n, ast.Call):
            f = n.func
            if not (
                isinstance(f, ast.Name)
                and f.id in allowed_calls
                or isinstance(f, ast.Attribute)
                and method(f)
            ):
                raise ValueError("unsupported call " + ast.unparse(f))
    return compile(t, "<frozen_9b_patch>", "exec")


def lookup(state, path, default=None):
    if not isinstance(path, str) or len(path) > 900:
        return default
    path = re.sub(r"^apps\.", "", path)
    x = state
    for k in path.split("."):
        if not isinstance(x, dict) or k not in x:
            return default
        x = x[k]
    return x


def added(ev, path):
    old = lookup(ev["before"]["apps"], path, []) or []
    cur = lookup(ev["after"]["apps"], path, []) or []
    ids = {r.get("id") for r in old if isinstance(r, dict)}
    return [
        r
        for r in cur
        if isinstance(r, dict) and r.get("id") is not None and r["id"] not in ids
    ]


def texts(ev, contact):
    out = []
    app = ev["after"]["apps"].get("wechat", {})
    old = ev["before"]["apps"].get("wechat", {})
    me = app.get("user", {}).get("wxid")
    for c in app.get("chats", []):
        if c.get("user", {}).get("name") != contact:
            continue
        prev = next((o for o in old.get("chats", []) if o["id"] == c["id"]), {})
        ids = {m.get("id") for m in prev.get("messages", [])}
        out.extend(
            m.get("content", "")
            for m in c.get("messages", [])
            if me
            and m.get("senderId") == me
            and m.get("type") == "text"
            and m.get("id") not in ids
        )
    return out


def num_in(s, v):
    try:
        n = Decimal(str(v))
    except ArithmeticError:
        return False
    return any(
        Decimal(x) == n
        for x in re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?(?![\d.])", str(s))
    )
