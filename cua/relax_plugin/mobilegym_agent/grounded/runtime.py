"""Execute generated, task-scoped denial checks on real business fields only."""

import ast, re, signal, types
from contextlib import contextmanager
from . import engine as execute

execute.NODES += (ast.Try, ast.ExceptHandler, ast.AugAssign, ast.BitOr)
execute.METHODS.update({"extend", "group", "groups", "index"})
execute.REGEX.update({"escape", "finditer"})
execute.SAFE.update(
    ValueError=ValueError,
    TypeError=TypeError,
    IndexError=IndexError,
    KeyError=KeyError,
    map=map,
    filter=filter,
    range=range,
)


def body(raw):
    try:
        return execute.extract(raw)
    except ValueError:
        ticks = chr(96) * 3
        f = re.findall(ticks + r"(?:python|py)?\s*\n(.*?)" + ticks, raw, re.S | re.I)
        tree = ast.parse((f[0] if f else raw).strip())
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            raise
        fn = tree.body[0]
        if (
            [x.arg for x in fn.args.args] != ["delivery", "refs"]
            or fn.decorator_list
            or fn.args.defaults
        ):
            raise
        return "\n".join(ast.unparse(x) for x in fn.body)


def program(raw):
    b = body(raw)
    b = "\n".join(line for line in b.splitlines() if line.strip() != "import re")
    return execute.compile_patch("delivery=get('delivery')\nrefs=get('refs')\n" + b)


class ReadMap(dict):
    def __init__(self, val, trace, root=False):
        self.trace = trace
        self.root = root
        super().__init__((k, guard(v, trace)) for k, v in val.items())

    def __getitem__(self, k):
        if not super().__contains__(k):
            self.trace["missing"] = True
            raise KeyError(k)
        if self.root:
            self.trace["sources"].add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        return self[k]

    def items(self):
        if self.root:
            self.trace["sources"].update(super().keys())
        return super().items()

    def values(self):
        if self.root:
            self.trace["sources"].update(super().keys())
        return super().values()


class ReadList(list):
    def __init__(self, val, trace, is_delivery=False):
        self.trace = trace
        self.is_delivery = is_delivery
        super().__init__(guard(x, trace) for x in val)

    def mark(self):
        if self.is_delivery:
            self.trace["read"] = True

    def __iter__(self):
        self.mark()
        return super().__iter__()

    def __getitem__(self, k):
        self.mark()
        return super().__getitem__(k)

    def __len__(self):
        self.mark()
        return super().__len__()

    def count(self, k):
        self.mark()
        return super().count(k)

    def __contains__(self, k):
        self.mark()
        return super().__contains__(k)

    def __eq__(self, other):
        self.mark()
        return super().__eq__(other)

    def __ne__(self, other):
        self.mark()
        return super().__ne__(other)


def guard(x, tr):
    if isinstance(x, dict):
        return ReadMap(x, tr)
    if isinstance(x, list):
        return ReadList(x, tr)
    return x


@contextmanager
def execution_deadline():
    def alarm(*_):
        raise TimeoutError("Verifier exceeded the 0.4-second execution budget")

    prev = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, 0.4)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)


def run_checked(code, bindings):
    ns = {
        "__builtins__": {},
        **execute.SAFE,
        "re": types.SimpleNamespace(**{k: getattr(re, k) for k in execute.REGEX}),
        "number_in": execute.num_in,
        **bindings,
    }
    with execution_deadline():
        exec(code, ns)
        return ns["check"]()


def apply(code, delivery, refs, task_literal):
    if not isinstance(delivery, list) or any(v is None for v in refs.values()):
        return None, "field_absent"
    trace = {"read": False, "sources": set(), "missing": False}
    env = {
        "delivery": ReadList(delivery, trace, True),
        "refs": ReadMap(refs, trace, True),
    }
    try:
        idx = run_checked(code, {"get": env.__getitem__})
        if trace["missing"]:
            return None, "field_absent"
        if idx is None:
            return None, "keep" if trace["read"] else "abstain"
        if type(idx) != int:
            return None, "invalid_return"
        if not trace["read"]:
            return None, "unread_delivery"
        if refs and not trace["sources"] and not task_literal:
            return None, "unread_reference"
        if idx == -1 and not delivery:
            return idx, "reject"
        if not 0 <= idx < len(delivery):
            return None, "invalid_index"
        return idx, "reject"
    except Exception as exc:
        return None, (
            "field_absent" if trace["missing"] else "error_" + type(exc).__name__
        )
