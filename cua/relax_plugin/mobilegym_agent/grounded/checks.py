import ast, json, re, unicodedata
from .runtime import body


def norm(x):
    return "".join(unicodedata.normalize("NFKC", str(x)).split())


def parts(x):
    if isinstance(x, (dict, list)):
        yield json.dumps(x, ensure_ascii=False, separators=(",", ":"))
        if isinstance(x, dict):
            yield ",".join(f"{k}:{v}" for k, v in x.items())
        if (
            isinstance(x, list)
            and x
            and all(isinstance(z, (str, int, float)) for z in x)
        ):
            for sep in ("、", ",", "，", ";", "；", " / "):
                yield sep.join(map(str, x))
        for val in (x.values() if isinstance(x, dict) else x):
            yield from parts(val)
    else:
        yield str(x)


def matches(quote, x):
    if (
        isinstance(quote, str)
        and quote.strip().startswith(("[", "{"))
        and isinstance(x, (dict, list))
    ):
        try:
            if ast.literal_eval(quote) == x:
                return True
        except (SyntaxError, ValueError, TypeError):
            pass
    q = norm(quote)
    return bool(q) and any(q in norm(a) for a in parts(x))


def parse(raw):
    txt = raw.strip().strip(chr(96)).removeprefix("json").strip()
    try:
        data = json.loads(txt)
    except ValueError:
        try:
            data = json.JSONDecoder().raw_decode(txt[txt.index("[") :])[0]
        except (ValueError, IndexError):
            return None
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), None)
    if not isinstance(data, list):
        return None
    if data and isinstance(data[0], str):
        data = [data]
    return data


def source(q, v):
    return q["查询事实"][q["实际结果"][v]["事实表"]]


def task_literal(q, cl):
    return (
        bool(re.search("只发|仅发|只写|仅写|逐字|正文写「|原文", q["原题"]))
        or any(c.isdigit() for c in cl)
        or bool(re.search("各.{0,8}一条|共.{0,6}条", cl))
    )


def static_problem(raw, b, q):
    # A queried leaf value from these runs cannot be embedded directly as a substitute for its lookup.
    if not b["sources"]:
        return ""
    code = ast.parse(
        "def _check():\n" + "\n".join("    " + l for l in body(raw).splitlines())
    )
    constants = {
        n.value
        for n in ast.walk(code)
        if isinstance(n, ast.Constant) and type(n.value) in (str, int, float)
    }
    names = q["字段含义"]
    forced = set()
    for r in q["查询事实"].values():
        for k in b["sources"]:
            value = r.get(k)
            if (
                type(value) in (str, int, float)
                and re.fullmatch(r"-?\d+(?:\.\d+)?", str(value))
                and len(str(value)) >= 2
            ):
                if str(value) not in q["原题"] and str(value) not in names.get(k, ""):
                    forced.add(str(value))
    return "hardcoded_query_value" if any(str(c) in forced for c in constants) else ""
