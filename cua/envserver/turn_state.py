"""Capture the business data immediately before and after a phone action."""

from collections import Counter
from datetime import datetime
import json
import logging
import re
from zoneinfo import ZoneInfo


LOG = logging.getLogger(__name__)
TIMEZONE = ZoneInfo("Asia/Shanghai")
# Include durable side effects even when the old verifier only checks one path.
EXTRA_PATHS = {
    "calendar": {"events"},
    "clock": {"alarms"},
    "daysmatter": {"events", "notebooks", "widgetEventId"},
    "dida": {"tasks", "lists"},
    "kapi": {"bills"},
    "luckin": {"cart", "instantCart", "orders"},
    "map": {"settings", "searchHistory"},
    "maoyan": {"wishMovies", "wishShows", "orders"},
    "notes": {"notes", "todos"},
    "tencentvideo": {"chasing", "favorites"},
    "wechat": {"chats", "user"},
    "weibo": {"chats"},
}
OMIT_FIELD = re.compile(
    r"^(?:createdAt|updatedAt|lastActiveAt|image|photo|avatar|thumbnail|cover|icon|poster)(?:Url)?$",
    re.IGNORECASE,
)
STATE = """paths => {
    const apps = window.__SIM__?.getState?.()?.apps;
    if (!apps) return null;
    const selected = {};
    for (const [app, fields] of Object.entries(paths)) {
        const store = apps[app];
        if (store) selected[app] = Object.fromEntries(fields.filter(k => k in store).map(k => [k, store[k]]));
    }
    return JSON.stringify(selected);
}"""


def paths_for(task):
    expected = task.record.get("verify", {}).get("expected_changes", [])
    paths = {app: set(EXTRA_PATHS.get(app, ())) for app in task.apps}
    for path in expected:
        source, _, rest = path.partition(".")
        app, _, field = rest.partition(".")
        name = re.split(r"[.\[]", field, maxsplit=1)[0]
        if source == "apps" and app in paths and name and not name.startswith("_"):
            paths[app].add(name)
    return {app: sorted(names) for app, names in paths.items() if names}


def compact(value):
    if isinstance(value, dict):
        return {
            k: datetime.fromtimestamp(v / 1000, TIMEZONE).strftime("%Y-%m-%d %H:%M:%S")
            if k in {"date", "startTs", "endTs", "targetDate", "dueTs"}
            and type(v) is int and 10**12 <= v < 10**13 else compact(v)
            for k, v in value.items()
            if not OMIT_FIELD.match(k)
        }
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, str) and value.startswith("data:image/"):
        return "<image>"
    return value


def _messages(app, store):
    rows = []
    me = (store.get("user") or {}).get("wxid")
    for chat in store.get("chats", ()):
        contact = chat.get("name") if app == "weibo" else (chat.get("user") or {}).get("name")
        for msg in chat.get("messages", ()):
            own = msg.get("fromMe") if app == "weibo" else bool(me) and msg.get("senderId") == me
            text = msg.get("text") if app == "weibo" else msg.get("content")
            if own and isinstance(text, str) and msg.get("type") != "time":
                rows.append({"id": f"{chat.get('id')}/{msg.get('id')}", "contact": contact, "text": text})
    return rows


def project(apps, paths):
    view = {}
    for app, fields in paths.items():
        store = apps.get(app) or {}
        for name in fields:
            if name not in store:
                continue
            if app in {"wechat", "weibo"} and name == "chats":
                view[f"{app}.messages"] = _messages(app, store)
            elif app == "map" and name == "settings":
                settings = store[name]
                if isinstance(settings, dict) and "navigation" in settings:
                    view["map.settings.navigation"] = compact(settings["navigation"])
            else:
                view[f"{app}.{name}"] = compact(store[name])
    return view


def _index(rows):
    result = {}
    counts = Counter()
    for row in rows:
        if not isinstance(row, dict):
            return None
        key = next((row[k] for k in ("id", "contentId", "productId") if isinstance(row.get(k), (str, int))), None)
        if key is None:
            return None
        key = str(key)
        if row.get("spec") is not None:
            key += "/" + json.dumps(row["spec"], ensure_ascii=False, sort_keys=True)
        counts[key] += 1
        result[(key, counts[key])] = row
    return result


def changes(before, after):
    output = []
    # An app that only appeared after navigation has no known pre-action state.
    for path in sorted(before.keys() & after.keys()):
        left, right = before[path], after[path]
        if left == right:
            continue
        if isinstance(left, list) and isinstance(right, list):
            old, new = _index(left), _index(right)
            if old is not None and new is not None:
                for key in sorted(old.keys() | new.keys()):
                    a, b = old.get(key), new.get(key)
                    if a != b:
                        label = key[0] if key[1] == 1 else f"{key[0]}#{key[1]}"
                        output.append({"path": path, "key": label, "before": a, "after": b})
                continue
        output.append({"path": path, "before": left, "after": right})
    return output


async def capture(env, paths):
    try:
        data = await env.page.evaluate(STATE, paths)
        return None if data is None else project(json.loads(data), paths)
    except Exception as error:
        LOG.warning("Unable to capture state for turn credit: %s", error)
        return None


def context(task, initial_state, paths):
    from mobilegym_agent.grounded.evidence import source_view

    apps = {app: initial_state["apps"][app] for app in task.apps if app in initial_state["apps"]}
    snapshot = project(apps, paths)
    # Include representative pre-existing records rather than full app stores.
    initial = {
        path: {"records": value[:8], "count": len(value)} if isinstance(value, list) else value
        for path, value in snapshot.items()
    }
    return {
        "initial": initial,
        "facts": {
            "simulated_time": task.record.get("init", {}).get("simulated_time"),
            "relevant_records": source_view({"after": {"apps": apps}}, task)["relevant_records"],
        },
    }
