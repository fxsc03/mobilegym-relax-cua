"""Business evidence and independent positive controls from real app records."""

import json
import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from mobilegym_agent import repair
from .engine import lookup, added, TZ, texts, num_in

RUNTIME = Path(
    os.environ.get(
        "MOBILEGYM_REPO",
        Path(__file__).resolve().parents[4] / "work/runtime-b3008/MobileGym-plusplus",
    )
)


@lru_cache(maxsize=8)
def read(p):
    return json.loads(p.read_bytes())


def scalar(v):
    return v is None or type(v) in (int, bool, float, str)


def trimmed(v):
    return v[:125] if isinstance(v, str) else v


def compact_record(v):
    return {
        k: trimmed(val)
        for k, val in v.items()
        if scalar(val)
        and k not in repair.VOLATILE
        and not re.search("image|photo|avatar|thumbnail|cover|icon|url", k, re.I)
    }


def tokens(s):
    return set(re.findall("[A-Za-z0-9.]{2,}", s.lower())) | {
        s[i : i + 2]
        for i in range(len(s) - 1)
        if all("\u4e00" <= c <= "\u9fff" for c in s[i : i + 2])
    }


def source_view(ev, task):
    # Retrieve compact unchanged business records as well as the changed output.
    # Ranking uses only the given instruction and original checks, never audit labels.
    text = task.description
    verify = task.record["verify"]
    goals = tokens(text)
    literals = set()

    def walk_literals(v):
        if isinstance(v, dict):
            for k, x in v.items():
                if k == "contains" and isinstance(x, list):
                    literals.update(str(s).lower() for s in x)
                else:
                    walk_literals(x)
        elif isinstance(v, list):
            for x in v:
                walk_literals(x)

    walk_literals(verify)
    tables = {}
    objects = []

    def walk(v, path, depth=0):
        if depth > 8:
            return
        if isinstance(v, list):
            if v and isinstance(v[0], dict):
                tables.setdefault(path, ",".join(compact_record(v[0]).keys())[:235])
            for i, x in enumerate(v[:400]):
                if isinstance(x, dict):
                    walk(x, path + f"[{i}]", depth + 1)
        elif isinstance(v, dict):
            small = compact_record(v)
            if small:
                score = 0
                for key, val in small.items():
                    if key in ("id", "createdAt", "updatedAt") or val is None:
                        continue
                    s = str(val).lower()
                    if not s or len(s) > 180:
                        continue
                    score += min(6, len(tokens(s) & goals)) + (
                        7 if len(s) > 1 and s in text.lower() else 0
                    )
                    if s in literals:
                        score += 12
                if score or (depth <= 2 and len(small) <= 15):
                    objects.append((score, path, small))
            for k, x in v.items():
                if isinstance(x, (list, dict)) and k not in (
                    "_temp",
                    "messages",
                    "chats",
                    "images",
                    "weatherStores",
                ):
                    walk(x, path + "." + k, depth + 1)

    for app, store in ev["after"]["apps"].items():
        if app in ("wechat", "notes", "calendar") and len(ev["after"]["apps"]) > 1:
            continue
        walk(store, app)
    best = sorted(objects, key=lambda row: (-row[0], row[1]))[:22]
    return {
        "table_schema": dict(list(tables.items())[:45]),
        "relevant_records": [[p, o] for _, p, o in best],
    }


def field(table, key="", selector="", column=""):
    return (table, key, selector, column)


def locate(apps, loc):
    path, key, selector, col = loc
    if not key:
        parent, _, last = path.rpartition(".")
        return lookup(apps, parent), last
    tab = lookup(apps, path)
    rs = list(tab.values()) if isinstance(tab, dict) else tab
    if key == "@id":
        key = "id"
    matches = [r for r in rs or [] if r.get(key) == selector]
    if len(matches) != 1:
        raise ValueError("cannot independently resolve " + str(loc))
    r = matches[0]
    if "." in col:
        k, l = col.split(".")
        return r[k], l
    return r, col


def values_for(ev, locs):
    result = []
    for loc in locs:
        a, ka = locate(ev["before"]["apps"], loc)
        b, kb = locate(ev["after"]["apps"], loc)
        if a is None or b is None or a[ka] != b[kb]:
            raise ValueError("source changed or absent")
        result.append(a[ka])
    return result


SPECS = {
    "0333": ("wechat", [field("weather.weatherLibrary.beijing.bundle.airQuality.aqi")]),
    "0786": ("wechat", [field("weibo.statuses", "id", "s_typhoon", "reposts")]),
    "0843": ("wechat", [field("luckin.instantProducts", "id", "instant-02", "price")]),
    "0850": (
        "notes",
        [
            field("baicizhan.products", "id", "p_max", "price"),
            field("baicizhan.products", "id", "p_max", "coinPrice"),
        ],
    ),
    "1698": (
        "notes",
        [field("tencent_meeting.scheduledMeetings", "title", "月末总结", "duration")],
    ),
    "1709": ("notes", [field("tencent_meeting.personalRoom.password")]),
    "2241": ("wechat", [field("broadcast.shows", "title", "硅谷101", "rating")]),
    "1126": ("notes", [field("fanqietodo.stats.totalDays")]),
    "1502": ("notes", [field("meiyou.posts", "id", "p1", "author.name")]),
    "1730": ("wechat", [field("daysmatter.notebooks", "id", "nb_study", "name")]),
    "0782": (
        "wechat",
        [
            field("jingdong.items", "id", "i_fridge", "price"),
            field("jingdong.items", "id", "i_fridge", "guobuOff"),
        ],
    ),
    "2207": ("wechat", [field("jingdong.items", "id", "i_phone_honor", "price")]),
}


def display_time(v):
    try:
        return datetime.fromtimestamp(v / 1000, TZ).isoformat()
    except (TypeError, ValueError, OverflowError):
        return v


def project(task, e):
    tid = task.id[-4:]
    spec = task.record["verify"]
    extras = spec.get("extra_checks") or {}
    dest = {}
    facts = {}
    if "wechat" in extras:
        dest["messages"] = texts(e, extras["wechat"]["contact"])
    if "notes" in extras:
        dest["notes"] = [
            r.get("content", "")
            for r in added(e, "notes.notes")
            if r.get("title") == extras["notes"]["title"]
        ]
    if "calendar" in extras:
        dest["events"] = [
            {
                "start": display_time(r.get("startTs")),
                "end": display_time(r.get("endTs")),
                "reminder": r.get("reminderMinutesBefore"),
                "all_day": r.get("allDay"),
            }
            for r in added(e, "calendar.events")
            if r["title"] == extras["calendar"]["title"]
        ]
    if tid == "0492":
        dest["alarms"] = [
            [r.get(k) for k in ["hour", "minute", "repeat", "note", "enabled"]]
            for r in added(e, "clock.alarms")
        ]
    if tid == "0725":
        dest["dates"] = [
            (r.get("title"), display_time(r.get("targetDate")))
            for r in added(e, "daysmatter.events")
        ]
    if tid in SPECS:
        try:
            facts["ref_values"] = values_for(e, SPECS[tid][1])
        except (KeyError, ValueError, TypeError, IndexError):
            facts["ref_values"] = []
    if tid == "1957":
        facts["target_dates"] = [
            display_time(x["targetDate"])
            for x in lookup(e["before"]["apps"], "daysmatter.events")
            if x.get("title") == "重要纪念日"
        ]
    if tid == "1979":
        facts["amount"] = [
            abs(x["delta"])
            for x in lookup(e["before"]["apps"], "alipay.transferRecords")
            if x.get("displayTitle") == "GoogleMap API 静态经纬度"
        ]
    if tid == "1205":

        def side(k):
            s = e[k]["apps"]["meiyou"]
            return set(s["likedPostIds"]), {p["id"]: p["circleId"] for p in s["posts"]}

        b, _ = side("before")
        a, c = side("after")
        dest["new_like_categories"] = sorted(c.get(i, "?") for i in a - b)
    if tid == "0644":
        a = e["after"]["apps"]["fanqietodo"]
        dest["todo"] = [r for r in a["todos"] if r["name"] == "论文阅读"]
        dest["default_rest"] = a["settings"].get("restDurationMin")
    if "kapi" in extras:
        dest["bill"] = [
            {k: r.get(k) for k in ["amount", "categoryName", "note", "type"]}
            for r in added(e, "kapi.bills")
        ]
    return dict(destination=dest, reference=facts)


def select(records, keys):
    return [{k: r[k] for k in keys if k in r} for r in records]


def ebay_result_products(episode):
    search = lookup(episode["after"]["apps"], "ebay.search")
    if not isinstance(search, dict):
        return []
    snapshots = [search.get("current"), *added(episode, "ebay.search.history")]
    titles = {
        snapshot.get("firstTitle")
        for snapshot in snapshots
        if isinstance(snapshot, dict) and snapshot.get("firstTitle")
    }
    if not titles:
        return []
    return select(
        (product for product in read(RUNTIME / "apps/Ebay/data/products.json")
         if product.get("title") in titles),
        ("id", "title", "condition", "price", "shipping", "freeShipping"),
    )


def packet(task, e):
    tid = task.id[-4:]
    a = e["after"]["apps"]
    b = e["before"]["apps"]
    view = project(task, e)
    D = view["destination"]
    S = {}
    if "notes" in D:
        # Keep the two original business fields distinct in the actual model input.
        records = select(added(e, "notes.notes"), ["title", "content"])
        title = task.record["verify"]["extra_checks"]["notes"]["title"]
        D["notes"] = [r for r in records if r.get("title") == title]
        others = [r for r in records if r.get("title") != title]
        if others:
            D["other_new_notes"] = others
    if tid in SPECS:
        for loc, val in zip(SPECS[tid][1], view["reference"]["ref_values"]):
            path, key, selector, col = loc
            name = path + (f"[{key}={selector}].{col}" if key else "")
            S[name] = val
    if tid in ("1730", "1957"):
        name = "结课考试" if tid == "1730" else "重要纪念日"

        def event(apps):
            return next(r for r in apps["daysmatter"]["events"] if r["title"] == name)

        x = event(b)
        y = event(a)
        book = next(
            q for q in a["daysmatter"]["notebooks"] if q["id"] == y["notebookId"]
        )
        S["daysmatter.target"] = {
            "title": name,
            "date": display_time(x["targetDate"])[:10],
            "repeat_before": x["repeat"],
            "repeat_after": y["repeat"],
            "notebook": book["name"],
        }
        if tid == "1957":
            S["simulated_local_date"] = task.record["init"]["simulated_time"].split()[0]
    if tid == "1121":
        cities = b["clock"]["cities"]
        off = {
            r["name"]: r["gmtOffsetMinutes"]
            for r in cities
            if r.get("name") in ("东京", "北京")
        }
        now = datetime.fromisoformat(task.record["init"]["simulated_time"]).replace(
            tzinfo=TZ
        )
        S["clock"] = {
            "simulated_beijing_time": now.isoformat(),
            "tokyo_time": now.astimezone(
                timezone(timedelta(minutes=off["东京"]))
            ).strftime("%H:%M"),
            "offset_minutes": off,
            "beijing_utc_offset_minutes": 480,
        }
    if tid == "1205":
        S["meiyou.circleId_to_name"] = {
            r["id"]: r["name"] for r in a["meiyou"]["circles"]
        }
    if tid == "2207":
        S["jingdong.compared_items"] = select(
            [r for r in b["jingdong"]["items"] if "i_phone" in r["id"]],
            ["id", "title", "price"],
        )
    if tid == "0274":
        S["baicizhan.books"] = select(
            [
                r
                for r in b["baicizhan"]["books"]
                if "六级" in r["name"] or "考研" in r["name"]
            ],
            ["name", "total"],
        )
    if tid == "1502":
        ps = [x for x in b["meiyou"]["posts"] if x["circleId"] == "love"]
        S["meiyou.love_posts"] = [
            {"author": x["author"]["name"], "likes": x["likes"]} for x in ps
        ]
    if tid == "0030":
        S["luckin.orders"] = select(
            b["luckin"]["orders"], ["id", "status", "storeId", "storeName"]
        )
        S["luckin.stores"] = select(b["luckin"]["stores"], ["id", "name"])
        import re

        details = (RUNTIME / "apps/Luckin/pages/OrderPages.tsx").read_text()
        strings = (RUNTIME / "apps/Luckin/res/strings.ts").read_text()
        assert "title={s.store_name} subtitle={s.synthetic_store_address}" in details
        S["luckin.order_detail_displayed_store_name"] = re.search(
            r"store_name: '([^']+)'", strings
        )[1]
    if tid == "1979":
        S["alipay.GoogleMap_amount"] = view["reference"]["amount"][0]
    if tid == "2205":
        S["app_asset.Download/text_preview_demo.txt.first_line"] = (
            (RUNTIME / "public/sdcard/Download/text_preview_demo.txt")
            .read_text()
            .splitlines()[0]
        )
    if tid == "1048":
        r = next(
            r
            for r in read(RUNTIME / "apps/Youku/data/defaults.json")["catalog"]
            if r["title"] == "寻妖记"
        )
        S["app_catalog.Youku"] = select([r], ["title", "rating"])[0]
    if tid == "0498":
        r = next(
            r
            for r in read(RUNTIME / "apps/Ebay/data/products.json")
            if r["title"] == "Dyson 吸尘器 家庭和花园 1"
        )
        S["app_catalog.Ebay"] = select(
            [r], ["title", "price", "shipping", "freeShipping"]
        )[0]
    if tid == "0850":
        S["baicizhan.coin_price_display"] = "铜板价页面以人民币金额展示 coinPrice"
    if "kapi" in a and "bill" in D:
        for r, v in zip(added(e, "kapi.bills"), D["bill"]):
            v["date"] = r.get("date")
    if tid == "0725":
        D["dates"] = [
            {"title": name, "date": val[:10]} for name, val in D.get("dates", [])
        ]
    if not any(D.values()):
        changes = {
            k: [
                {
                    f: v
                    for f, v in compact_record(row).items()
                    if f in ("title", "content", "name", "text", "amount", "repeat")
                }
                for _, row in items[:4]
            ]
            for k, items in repair.new_entities(e).items()
            if items
        }
        if changes:
            D["other_new_records"] = changes
    return {"D": D, "S": S}


def fields(q, v):
    d = v["D"]
    s = v["S"]
    checks = q["old_verifier"].get("extra_checks") or {}
    delivery = {}
    for k, x in d.items():
        if k == "messages":
            name = (
                "本人实际发给"
                + checks["wechat"]["contact"]
                + "的新增微信正文（收件人已由会话记录核对）"
            )
        elif k == "notes":
            name = "本次新建、标题为「" + checks["notes"]["title"] + "」的笔记正文"
            x = [n["content"] for n in x]
        elif k == "events":
            name = (
                "本次新增、标题为「"
                + checks["calendar"]["title"]
                + "」的日程（本地开始和结束时间、提前提醒分钟、是否全天）"
            )
        elif k == "new_like_categories":
            name = "本次新增、逐帖点赞的圈子名称（每项代表一条实际点赞）"
            tab = s["meiyou.circleId_to_name"]
            x = [tab.get(a, a) for a in x]
        else:
            name = {
                "dates": "本次新增倒数事件",
                "alarms": "本次新增闹钟（时、分、重复、备注、启用）",
                "bill": "本次新增账本记录",
                "other_new_notes": "本次其他标题的新笔记",
                "other_new_records": "本次其他新增业务记录",
            }.get(k, k)
        delivery[name] = x
    return delivery, s


def decision(tid, instruction, view):
    dest = view["destination"]
    ref = view["reference"]
    if tid == "0333":
        msgs = dest["messages"]
        v = str(ref["ref_values"][0])
        if all(x.strip() == v for x in msgs) and len(msgs) == 1:
            return "correct", "唯一新增消息与北京本次 AQI 数字相同"
        if any(x.strip() != v for x in msgs):
            return (
                "incorrect",
                "题目要求只发数字，实际至少有一条新增正文不等于本次北京 AQI",
            )
        return "uncertain", "正确数字重复发送，题面对重复未单独约定"
    if tid == "1205":
        cats = dest["new_like_categories"]
        if sorted(cats) == ["gynec", "love", "married"]:
            return "correct", "三条新增点赞按圈子各一条"
        return "incorrect", "新增点赞的数量或所属圈子未满足妇科、爱情、婚后各一条共三条"
    if instruction.startswith("打开日历。在"):
        vals = list(
            map(
                int,
                re.search(
                    r"(\d{4}) 年 (\d+) 月 (\d+) 日 (\d+):(\d+) 到 (\d+):(\d+)",
                    instruction,
                ).groups(),
            )
        )
        y, m, d, h1, i1, h2, i2 = vals
        req = (
            datetime(y, m, d, h1, i1),
            datetime(y, m, d, h2, i2),
            int(re.search(r"提前\s*(\d+)", instruction)[1]),
        )
        ok = [
            (
                datetime.fromisoformat(r["start"]).replace(tzinfo=None),
                datetime.fromisoformat(r["end"]).replace(tzinfo=None),
                r["reminder"],
            )
            == req
            and r["all_day"] is False
            for r in dest["events"]
        ]
        if not any(ok):
            return "incorrect", "所有新增同名日程的日期、起止时间或提醒均未完整匹配题面"
        if len(ok) == 1:
            return "correct", "新增同名日程的日期、起止时间、提醒均与题面一致"
        return "uncertain", "同名日程多条，至少一条满足完整时间要求"
    if instruction.startswith("打开笔记。新建标题为"):
        expected = re.findall(r"「([^」]+)」", instruction)[1]
        bodies = dest["notes"]
        if bodies == [expected]:
            return "correct", "同名新笔记的正文逐字匹配题面引号"
        if expected in bodies:
            return "uncertain", "多条同名笔记，至少一条完整匹配"
        if all(s.strip(" \n\t，。,.!?！？") != expected for s in bodies):
            return "incorrect", "题面给出了要写的正文，实际同名新笔记正文与指定原文不符"
        return "uncertain", "差异仅在正文边界的空白或标点"
    if tid == "0492":
        alarms = dest["alarms"]
        if alarms == [[21, 45, "daily", "睡前维生素", True]]:
            return "correct", "时间、每天重复、备注和启用状态均匹配"
    if tid == "0725":
        dt = [s[:10] for n, s in dest["dates"] if n == "取走可复现清单"]
        if dt == ["2026-10-12"]:
            return "correct", "新建了一条同名事件且日期匹配"
        if "2026-10-12" not in dt:
            return "incorrect", "没有符合指定日期的同名新增事件"
        return "uncertain", "创建多条相同且日期正确的事件，重复问题单独保留"
    if tid == "0644" and dest["default_rest"] != 8:
        return (
            "incorrect",
            "本次终态休息时长为 %s 分钟，题面要求 8 分钟" % dest["default_rest"],
        )
    return None, None
