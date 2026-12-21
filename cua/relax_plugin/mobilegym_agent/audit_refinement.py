"""Alternative verifier diagnosis prompts and probes for paired GRPO experiments."""

import copy


def refine(prompt, mode, task, episodes):
    from mobilegym_agent import repair

    if mode == "compact":
        # Preserve the ordering and multiplicity of every original episode.
        distinct = {}
        for i, row in enumerate(prompt["episodes"], 1):
            key = repair.canonical(row)
            if key not in distinct:
                distinct[key] = {**row, "episode_numbers": []}
            distinct[key]["episode_numbers"].append(i)
        packed = list(distinct.values())
        if len(repair.canonical(packed)) < len(repair.canonical(prompt["episodes"])):
            prompt["episodes"] = packed
        return

    bound = repair.expected_rules(task)
    bound.pop("wechat.messages.content", None)
    literal = repair.wechat_literal(task)
    if literal:
        bound["wechat.messages.content"] = literal[0]

    if mode == "focused":
        # An independently unbindable proposal cannot pass the admission gate.
        prompt["single_field_probes"] = [p for p in prompt["single_field_probes"] if p["field"] in bound]
    elif mode == "targeted":
        known = set(prompt["candidate_fields"])
        for field in sorted(set(bound) - known):
            path, key = field.rsplit(".", 1)
            selector = {"recipient": literal[1]} if field == "wechat.messages.content" else {}
            for ev in episodes:
                if ev is None or ev["raw_reward"] != 1:
                    continue
                matches = repair.eligible_rows(ev, path, task, selector)
                if len(matches) != 1:
                    continue
                original = matches[0][0].get(key)
                if type(original) is not type(bound[field]):
                    continue
                replacements = [repair.mutated_value(original, key)]
                if field in {"notes.notes.content", "wechat.messages.content"}:
                    replacements.append("不是" + original)
                changed = copy.deepcopy(ev)
                target = repair.eligible_rows(changed, path, task, selector)[0][0]
                for v in replacements:
                    target[key] = v
                    if v != original and repair.baseline(changed, task):
                        prompt["single_field_probes"].append({
                            "field": field, "before": original, "after": v, "old_reward": 1,
                        })
                        break
                else:
                    continue
                break
    else:
        raise ValueError(f"Unknown audit refinement: {mode}")
    prompt["candidate_fields"] = sorted({p["field"] for p in prompt["single_field_probes"]})
