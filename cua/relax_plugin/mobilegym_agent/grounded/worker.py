"""Batch frozen verifier calls and replay their patches."""

import json
import logging
import os
import time

import torch
from mobilegym_agent import repair
from mobilegym_agent.rollout_records import atomic_json
from mobilegym_agent.turn_credit import SYSTEM as TURN_CREDIT_SYSTEM
from .online import run_request
from .prompts import (
    AUTHOR, DIAG, DIRECT, DIRECT_EXECUTION_RETRY, DIRECT_RETRY, NATIVE, NATIVE_RETRY,
    STRUCTURED, STRUCTURED_RETRY,
)

LOG = logging.getLogger(__name__)
JSON_PATCH_STAGES = {"native", "native_retry", "structured", "structured_retry"}
NATIVE_JSON_LIMIT = 1024


def _turn_request(request):
    response = yield "turn_credit", request["prompt"]
    return response


@torch.inference_mode()
def _generate(model, tokenizer, inputs, output_limit):
    tensor = tokenizer.pad([{"input_ids": ids} for ids in inputs], padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**tensor, do_sample=False, max_new_tokens=output_limit, pad_token_id=tokenizer.pad_token_id)
    return list(out[:, tensor.input_ids.shape[1]:].cpu())


def _generate_shared(model, tokenizer, inputs, output_limit):
    started = time.monotonic()
    try:
        model.to("cuda")
        result = _generate(model, tokenizer, inputs, output_limit)
    except torch.cuda.OutOfMemoryError:
        result = None
    finally:
        model.to("cpu")
        torch.cuda.empty_cache()
    if result is not None:
        print(f"CUDA repair: {len(inputs)} prompt(s), {time.monotonic() - started:.1f}s, "
              f"{torch.cuda.memory_allocated()} bytes allocated after offload", flush=True)
        return result
    # No GPU exception traceback or activations survive into the retry.
    if len(inputs) == 1:
        LOG.warning("One repair prompt exceeded available VRAM; replaying the same prompt on CPU")
        return _generate(model, tokenizer, inputs, output_limit)
    middle = len(inputs) // 2
    LOG.warning("Retrying a repair batch of %d as two smaller CUDA batches", len(inputs))
    return (_generate_shared(model, tokenizer, inputs[:middle], output_limit)
            + _generate_shared(model, tokenizer, inputs[middle:], output_limit))


def serve(queue, tokenizer, model, *, share_gpu=False):
    tokenizer.padding_side = "left"
    root = queue.parent
    systems = {
        "native": NATIVE,
        "native_retry": NATIVE_RETRY,
        "structured": STRUCTURED,
        "structured_retry": STRUCTURED_RETRY,
        "direct": DIRECT,
        "direct_retry": DIRECT_RETRY,
        "diagnose": DIAG,
        "format": DIAG + " 仅返回完整JSON数组，直接复制字段和值；解释限12字。",
        "author": AUTHOR,
        "retry": AUTHOR + " 上次执行出错，纠正接口或语法，压缩为15行内。",
        "turn_credit": TURN_CREDIT_SYSTEM,
    }
    capacity = 8 if os.environ.get("MOBILEGYM_TURN_CREDIT") == "1" else 4
    pending = {}
    done = set()

    def advance(path, value=None):
        try:
            job = pending[path]["job"]
            pending[path]["call"] = next(job) if value is None else job.send(value)
        except StopIteration as result:
            atomic_json(path.with_suffix(".response"), result.value)
            pending.pop(path)
            done.add(path)
        except Exception as exc:
            LOG.exception("grounded review failed for %s", path.name)
            atomic_json(
                path.with_suffix(".response"), {"error": f"{type(exc).__name__}: {exc}"}
            )
            pending.pop(path, None)
            done.add(path)

    while not (root / "STOP").exists():
        for path in sorted(queue.glob("*.request")):
            if len(pending) >= capacity:
                break
            if len(pending) >= 4 and not path.name.startswith("turn-"):
                continue
            if path in done or path in pending:
                continue
            if path.with_suffix(".response").exists():
                done.add(path)
                continue
            req = json.loads(path.read_bytes())
            job = _turn_request(req) if req.get("kind") == "turn_credit" else run_request(root, req)
            pending[path] = {"job": job}
            advance(path)
        if not pending:
            time.sleep(0.35)
            continue
        batches = {}
        for path in list(pending):
            stage, payload = pending[path]["call"]
            is_patch_retry = stage in ("direct_retry", "native_retry", "structured_retry")
            native = stage in JSON_PATCH_STAGES
            system = systems[stage]
            if stage == "direct_retry" and "failing_env_examples" in payload:
                system = DIRECT_EXECUTION_RETRY
            cache_key = [stage, system, payload]
            if native:
                cache_key.extend(["native_json", NATIVE_JSON_LIMIT])
            cache = (
                root
                / "grounded/model-cache"
                / (repair.digest(cache_key) + ".json")
            )
            if cache.exists():
                advance(path, json.loads(cache.read_bytes()))
                continue
            messages = [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(
                        payload, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            ]
            tokens = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )["input_ids"]
            input_limit = 18432 if is_patch_retry else 16384
            if len(tokens) > input_limit:
                advance(
                    path,
                    {
                        "text": "",
                        "skipped": "context_limit",
                        "input_tokens": len(tokens),
                    },
                )
                continue
            batches.setdefault((is_patch_retry, native, stage == "turn_credit"), []).append((path, stage, cache, tokens))
        for (is_patch_retry, native, turn_credit), batch in batches.items():
            if turn_credit:
                output_limit = 192
            elif native:
                output_limit = NATIVE_JSON_LIMIT
            elif is_patch_retry:
                output_limit = 1536
            else:
                output_limit = max(620 if stage == "diagnose" else 680 for _, stage, _, _ in batch)
            generate = _generate_shared if share_gpu else _generate
            output = generate(model, tokenizer, [item[-1] for item in batch], output_limit)
            for (path, _, cache, ids), gen in zip(batch, output, strict=True):
                tokens = gen[gen != tokenizer.pad_token_id].tolist()
                res = {
                    "text": tokenizer.decode(tokens, skip_special_tokens=True),
                    "input_tokens": len(ids),
                    "output_tokens": len(tokens),
                    "max_new_tokens": output_limit,
                }
                if native:
                    res["raw_response"] = tokenizer.decode(tokens, skip_special_tokens=False)
                atomic_json(cache, res)
                advance(path, res)
