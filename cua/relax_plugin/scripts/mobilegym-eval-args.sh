#!/usr/bin/env bash
# Source from the training launcher. Set MOBILEGYM_EVAL_CONFIG to enable eval.
MOBILEGYM_EVAL_ARGS=()
MOBILEGYM_EVAL_START_ARGS=(--skip-eval-before-train)
if [[ -n "${MOBILEGYM_EVAL_CONFIG:-}" ]]; then
    if [[ ! -f "${MOBILEGYM_EVAL_CONFIG}" ]]; then
        echo "Evaluation config does not exist: ${MOBILEGYM_EVAL_CONFIG}" >&2
        return 2
    fi
    _MG_EVAL_INTERVAL="${MOBILEGYM_EVAL_INTERVAL:-10}"
    if [[ ! "${_MG_EVAL_INTERVAL}" =~ ^[1-9][0-9]*$ ]]; then
        echo 'MOBILEGYM_EVAL_INTERVAL must be a positive integer' >&2
        return 2
    fi
    MOBILEGYM_EVAL_ARGS=(
        --eval-config "${MOBILEGYM_EVAL_CONFIG}"
        --eval-interval "${_MG_EVAL_INTERVAL}"
        --n-samples-per-eval-prompt 5
        --eval-max-context-len 49152
        --eval-max-response-len 4096
        --custom-eval-rollout-log-function-path mobilegym_agent.heldout_eval.log_eval_rollout_data
    )
    MOBILEGYM_EVAL_START_ARGS=()
    unset _MG_EVAL_INTERVAL
fi
