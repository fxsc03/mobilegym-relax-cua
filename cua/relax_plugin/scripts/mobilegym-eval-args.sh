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
    _MG_EVAL_SAMPLES="${MOBILEGYM_EVAL_SAMPLES:-5}"
    if [[ ! "${_MG_EVAL_INTERVAL}" =~ ^[1-9][0-9]*$ ]]; then
        echo 'MOBILEGYM_EVAL_INTERVAL must be a positive integer' >&2
        return 2
    fi
    if [[ ! "${_MG_EVAL_SAMPLES}" =~ ^[1-9][0-9]*$ ]]; then
        echo 'MOBILEGYM_EVAL_SAMPLES must be a positive integer' >&2
        return 2
    fi
    export RELAX_EVAL_ON_EPOCH_BOUNDARY=0
    # The full test split can take several waves at the training concurrency.
    # Keep the collective timeout longer than the actor's wait for evaluation.
    export RELAX_EVAL_WAIT_SECONDS=5400
    MOBILEGYM_EVAL_ARGS=(
        --eval-config "${MOBILEGYM_EVAL_CONFIG}"
        --eval-interval "${_MG_EVAL_INTERVAL}"
        --n-samples-per-eval-prompt "${_MG_EVAL_SAMPLES}"
        --eval-max-context-len 49152
        --eval-max-response-len 4096
        --distributed-timeout-minutes 95
        --custom-eval-rollout-log-function-path mobilegym_agent.heldout_eval.log_eval_rollout_data
    )
    if [[ "${MOBILEGYM_EVAL_BEFORE_TRAIN:-1}" == 1 ]]; then
        MOBILEGYM_EVAL_START_ARGS=()
    fi
    unset _MG_EVAL_INTERVAL _MG_EVAL_SAMPLES
fi
