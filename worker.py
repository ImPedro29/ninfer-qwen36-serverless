#!/usr/bin/env python3
import os

from vastai import BenchmarkConfig, HandlerConfig, LogActionConfig, Worker, WorkerConfig

MODEL_ID = "qwen3.6-35b-a3b"
MODEL_PORT = 18000
MODEL_LOG = "/var/log/ninfer/server.log"


def parse_chat_request(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    if not isinstance(payload.get("messages"), list) or not payload["messages"]:
        raise ValueError("messages must be a non-empty array")
    request = dict(payload)
    request["model"] = MODEL_ID
    return request


def workload(payload: dict) -> float:
    requested = payload.get("max_completion_tokens", payload.get("max_tokens", 2048))
    try:
        output_tokens = max(1.0, min(float(requested), 8192.0))
    except (TypeError, ValueError):
        output_tokens = 2048.0

    prompt_chars = 0
    for message in payload.get("messages", []):
        content = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(content, str):
            prompt_chars += len(content)
    return min(16384.0, output_tokens + prompt_chars / 4.0)


def benchmark_request() -> dict:
    return {
        "model": MODEL_ID,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Return exactly one compact JSON object with keys status, ids, and count. "
                    "status must be ok, ids must be the integers 1 through 64, and count must be 64."
                ),
            }
        ],
        "enable_thinking": False,
        "max_completion_tokens": 512,
        "stream": False,
    }


config = WorkerConfig(
    model_server_url="http://127.0.0.1",
    model_server_port=MODEL_PORT,
    model_log_file=MODEL_LOG,
    handlers=[
        HandlerConfig(
            route="/v1/chat/completions",
            allow_parallel_requests=False,
            max_queue_time=300.0,
            request_parser=parse_chat_request,
            workload_calculator=workload,
            benchmark_config=BenchmarkConfig(
                generator=benchmark_request,
                runs=3,
                concurrency=1,
            ),
        )
    ],
    log_action_config=LogActionConfig(
        on_load=["ninfer-serve: listening on"],
        on_error=["ninfer-serve: fatal:", "terminate called", "CUDA error"],
        on_info=["ninfer-serve: loading model", "ninfer-serve: model loaded"],
    ),
)

Worker(config).run()
