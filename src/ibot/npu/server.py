from __future__ import annotations

import argparse
import ctypes
import logging
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

Handle = ctypes.c_void_p
RUN_NORMAL, RUN_WAITING, RUN_FINISH, RUN_ERROR = 0, 1, 2, 3
INPUT_PROMPT = 0
INFER_GENERATE = 0


class ExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104),
    ]


class Param(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("ignore_eos_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("extend_param", ExtendParam),
    ]


class EmbedInput(ctypes.Structure):
    _fields_ = [("embed", ctypes.POINTER(ctypes.c_float)), ("n_tokens", ctypes.c_size_t)]


class TokenInput(ctypes.Structure):
    _fields_ = [("input_ids", ctypes.POINTER(ctypes.c_int32)), ("n_tokens", ctypes.c_size_t)]


class ImageInput(ctypes.Structure):
    _fields_ = [
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_size_t),
        ("n_image", ctypes.c_size_t),
        ("image_start", ctypes.c_char_p),
        ("image_end", ctypes.c_char_p),
        ("image_content", ctypes.c_char_p),
        ("image_width", ctypes.c_size_t),
        ("image_height", ctypes.c_size_t),
    ]


class VideoInput(ctypes.Structure):
    _fields_ = [
        ("video_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_frame_tokens", ctypes.c_size_t),
        ("n_frame_per_video", ctypes.c_size_t),
        ("n_video", ctypes.c_size_t),
        ("video_start", ctypes.c_char_p),
        ("video_end", ctypes.c_char_p),
        ("video_content", ctypes.c_char_p),
        ("frame_width", ctypes.c_size_t),
        ("frame_height", ctypes.c_size_t),
    ]


class AudioInput(ctypes.Structure):
    _fields_ = [
        ("audio_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_audio_tokens", ctypes.c_size_t),
        ("n_audio", ctypes.c_size_t),
        ("audio_start", ctypes.c_char_p),
        ("audio_end", ctypes.c_char_p),
        ("audio_content", ctypes.c_char_p),
    ]


class MultiModalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image", ImageInput),
        ("video", VideoInput),
        ("audio", AudioInput),
    ]


class InputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", EmbedInput),
        ("token_input", TokenInput),
        ("multimodal_input", MultiModalInput),
    ]


class Input(ctypes.Structure):
    _anonymous_ = ("input_data",)
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("input_data", InputUnion),
    ]


class LoraParam(ctypes.Structure):
    _fields_ = [("lora_adapter_name", ctypes.c_char_p)]


class PromptCacheParam(ctypes.Structure):
    _fields_ = [("save_prompt_cache", ctypes.c_int), ("prompt_cache_path", ctypes.c_char_p)]


class SamplingParam(ctypes.Structure):
    _fields_ = [
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
    ]


class InferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.POINTER(LoraParam)),
        ("prompt_cache_params", ctypes.POINTER(PromptCacheParam)),
        ("sampling_params", ctypes.POINTER(SamplingParam)),
        ("keep_history", ctypes.c_int),
        ("max_new_tokens", ctypes.c_int32),
    ]


class LastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class Logits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class PerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]


class Result(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int),
        ("last_hidden_layer", LastHiddenLayer),
        ("logits", Logits),
        ("perf", PerfStat),
    ]


ResultCallback = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(Result), ctypes.c_void_p, ctypes.c_int
)
TokenizerCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int32,
)
EmbedCallback = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_uint64,
    ctypes.c_void_p,
    ctypes.c_uint64,
)


class Callbacks(ctypes.Structure):
    _fields_ = [
        ("result_callback", ResultCallback),
        ("result_userdata", ctypes.c_void_p),
        ("tokenizer_callback", TokenizerCallback),
        ("tokenizer_userdata", ctypes.c_void_p),
        ("embed_callback", EmbedCallback),
        ("embed_userdata", ctypes.c_void_p),
    ]


class RkllmError(RuntimeError):
    pass


class Generation:
    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.error = False
        self.perf: dict[str, float] = {}


class Rkllm:
    def __init__(self, library: Path, model: Path, *, context: int, cpus_mask: int) -> None:
        self._lib = ctypes.CDLL(str(library))
        self._lib.rkllm_init.argtypes = [
            ctypes.POINTER(Handle),
            ctypes.POINTER(Param),
            ctypes.POINTER(Callbacks),
        ]
        self._lib.rkllm_init.restype = ctypes.c_int
        self._lib.rkllm_run.argtypes = [
            Handle,
            ctypes.POINTER(Input),
            ctypes.POINTER(InferParam),
            ctypes.c_void_p,
        ]
        self._lib.rkllm_run.restype = ctypes.c_int
        self._lib.rkllm_destroy.argtypes = [Handle]
        self._lib.rkllm_destroy.restype = ctypes.c_int
        self._lib.rkllm_abort.argtypes = [Handle]
        self._lib.rkllm_abort.restype = ctypes.c_int
        self._lib.rkllm_createDefaultParam.restype = Param

        self._current: Generation | None = None
        self._callback = ResultCallback(self._on_result)
        self._callbacks = Callbacks()
        self._callbacks.result_callback = self._callback
        self._callbacks.tokenizer_callback = TokenizerCallback()
        self._callbacks.embed_callback = EmbedCallback()

        self._model_path = str(model).encode()
        param = self._lib.rkllm_createDefaultParam()
        param.model_path = self._model_path
        param.max_context_len = context
        param.max_new_tokens = 512
        param.skip_special_token = True
        param.n_keep = -1
        param.top_k = 1
        param.top_p = 0.9
        param.temperature = 0.3
        param.repeat_penalty = 1.1
        param.is_async = False
        param.extend_param.base_domain_id = 0
        param.extend_param.embed_flash = 1
        param.extend_param.n_batch = 1
        param.extend_param.use_cross_attn = 0
        param.extend_param.enabled_cpus_num = bin(cpus_mask).count("1")
        param.extend_param.enabled_cpus_mask = cpus_mask
        self._handle = Handle()
        started = time.monotonic()
        code = self._lib.rkllm_init(
            ctypes.byref(self._handle), ctypes.byref(param), ctypes.byref(self._callbacks)
        )
        if code != 0:
            raise RkllmError(f"rkllm_init failed with {code} for {model}")
        log.info("loaded %s in %.1fs", model.name, time.monotonic() - started)
        self._lock = threading.Lock()

    def _on_result(self, result, userdata, state) -> int:
        gen = self._current
        if gen is None:
            return 0
        if state == RUN_NORMAL and result and result.contents.text:
            gen.parts.append(result.contents.text)
        elif state == RUN_ERROR:
            gen.error = True
        elif state == RUN_FINISH and result:
            p = result.contents.perf
            gen.perf = {
                "prefill_ms": p.prefill_time_ms,
                "prefill_tokens": p.prefill_tokens,
                "generate_ms": p.generate_time_ms,
                "generate_tokens": p.generate_tokens,
                "memory_mb": p.memory_usage_mb,
            }
        return 0

    def generate(
        self, prompt: str, *, max_new_tokens: int, temperature: float
    ) -> tuple[str, dict[str, float]]:
        with self._lock:
            gen = Generation()
            self._current = gen
            text = prompt.encode()
            inp = Input()
            inp.role = b"user"
            inp.enable_thinking = False
            inp.input_type = INPUT_PROMPT
            inp.prompt_input = text
            sampling = SamplingParam(
                top_k=1 if temperature <= 0.05 else 20,
                top_p=0.9,
                temperature=max(0.01, temperature),
                repeat_penalty=1.1,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                mirostat=0,
                mirostat_tau=5.0,
                mirostat_eta=0.1,
            )
            infer = InferParam()
            infer.mode = INFER_GENERATE
            infer.keep_history = 0
            infer.max_new_tokens = max_new_tokens
            infer.sampling_params = ctypes.pointer(sampling)
            try:
                code = self._lib.rkllm_run(
                    self._handle, ctypes.byref(inp), ctypes.byref(infer), None
                )
            finally:
                self._current = None
            if code != 0 or gen.error:
                raise RkllmError(f"rkllm_run failed with {code}")
            return b"".join(gen.parts).decode("utf-8", errors="replace"), gen.perf

    def abort(self) -> None:
        self._lib.rkllm_abort(self._handle)

    def close(self) -> None:
        with self._lock:
            self._lib.rkllm_destroy(self._handle)


def flatten(messages: list[dict[str, Any]]) -> str:
    system = "\n\n".join(_text(m) for m in messages if m.get("role") == "system")
    rest = [m for m in messages if m.get("role") != "system"]
    turns = "\n\n".join(_text(m) for m in rest if m.get("role") == "user")
    return f"{system}\n\n{turns}".strip() if system else turns


def _text(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if p.get("type") == "text")
    return str(content or "")


def create_app(
    model_name: str,
    generate: Callable[..., tuple[str, dict[str, float]]],
    abort: Callable[[], None] | None = None,
    max_seconds: float = 15.0,
):
    import asyncio

    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="HR-D2 NPU")
    busy = asyncio.Lock()

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "local"}],
        }

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "model": model_name}

    @app.post("/v1/chat/completions")
    async def chat(body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(400, "messages required")
        prompt = flatten(messages)
        max_tokens = int(body.get("max_tokens") or 256)
        temperature = float(body.get("temperature") or 0.0)
        if busy.locked():
            raise HTTPException(503, "busy with another request")
        async with busy:
            started = time.monotonic()
            job = asyncio.ensure_future(
                asyncio.to_thread(
                    generate,
                    prompt,
                    max_new_tokens=max(1, min(max_tokens, 1024)),
                    temperature=temperature,
                )
            )
            try:
                text, perf = await asyncio.wait_for(asyncio.shield(job), max_seconds)
            except TimeoutError:
                if abort is not None:
                    abort()
                await asyncio.wait({job})
                raise HTTPException(504, f"no answer within {max_seconds:.0f}s") from None
            except RkllmError as e:
                raise HTTPException(500, str(e)) from None
        log.info("answered in %.2fs %s", time.monotonic() - started, perf)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(perf.get("prefill_tokens", 0)),
                "completion_tokens": int(perf.get("generate_tokens", 0)),
            },
            "perf": perf,
        }

    return app


def _fake_generate(
    prompt: str, *, max_new_tokens: int, temperature: float
) -> tuple[str, dict[str, float]]:
    time.sleep(0.2)
    return '{"label": "result_missing"}', {"prefill_tokens": len(prompt.split())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible server for an RKLLM model on the RK3588 NPU"
    )
    parser.add_argument("--model", type=Path, help=".rkllm file")
    parser.add_argument("--name", default="qwen3.5-4b", help="model id reported by /v1/models")
    parser.add_argument("--library", type=Path, default=Path("/usr/lib/librkllmrt.so"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument(
        "--cpus-mask", type=lambda s: int(s, 0), default=0xF0, help="big cores 4–7 by default"
    )
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument(
        "--fake", action="store_true", help="no NPU; always answers a fixed label (for testing)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-5s %(name)s: %(message)s"
    )

    import uvicorn

    if args.fake:
        app = create_app(args.name, _fake_generate)
    else:
        if args.model is None or not args.model.exists():
            print(f"model not found: {args.model}", file=sys.stderr)
            return 2
        llm = Rkllm(args.library, args.model, context=args.context, cpus_mask=args.cpus_mask)
        app = create_app(args.name, llm.generate, llm.abort, args.max_seconds)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_config=None, access_log=False)
    finally:
        if not args.fake:
            llm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
