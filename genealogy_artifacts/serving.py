"""Checkpoint and response handling for the pinned Transformers server."""

import json
import time
from contextlib import aclosing
from copy import copy
from pathlib import Path

ASSISTANT_END = "<|assistant_end|>"
TOOLS_END = "<|tools_suffix|>"
PAGED_SDPA = "paged|sdpa"
APERTUS_TEXT = "apertus1p5_text"
GEMMA_MODEL_TYPES = ("gemma4", "gemma4_unified", "gemma4_text", "gemma4_unified_text")

# The Apertus chat template uses one JSON array for parallel calls and can
# open that array before emitting the closing delimiter for a thought.
RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    # The template leaves every response field unopened at generation time.
    "start_anchor_pattern": r"\Z",
    "fields": {
        "thinking": {
            "open": "<|inner_prefix|>",
            "close_pattern": (
                r"<\|inner_suffix\|>" r"|(?=<\|(?:tools_prefix|assistant_end)\|>)"
            ),
            "repeats": True,
            "join": "",
        },
        "tool_calls": {
            "open": "<|tools_prefix|>",
            "close": TOOLS_END,
            "content": "apertus-tool-calls",
        },
        "content": {
            "close": [ASSISTANT_END, "<|inner_suffix|>", "</s>"],
            "repeats": True,
            "join": "",
        },
    },
}

# Harmony prompts leave the assistant header open before the channel marker.
HARMONY_RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<|start|>assistant",
    "fields": {
        "thinking": {
            "open": "<|channel|>analysis<|message|>",
            "close": ["<|end|>", "<|return|>"],
            "repeats": True,
            "join": "",
        },
        "tool_calls": {
            "open_pattern": (
                r"(?:<\|channel\|>(?:commentary|analysis))? to=functions\."
                r"(?P<name>[\w-]+)(?:<\|channel\|>(?:commentary|analysis))?[^<]*"
                r"(?:<\|constrain\|>[^<]*)?<\|message\|>"
            ),
            "close": "<|call|>",
            "repeats": True,
            "content": "json",
            "transform": {
                "type": "function",
                "function": {"name": "{name}", "arguments": "{content}"},
            },
        },
        "content": {
            "open": [
                "<|channel|>final<|message|>",
                "<|channel|>commentary<|message|>",
            ],
            "close": ["<|return|>", "<|end|>", "<|endoftext|>"],
            "repeats": True,
            "join": "",
        },
    },
}


def parse_tool_calls(text, _options):
    try:
        calls = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(calls, list):
        return []
    result = []
    for call in calls:
        if not isinstance(call, dict) or len(call) != 1:
            return []
        name, arguments = next(iter(call.items()))
        if not name or not isinstance(arguments, dict):
            return []
        result.append(
            {"type": "function", "function": {"name": name, "arguments": arguments}}
        )
    return result


def merge_apertus_instructions(messages):
    instructions, conversation = [], []
    for message in messages:
        if message["role"] in {"system", "developer"}:
            instructions.append(message["content"])
        else:
            conversation.append(message)
    if not instructions:
        return messages
    # Apertus accepts one leading system message. Keep all instruction text
    # and leave the order and contents of conversation turns intact.
    return [{"role": "system", "content": "\n\n".join(instructions)}, *conversation]


def shared_batch_settings(config):
    settings = config.to_dict()
    # The batcher binds these two limits to each individual request.
    settings.pop("max_new_tokens", None)
    settings.pop("eos_token_id", None)
    settings["do_sample"] = bool(settings["do_sample"])
    if not settings["do_sample"]:
        for key in ("temperature", "top_p", "top_k"):
            settings.pop(key, None)
    else:
        for key in ("temperature", "top_p"):
            if settings[key] is None:
                settings[key] = 1.0
    return settings


def llama_tool_call(content, tools, request_id):
    """Parse Llama 3.1's JSON for a declared function in Chat Completions."""
    if not isinstance(content, str):
        return None
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(result, dict) or not isinstance(result.get("parameters"), dict):
        return None
    name = result.get("name")
    if not isinstance(name, str) or not any(
        tool.get("type") == "function" and tool["function"]["name"] == name
        for tool in tools
    ):
        return None
    return {
        "id": f"{request_id}_tool_call_0",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(result["parameters"])},
    }


async def finish_chat_stream(events):
    async with aclosing(events):
        async for event in events:
            yield event
    yield "data: [DONE]\n\n"


def configure_server(
    model_alias=None, *, compiled_xielu=False, no_prefix_cache=False, adapter=None
):
    # Register only in the dedicated serving process. The stock server still
    # owns model loading, generation, batching and the OpenAI wire protocol.
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse
    from transformers import AutoTokenizer
    from transformers.cli.serving import chat_completion, model_manager, response, utils
    from transformers.utils.chat_parsing.content_parsers import CONTENT_PARSERS

    CONTENT_PARSERS["apertus-tool-calls"] = parse_tool_calls
    templates = utils._RESPONSE_TEMPLATE_FALLBACKS
    templates[(APERTUS_TEXT,)] = RESPONSE_TEMPLATE
    templates[("gpt_oss",)] = HARMONY_RESPONSE_TEMPLATE
    templates[GEMMA_MODEL_TYPES[1:]] = templates[("gemma4",)]
    stream_chunks = utils.response_events_to_chunks

    def response_events_to_chunks(events):
        expanded = []
        for event in events:
            value = event.get("value")
            if (
                event["type"] == "region_close"
                and event.get("field") == "tool_calls"
                and isinstance(value, list)
            ):
                expanded.extend({**event, "value": call} for call in value)
            else:
                expanded.append(event)
        return stream_chunks(expanded)

    utils.response_events_to_chunks = response_events_to_chunks
    started_at = int(time.time())

    class CheckpointModelManager(model_manager.ModelManager):
        def get_gen_models(self, cache_dir=None):
            if self.force_model is None:
                return super().get_gen_models(cache_dir)
            return [
                {
                    "id": model_alias or self.force_model,
                    "object": "model",
                    "created": started_at,
                    "owned_by": "local",
                }
            ]

        def _load_model(self, *args, **kwargs):
            model = super()._load_model(*args, **kwargs)
            if adapter:
                from .lora import load_adapter

                load_adapter(model, adapter, self.force_model)
            if compiled_xielu:
                from .xielu import assert_xielu

                assert_xielu(model, "compiled")
            return model

        def _validate_args(self):
            if self.attn_implementation is None:
                self.attn_implementation = "sdpa"
            if self.attn_implementation not in {"sdpa", "eager", PAGED_SDPA}:
                raise ValueError(
                    f"Unsupported serving attention {self.attn_implementation!r}"
                )
            if self.attn_implementation != PAGED_SDPA:
                return super()._validate_args()
            # The pinned server's argument validator omits this backend, but
            # its model loader and continuous batcher support it directly.
            self.attn_implementation = "sdpa"
            try:
                return super()._validate_args()
            finally:
                self.attn_implementation = PAGED_SDPA

        def _load_processor(self, model_id_and_revision, gguf_file=None):
            # These evaluation endpoints use text prompts. The tokenizer can
            # render them without loading the audio and vision processors.
            checkpoint = Path(self.force_model) if self.force_model else None
            if (
                checkpoint is not None
                and model_id_and_revision == self.process_model_name(self.force_model)
                and (config_path := checkpoint / "config.json").is_file()
                and json.loads(config_path.read_text()).get("model_type")
                in {APERTUS_TEXT, *GEMMA_MODEL_TYPES}
            ):
                return AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            return super()._load_processor(model_id_and_revision, gguf_file=gguf_file)

    model_manager.ModelManager = CheckpointModelManager

    class PagedBatchManager(utils.CBGenerateManager):
        def __init__(self, cb_config=None):
            if no_prefix_cache:
                from transformers import ContinuousBatchingConfig

                cb_config = (
                    copy(cb_config)
                    if cb_config is not None
                    else ContinuousBatchingConfig()
                )
                cb_config.allow_block_sharing = False
            super().__init__(cb_config)

        def init_cb(self, model, gen_config):
            settings = shared_batch_settings(gen_config)
            if self._cb is not None and settings != self.shared_settings:
                differing = sorted(
                    key
                    for key in settings.keys() | self.shared_settings.keys()
                    if settings.get(key) != self.shared_settings.get(key)
                )
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "The continuous batcher uses one decoding configuration. "
                        f"Changed settings include {', '.join(differing)}. "
                        "Start a fresh server or disable continuous batching."
                    ),
                )
            super().init_cb(model, gen_config)
            self.shared_settings = settings

    utils.CBGenerateManager = PagedBatchManager

    class CheckpointGenerationHandler:
        def get_processor_inputs_from_messages(self, messages, modality):
            parsed = super().get_processor_inputs_from_messages(messages, modality)
            if self.model_type == APERTUS_TEXT:
                return merge_apertus_instructions(parsed)
            return parsed

        def _resolve_model(self, body):
            if model_alias and body.get("model") == model_alias:
                body = {**body, "model": self.model_manager.force_model}
            model_id, model, processor = super()._resolve_model(body)
            self.model_type = model.config.model_type
            if self.model_type == APERTUS_TEXT:
                tokenizer = getattr(processor, "tokenizer", processor)
                self.turn_ends = {
                    marker: token_id
                    for marker in (ASSISTANT_END, TOOLS_END)
                    if (token_id := tokenizer.convert_tokens_to_ids(marker)) is not None
                    and token_id != tokenizer.unk_token_id
                }
            return model_id, model, processor

        def _build_generation_config(self, body, model_generation_config, use_cb=False):
            if (
                body.get("max_tokens") is None
                and body.get("max_completion_tokens") is not None
            ):
                body = {**body, "max_tokens": body["max_completion_tokens"]}
            config = super()._build_generation_config(
                body, model_generation_config, use_cb
            )
            if body.get("temperature") is not None:
                config.do_sample = config.temperature > 0
            if self.model_type != APERTUS_TEXT:
                return config
            stops = config.eos_token_id
            stops = list(stops) if isinstance(stops, (list, tuple)) else [stops]
            markers = [ASSISTANT_END]
            if body.get("tools"):
                markers.append(TOOLS_END)
            stops.extend(
                self.turn_ends[marker] for marker in markers if marker in self.turn_ends
            )
            if any(stop is not None for stop in stops):
                config.eos_token_id = list(
                    dict.fromkeys(stop for stop in stops if stop is not None)
                )
            return config

    class CheckpointChatCompletionHandler(
        CheckpointGenerationHandler, chat_completion.ChatCompletionHandler
    ):
        async def handle_request(self, body, request_id):
            if not body.get("stream"):
                result = await super().handle_request(body, request_id)
                if self.model_type != "llama" or not body.get("tools"):
                    return result
                payload = json.loads(result.body)
                choice = payload["choices"][0]
                message = choice["message"]
                if message.get("tool_calls"):
                    return result
                call = llama_tool_call(
                    message.get("content"), body["tools"], request_id
                )
                if call is None:
                    return result
                choice["finish_reason"] = "tool_calls"
                message.update(content=None, tool_calls=[call])
                return JSONResponse(payload)
            # The native handler builds chunks lazily after it returns the
            # response. Keep stream options on a request-local handler.
            request = copy(self)
            body = body.copy()
            options = body.pop("stream_options", None)
            if options is not None and not isinstance(options, dict):
                raise HTTPException(status_code=422, detail="Invalid stream_options")
            request.include_usage = (options or {}).get("include_usage") is True
            return await request.handle_stream_request(body, request_id)

        async def handle_stream_request(self, body, request_id):
            response = await super().handle_request(body, request_id)
            response.body_iterator = finish_chat_stream(response.body_iterator)
            return response

        def _build_chunk_sse(self, request_id, *, usage=None, **kwargs):
            event = super()._build_chunk_sse(request_id, **kwargs)
            if not self.include_usage:
                return event
            # Native chunks omit null fields. Keep usage explicitly null in
            # choice chunks without deserializing the token delta on every step.
            event = event.removesuffix("}\n\n") + ',"usage":null}\n\n'
            if usage is None:
                return event
            return event + self.chunk_to_sse(
                chat_completion.ChatCompletionChunk(
                    id=request_id,
                    created=int(time.time()),
                    model=kwargs["model"],
                    choices=[],
                    usage=usage,
                    object="chat.completion.chunk",
                )
            )

    chat_completion.ChatCompletionHandler = CheckpointChatCompletionHandler

    class CheckpointResponseHandler(
        CheckpointGenerationHandler, response.ResponseHandler
    ):
        async def handle_request(self, body, request_id):
            if "stream" not in body:
                body = {**body, "stream": False}
            return await super().handle_request(body, request_id)

    response.ResponseHandler = CheckpointResponseHandler


if __name__ == "__main__":
    import sys
    from argparse import ArgumentParser

    from transformers.cli.transformers import main

    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model-alias")
    parser.add_argument("--adapter")
    parser.add_argument("--compiled-xielu", action="store_true")
    parser.add_argument("--no-prefix-cache", action="store_true")
    options, server_args = parser.parse_known_args()
    sys.argv[1:] = server_args
    configure_server(
        options.model_alias,
        compiled_xielu=options.compiled_xielu,
        no_prefix_cache=options.no_prefix_cache,
        adapter=options.adapter,
    )
    main()
