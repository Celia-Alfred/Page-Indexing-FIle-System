
import os
from typing import Any

from openai import OpenAI

from .base_llm import BaseLLM, LLMResponse


class DeepSeekProvider(BaseLLM):
    """
    DeepSeek implementation of the common BaseLLM interface.

    Uses DeepSeek's OpenAI-compatible API.
    Standard DeepSeek chat models support text generation,
    not direct image input.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
    ):
        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")

        if not api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY is missing from environment variables."
            )

        model_name = (
            model_name
            or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        )

        super().__init__(model_name)

        self.client = OpenAI(
            api_key=api_key,
            base_url=(
                base_url
                or os.getenv(
                    "DEEPSEEK_BASE_URL",
                    "https://api.deepseek.com",
                )
            ),
        )

    def _prepare_config(self, config: dict | None = None) -> dict:
        config = config or {}
        prepared = {}

        allowed_options = {
            "temperature",
            "top_p",
            "stop",
            "frequency_penalty",
            "presence_penalty",
            "response_format",
        }

        for key in allowed_options:
            if key in config:
                prepared[key] = config[key]

        max_tokens = config.get(
            "max_tokens",
            config.get(
                "max_output_tokens",
                config.get("max_completion_tokens"),
            ),
        )

        if max_tokens is not None:
            prepared["max_tokens"] = max_tokens

        if (
            config.get("response_mime_type") == "application/json"
            and "response_format" not in prepared
        ):
            prepared["response_format"] = {
                "type": "json_object"
            }

        return prepared

    def _standardize_response(self, response: Any) -> LLMResponse:
        message = response.choices[0].message
        generated_text = message.content or ""

        usage = {}

        if response.usage:
            usage = {
                "input": response.usage.prompt_tokens,
                "output": response.usage.completion_tokens,
                "total": response.usage.total_tokens,
            }

        return LLMResponse(
            text=generated_text,
            raw_response=response,
            usage=usage,
            metadata={
                "provider": "deepseek",
                "model": self.model_name,
            },
        )

    def generate_once(
        self,
        contents: Any,
        config: dict | None = None,
    ) -> LLMResponse:

        if isinstance(contents, str):
            prompt = contents

        elif isinstance(contents, list):
            text_parts = [
                item for item in contents
                if isinstance(item, str)
            ]

            if not text_parts:
                raise ValueError(
                    "DeepSeek requires at least one text prompt."
                )

            prompt = "\n".join(text_parts)

        else:
            raise TypeError(
                "DeepSeek supports string prompts or lists of strings."
            )

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            **self._prepare_config(config),
        )

        return self._standardize_response(response)

    def generate(
        self,
        prompt: str,
        config: dict | None = None,
    ) -> LLMResponse:

        return self.generate_once(
            contents=prompt,
            config=config,
        )

    def generate_with_image_once(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:

        raise NotImplementedError(
            "The configured DeepSeek chat model does not support "
            "direct image input."
        )

    def generate_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:

        raise NotImplementedError(
            "The configured DeepSeek chat model does not support "
            "direct image input."
        )
