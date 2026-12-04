
import base64
import os
from typing import Any

from openai import OpenAI

from .base_llm import BaseLLM, LLMResponse


class KimiProvider(BaseLLM):
    """
    Kimi implementation of the common BaseLLM interface.
    Uses Moonshot AI's OpenAI-compatible API.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "kimi-k3.1-pro",
        base_url: str | None = None,
    ):
        super().__init__(model_name)

        api_key = api_key or os.getenv("KIMI_API_KEY")

        if not api_key:
            raise ValueError(
                "KIMI_API_KEY is missing from environment variables."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=(
                base_url
                or os.getenv(
                    "KIMI_BASE_URL",
                    "https://api.moonshot.ai/v1",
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
            "seed",
            "response_format",
        }

        for key in allowed_options:
            if key in config:
                prepared[key] = config[key]

        max_tokens = config.get(
            "max_tokens",
            config.get(
                "max_output_tokens",
                config.get("max_completion_tokens", 4096),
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

        if isinstance(generated_text, list):
            generated_text = "\n".join(
                item.text
                for item in generated_text
                if getattr(item, "type", None) == "text"
            )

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
                "provider": "kimi",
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
                    "Kimi requires at least one text prompt."
                )

            prompt = "\n".join(text_parts)

        else:
            raise TypeError(
                "Kimi supports string prompts or lists of strings."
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

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not image_bytes:
            raise ValueError("Image bytes cannot be empty.")

        supported_mime_types = {
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/gif",
        }

        if mime_type not in supported_mime_types:
            raise ValueError(
                f"Unsupported image MIME type: {mime_type}"
            )

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        image_data_url = (
            f"data:{mime_type};base64,{encoded_image}"
        )

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url,
                            },
                        },
                    ],
                }
            ],
            **self._prepare_config(config),
        )

        return self._standardize_response(response)

    def generate_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:

        return self.generate_with_image_once(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            config=config,
        )
