
import base64
import os
from typing import Any

import anthropic

from .base_llm import BaseLLM, LLMResponse


class ClaudeProvider(BaseLLM):
    """
    Claude implementation of the common BaseLLM interface.
    Supports text and image generation.
    """

    SUPPORTED_IMAGE_TYPES = {
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
    }

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "claude-sonnet-5-5",
    ):
        super().__init__(model_name)

        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")

        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is missing from environment variables."
            )

        self.client = anthropic.Anthropic(api_key=api_key)

    def _prepare_config(self, config: dict | None = None) -> dict:
        """
        Convert common LLM configuration options into Claude API parameters.
        """
        config = config or {}

        max_tokens = (
            config.get("max_tokens")
            or config.get("max_output_tokens")
            or config.get("max_completion_tokens")
            or 4096
        )

        prepared = {
            "max_tokens": max_tokens,
        }

        allowed_options = {
            "temperature",
            "top_p",
            "top_k",
        }

        for key in allowed_options:
            if key in config:
                prepared[key] = config[key]

        stop_sequences = config.get(
            "stop_sequences",
            config.get("stop"),
        )

        if stop_sequences:
            if isinstance(stop_sequences, str):
                stop_sequences = [stop_sequences]

            prepared["stop_sequences"] = stop_sequences

        return prepared

    def _extract_prompt(self, contents: Any) -> str:
        """
        Normalize supported text input into a single prompt string.
        """
        if isinstance(contents, str):
            prompt = contents

        elif isinstance(contents, list):
            if not all(isinstance(item, str) for item in contents):
                raise TypeError(
                    "Claude generate_once accepts a string or a list of strings."
                )

            prompt = "\n".join(contents)

        else:
            raise TypeError(
                "Claude prompt must be a string or a list of strings."
            )

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        return prompt

    def _standardize_response(self, response: Any) -> LLMResponse:
        """
        Convert Claude's response into the shared LLMResponse format.
        """
        text_parts = [
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        ]

        generated_text = "\n".join(text_parts).strip()

        usage_data = getattr(response, "usage", None)

        usage = {}

        if usage_data:
            input_tokens = getattr(usage_data, "input_tokens", 0) or 0
            output_tokens = getattr(usage_data, "output_tokens", 0) or 0

            usage = {
                "input": input_tokens,
                "output": output_tokens,
                "total": input_tokens + output_tokens,
            }

        return LLMResponse(
            text=generated_text,
            raw_response=response,
            usage=usage,
            metadata={
                "provider": "claude",
                "model": self.model_name,
            },
        )

    def generate_once(
        self,
        contents: Any,
        config: dict | None = None,
    ) -> LLMResponse:
        """
        Generate a response from a text prompt.
        """
        prompt = self._extract_prompt(contents)

        response = self.client.messages.create(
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
        """
        Standard text generation method.
        """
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
        """
        Generate a response using both text and an image.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError("A valid image in bytes format is required.")

        if mime_type not in self.SUPPORTED_IMAGE_TYPES:
            raise ValueError(
                f"Unsupported image MIME type: {mime_type}. "
                f"Supported types: {', '.join(sorted(self.SUPPORTED_IMAGE_TYPES))}"
            )

        encoded_image = base64.b64encode(image_bytes).decode("utf-8")

        response = self.client.messages.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime_type,
                                "data": encoded_image,
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt,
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
        """
        Standard image generation method.
        """
        return self.generate_with_image_once(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            config=config,
        )
