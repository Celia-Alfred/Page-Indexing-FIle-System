
import base64
import os
from typing import Any

from groq import Groq

from .base_llm import BaseLLM, LLMResponse


class GroqProvider(BaseLLM):
    """
    Groq implementation of the common BaseLLM interface.

    Supports:
    - Text generation
    - Image-based generation
    - Standardized LLMResponse output
    - Token usage tracking
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "qwen/qwen3.8-27b",
    ):
        super().__init__(model_name)

        api_key = api_key or os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is missing from environment variables."
            )

        self.client = Groq(api_key=api_key)

    # --------------------------------------------------------
    # CONFIGURATION
    # --------------------------------------------------------

    def _prepare_config(
        self,
        config: dict | None = None,
    ) -> dict:
        """
        Convert common generation settings into Groq settings.
        """

        config = config or {}
        prepared = {}

        allowed_options = {
            "temperature",
            "top_p",
            "stop",
            "seed",
            "frequency_penalty",
            "presence_penalty",
            "response_format",
        }

        for key in allowed_options:
            if key in config:
                prepared[key] = config[key]

        max_tokens = config.get(
            "max_completion_tokens",
            config.get(
                "max_output_tokens",
                config.get("max_tokens"),
            ),
        )

        if max_tokens is not None:
            prepared["max_completion_tokens"] = max_tokens

        response_mime_type = config.get(
            "response_mime_type"
        )

        if response_mime_type == "application/json":
            prepared["response_format"] = {
                "type": "json_object"
            }

        return prepared

    # --------------------------------------------------------
    # RESPONSE STANDARDIZATION
    # --------------------------------------------------------

    def _standardize_response(
        self,
        response: Any,
    ) -> LLMResponse:
        """
        Convert Groq response into common LLMResponse format.
        """

        generated_text = (
            response.choices[0].message.content or ""
        )

        usage_data = response.usage

        usage = {}

        if usage_data:
            usage = {
                "input": usage_data.prompt_tokens,
                "output": usage_data.completion_tokens,
                "total": usage_data.total_tokens,
            }

        return LLMResponse(
            text=generated_text,
            raw_response=response,
            usage=usage,
            metadata={
                "provider": "groq",
                "model": self.model_name,
            },
        )

    # --------------------------------------------------------
    # TEXT GENERATION
    # --------------------------------------------------------

    def generate_once(
        self,
        contents: Any,
        config: dict | None = None,
    ) -> LLMResponse:
        """
        Perform one text-generation API request.
        """

        if isinstance(contents, str):
            prompt = contents

        elif isinstance(contents, list):

            text_parts = [
                item
                for item in contents
                if isinstance(item, str)
            ]

            if not text_parts:
                raise ValueError(
                    "Groq requires at least one text prompt."
                )

            prompt = "\n".join(text_parts)

        else:
            raise TypeError(
                "Groq text generation expects a string or list of strings."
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
        """
        Generate text using Groq.
        """

        return self.generate_once(
            contents=prompt,
            config=config,
        )

    # --------------------------------------------------------
    # IMAGE GENERATION
    # --------------------------------------------------------

    def generate_with_image_once(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:
        """
        Perform one image-understanding API request.
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError("A valid image is required.")

        supported_mime_types = {
            "image/png",
            "image/jpeg",
            "image/webp",
        }

        if mime_type not in supported_mime_types:
            raise ValueError(
                f"Unsupported image MIME type: {mime_type}"
            )

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        image_url = (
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
                                "url": image_url,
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
        """
        Generate a response using both text and image input.
        """

        return self.generate_with_image_once(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            config=config,
        )
