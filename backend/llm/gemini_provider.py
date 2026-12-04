
import logging
import time
from typing import Any

import httpx
from google import genai
from google.genai import types

from .base_llm import BaseLLM, LLMResponse


logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLM):
    """
    Gemini implementation of the BaseLLM interface.
    """

    MAX_ATTEMPTS = 4
    RETRY_DELAYS = (2, 5, 10)

    RETRYABLE_STATUS_CODES = {
        408, 429, 500, 502, 503, 504
    }

    NETWORK_EXCEPTIONS = (
        httpx.TimeoutException,
        httpx.TransportError,
        ConnectionError,
        TimeoutError,
    )

    SUPPORTED_IMAGE_TYPES = {
        "image/png",
        "image/jpeg",
        "image/webp",
    }

    ALLOWED_CONFIG_FIELDS = {
        "temperature",
        "top_p",
        "top_k",
        "max_output_tokens",
        "stop_sequences",
        "response_mime_type",
        "response_schema",
    }

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
    ):
        super().__init__(model_name)

        if not api_key:
            raise ValueError("Gemini API key is required.")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=90000),
        )

    def _build_config(
        self,
        config: dict | None = None,
    ) -> types.GenerateContentConfig | None:

        if config is None:
            return None

        if not isinstance(config, dict):
            raise TypeError(
                "Generation config must be a dictionary."
            )

        filtered_config = {
            key: value
            for key, value in config.items()
            if key in self.ALLOWED_CONFIG_FIELDS
        }

        return types.GenerateContentConfig(**filtered_config)

    @staticmethod
    def _validate_prompt(prompt: str) -> None:

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Prompt must be a non-empty string."
            )

    @staticmethod
    def _validate_image(
        image_bytes: bytes,
        mime_type: str,
    ) -> None:

        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError(
                "Image bytes must not be empty."
            )

        if mime_type not in GeminiProvider.SUPPORTED_IMAGE_TYPES:
            raise ValueError(
                f"Unsupported image MIME type: {mime_type}"
            )

    @staticmethod
    def _extract_usage(response) -> dict:
        """
        Convert Gemini token usage into the common format.
        """

        usage = getattr(
            response,
            "usage_metadata",
            None,
        )

        if not usage:
            return {}

        input_tokens = getattr(
            usage,
            "prompt_token_count",
            None,
        )

        output_tokens = getattr(
            usage,
            "candidates_token_count",
            None,
        )

        total_tokens = getattr(
            usage,
            "total_token_count",
            None,
        )

        usage_details = {}

        if input_tokens is not None:
            usage_details["input"] = input_tokens

        if output_tokens is not None:
            usage_details["output"] = output_tokens

        if total_tokens is not None:
            usage_details["total"] = total_tokens

        return usage_details

    @staticmethod
    def _get_status_code(
        exception: Exception,
    ) -> int | None:

        status_code = getattr(
            exception,
            "code",
            None,
        )

        if status_code is None:
            status_code = getattr(
                exception,
                "status_code",
                None,
            )

        try:
            return (
                int(status_code)
                if status_code is not None
                else None
            )

        except (TypeError, ValueError):
            return None

    def _is_retryable(
        self,
        exception: Exception,
    ) -> bool:

        if isinstance(
            exception,
            self.NETWORK_EXCEPTIONS,
        ):
            return True

        return (
            self._get_status_code(exception)
            in self.RETRYABLE_STATUS_CODES
        )

    def generate_once(
        self,
        contents: Any,
        config: dict | None = None,
    ) -> LLMResponse:
        """
        Perform exactly one generation request.

        Retry handling is managed by llm_service.py.
        """

        gemini_config = self._build_config(config)

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=gemini_config,
        )

        generated_text = (
            getattr(response, "text", None) or ""
        ).strip()

        if not generated_text:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return LLMResponse(
            text=generated_text,
            raw_response=response,
            usage=self._extract_usage(response),
            metadata={
                "provider": "gemini",
                "model": self.model_name,
            },
        )

    def generate_with_image_once(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:
        """
        Perform exactly one image generation request.
        """

        self._validate_prompt(prompt)
        self._validate_image(image_bytes, mime_type)

        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type=mime_type,
        )

        return self.generate_once(
            contents=[image_part, prompt],
            config=config,
        )

    def _generate_with_retry(
        self,
        contents: Any,
        config: dict | None = None,
    ) -> LLMResponse:

        for attempt in range(1, self.MAX_ATTEMPTS + 1):

            try:

                return self.generate_once(
                    contents=contents,
                    config=config,
                )

            except Exception as exc:

                if (
                    attempt >= self.MAX_ATTEMPTS
                    or not self._is_retryable(exc)
                ):

                    logger.exception(
                        "Gemini generation failed on attempt %s.",
                        attempt,
                    )

                    raise

                status_code = self._get_status_code(exc)

                if status_code == 429:
                    delay = 15 * (attempt + 1)

                else:
                    delay = self.RETRY_DELAYS[
                        min(
                            attempt - 1,
                            len(self.RETRY_DELAYS) - 1,
                        )
                    ]

                logger.warning(
                    "Gemini request failed on attempt %s. "
                    "Retrying in %s seconds. Error: %s",
                    attempt,
                    delay,
                    exc,
                )

                time.sleep(delay)

        raise RuntimeError(
            "Gemini generation failed."
        )

    def generate(
        self,
        prompt: str,
        config: dict | None = None,
    ) -> LLMResponse:

        self._validate_prompt(prompt)

        return self._generate_with_retry(
            contents=prompt,
            config=config,
        )

    def generate_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:

        self._validate_prompt(prompt)

        self._validate_image(
            image_bytes,
            mime_type,
        )

        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type=mime_type,
        )

        return self._generate_with_retry(
            contents=[
                image_part,
                prompt,
            ],
            config=config,
        )
