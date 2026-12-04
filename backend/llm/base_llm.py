
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    """
    Standard response format shared by all LLM providers.
    """

    text: str
    raw_response: Any = None

    usage: dict = field(default_factory=dict)

    metadata: dict = field(default_factory=dict)


class BaseLLM(ABC):
    """
    Common interface for all LLM providers.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def generate(
        self,
        prompt: str,
        config: dict | None = None,
    ) -> LLMResponse:
        pass

    @abstractmethod
    def generate_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:
        pass

    @abstractmethod
    def generate_once(
        self,
        contents: Any,
        config: dict | None = None,
    ) -> LLMResponse:
        pass

    @abstractmethod
    def generate_with_image_once(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        config: dict | None = None,
    ) -> LLMResponse:
        pass
