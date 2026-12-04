
import os


def get_llm_provider(provider_name: str | None = None):
    """
    Initialize and return the selected LLM provider.

    Supported providers:
        - gemini
        - groq
        - claude
        - openai
        - kimi
        - deepseek
    """

    provider_name = (
        provider_name or os.getenv("LLM_PROVIDER", "gemini")
    ).strip().lower()

    # --------------------------------------------------
    # GEMINI
    # --------------------------------------------------
    if provider_name == "gemini":
        from .gemini_provider import GeminiProvider

        api_key = os.getenv("GEMINI_API_KEY")
        model_name = os.getenv(
            "GEMINI_MODEL", "gemini-3.6-flash"
        )

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing.")

        return GeminiProvider(
            api_key=api_key,
            model_name=model_name,
        )

    # --------------------------------------------------
    # GROQ
    # --------------------------------------------------
    elif provider_name == "groq":
        from .groq_provider import GroqProvider

        api_key = os.getenv("GROQ_API_KEY")
        model_name = os.getenv(
            "GROQ_MODEL", "qwen/qwen3.8-27b"
        )

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing.")

        return GroqProvider(
            api_key=api_key,
            model_name=model_name,
        )

    # --------------------------------------------------
    # CLAUDE
    # --------------------------------------------------
    elif provider_name == "claude":
        from .claude_provider import ClaudeProvider

        api_key = os.getenv("ANTHROPIC_API_KEY")
        model_name = os.getenv(
            "ANTHROPIC_MODEL", "claude-sonnet-5-5"
        )

        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is missing.")

        return ClaudeProvider(
            api_key=api_key,
            model_name=model_name,
        )

    # --------------------------------------------------
    # OPENAI
    # --------------------------------------------------
    elif provider_name == "openai":
        from .openai_provider import OpenAIProvider

        api_key = os.getenv("OPENAI_API_KEY")
        model_name = os.getenv(
            "OPENAI_MODEL", "gpt-4.1"
        )

        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing.")

        return OpenAIProvider(
            api_key=api_key,
            model_name=model_name,
        )

    # --------------------------------------------------
    # KIMI
    # --------------------------------------------------
    elif provider_name == "kimi":
        from .kimi_provider import KimiProvider

        api_key = os.getenv("KIMI_API_KEY")
        model_name = os.getenv(
            "KIMI_MODEL", "kimi-k2.5"
        )
        base_url = os.getenv(
            "KIMI_BASE_URL", "https://api.moonshot.ai/v1"
        )

        if not api_key:
            raise ValueError("KIMI_API_KEY is missing.")

        return KimiProvider(
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
        )

    # --------------------------------------------------
    # DEEPSEEK
    # --------------------------------------------------
    elif provider_name == "deepseek":
        from .deepseek_provider import DeepSeekProvider

        api_key = os.getenv("DEEPSEEK_API_KEY")
        model_name = os.getenv(
            "DEEPSEEK_MODEL", "deepseek-chat"
        )
        base_url = os.getenv(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        )

        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is missing.")

        return DeepSeekProvider(
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
        )

    # --------------------------------------------------
    # UNSUPPORTED PROVIDER
    # --------------------------------------------------
    else:
        supported_providers = [
            "gemini",
            "groq",
            "claude",
            "openai",
            "kimi",
            "deepseek",
        ]

        raise ValueError(
            f"Unsupported LLM provider: {provider_name}. "
            f"Supported providers: {', '.join(supported_providers)}"
        )
