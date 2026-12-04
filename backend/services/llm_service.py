
import json
import os
import time
import logging

from pathlib import Path
from contextlib import nullcontext

import httpx

from dotenv import load_dotenv

from llm.llm_factory import get_llm_provider
from llm.base_llm import LLMResponse



ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

load_dotenv(dotenv_path=ENV_PATH)

logger = logging.getLogger(__name__)



LANGFUSE_ENABLED = (
    os.getenv("LANGFUSE_ENABLED", "false").strip().lower()
    in {"true", "1", "yes", "on"}
)

LANGFUSE_LOG_CONTENT = (
    os.getenv("LANGFUSE_LOG_CONTENT", "false").strip().lower()
    in {"true", "1", "yes", "on"}
)



provider = get_llm_provider()

PROVIDER_NAME = provider.__class__.__name__

MODEL_NAME = provider.model_name

logger.info(
    "LLM provider initialized: %s | Model: %s",
    PROVIDER_NAME,
    MODEL_NAME,
)




langfuse = None

if LANGFUSE_ENABLED:
    try:
        from langfuse import get_client

        langfuse = get_client()

        logger.info(
            "Langfuse generation tracing initialized"
        )

    except Exception:
        logger.exception(
            "Could not initialize Langfuse. "
            "LLM generation will continue without tracing."
        )




MAX_ATTEMPTS = 4

RETRY_DELAYS = (2, 5, 10)

RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
}

NETWORK_EXCEPTIONS = (
    httpx.TimeoutException,
    httpx.TransportError,
    ConnectionError,
    TimeoutError,
)



def _get_status_code(exc: Exception) -> int | None:
    """
    Extract an HTTP status code from provider exceptions.

    Supports common exception attributes used by
    different LLM provider SDKs.
    """

    status_code = getattr(exc, "code", None)

    if status_code is None:
        status_code = getattr(exc, "status_code", None)

    try:
        return (
            int(status_code)
            if status_code is not None
            else None
        )

    except (TypeError, ValueError):
        return None


def _is_retryable_error(exc: Exception) -> bool:
    """
    Determine whether a provider error should be retried.
    """

    if isinstance(exc, NETWORK_EXCEPTIONS):
        return True

    status_code = _get_status_code(exc)

    return status_code in RETRYABLE_STATUS_CODES


def _get_retry_delay(
    attempt: int,
    status_code: int | None = None,
) -> int:
    """
    Calculate retry delay based on the error type.
    """

    if status_code == 429:
        return 15 * (attempt + 1)

    return RETRY_DELAYS[
        min(attempt, len(RETRY_DELAYS) - 1)
    ]



def _get_usage_details(response) -> dict:
    """
    Extract standardized token usage from LLMResponse.

    Every provider should return usage in this format:

    {
        "input": 100,
        "output": 50,
        "total": 150
    }
    """

    usage = getattr(response, "usage", None)

    if not isinstance(usage, dict):
        return {}

    return {
        key: value
        for key, value in usage.items()
        if value is not None
    }



def _get_langfuse_input(contents):
    """
    Prepare safe input for Langfuse.

    Raw image bytes are never logged.
    """

    if isinstance(contents, str):

        if LANGFUSE_LOG_CONTENT:
            return contents

        return {
            "prompt_characters": len(contents),
            "content_logging": "disabled",
        }

    if isinstance(contents, list):

        text_parts = [
            item
            for item in contents
            if isinstance(item, str)
        ]

        image_part_count = sum(
            1
            for item in contents
            if not isinstance(item, str)
        )

        return {
            "prompt": (
                "\n".join(text_parts)
                if LANGFUSE_LOG_CONTENT
                else "[Image prompt logging disabled]"
            ),
            "image_parts": image_part_count,
            "content_logging": LANGFUSE_LOG_CONTENT,
        }

    return {
        "content_type": type(contents).__name__,
    }



def _start_llm_generation(
    contents,
    generation_config: dict,
    attempt: int,
):
    """
    Start a Langfuse Generation observation.

    Each provider API attempt gets its own observation.
    """

    if not langfuse:
        return nullcontext(None)

    try:

        observation_input = _get_langfuse_input(
            contents
        )

        return langfuse.start_as_current_observation(
            as_type="generation",
            name="llm-generate-content",
            model=MODEL_NAME,
            input=observation_input,
            metadata={
                "provider": PROVIDER_NAME,
                "model": MODEL_NAME,
                "attempt": attempt + 1,
                "max_attempts": MAX_ATTEMPTS,
                "generation_config_fields": list(
                    generation_config.keys()
                ),
                "content_logging": LANGFUSE_LOG_CONTENT,
            },
        )

    except Exception:

        logger.exception(
            "Could not start Langfuse generation observation"
        )

        return nullcontext(None)


def _update_generation(
    observation,
    response=None,
    generated_text: str | None = None,
    error: Exception | None = None,
):
    """
    Safely update Langfuse with generation details.

    Token usage is read from the standardized LLMResponse.
    """

    if observation is None:
        return

    try:

        if error is not None:

            observation.update(
                level="ERROR",
                status_message=str(error),
                output={
                    "error": str(error),
                    "error_type": type(error).__name__,
                },
            )

            return

        output = (
            generated_text
            if LANGFUSE_LOG_CONTENT
            else {
                "response_characters": len(
                    generated_text or ""
                ),
                "content_logging": "disabled",
            }
        )

        update_data = {
            "output": output,
        }

        usage_details = _get_usage_details(
            response
        )

        if usage_details:
            update_data["usage_details"] = usage_details

        observation.update(
            **update_data
        )

    except Exception:

        logger.exception(
            "Could not update Langfuse generation observation"
        )




def _validate_contents(contents):
    """
    Validate text-only or multimodal contents.

    Supported:
    - Non-empty string prompts
    - Non-empty lists containing at least one text prompt
    """

    if isinstance(contents, str):

        if not contents.strip():
            raise ValueError(
                "Prompt cannot be empty"
            )

        return

    if isinstance(contents, list):

        if not contents:
            raise ValueError(
                "Contents cannot be empty"
            )

        if not any(
            isinstance(item, str) and item.strip()
            for item in contents
        ):
            raise ValueError(
                "Contents must include a text prompt"
            )

        return

    raise TypeError(
        "contents must be a string or a list"
    )




def _generate_with_retry(
    contents,
    generation_config: dict | None,
    generation_function,
):
    """
    Execute provider generation with centralized retry
    handling and Langfuse tracing.

    generation_function performs exactly one API request.

    Every provider must return an LLMResponse object.
    """

    _validate_contents(contents)

    generation_config = generation_config or {}

    for attempt in range(MAX_ATTEMPTS):

        try:

            logger.info(
                "Sending request using provider %s "
                "and model %s (attempt %s/%s)",
                PROVIDER_NAME,
                MODEL_NAME,
                attempt + 1,
                MAX_ATTEMPTS,
            )

            with _start_llm_generation(
                contents,
                generation_config,
                attempt,
            ) as generation:

                try:

                    result = generation_function()

                    if not isinstance(result, LLMResponse):
                        raise TypeError(
                            "Provider must return an LLMResponse object."
                        )

                    generated_text = (
                        result.text or ""
                    ).strip()

                    if not generated_text:

                        raise RuntimeError(
                            f"{PROVIDER_NAME} returned an empty response"
                        )

                    _update_generation(
                        generation,
                        response=result,
                        generated_text=generated_text,
                    )

                except Exception as exc:

                    _update_generation(
                        generation,
                        error=exc,
                    )

                    raise

            logger.info(
                "LLM response received successfully "
                "from %s",
                PROVIDER_NAME,
            )

            return LLMResponse(
                text=generated_text,
                raw_response=result.raw_response,
                usage=result.usage,
                metadata=result.metadata,
            )

        except Exception as exc:

            if not _is_retryable_error(exc):

                logger.exception(
                    "Non-retryable %s generation error",
                    PROVIDER_NAME,
                )

                raise

            if attempt == MAX_ATTEMPTS - 1:

                logger.exception(
                    "%s generation failed after all retry attempts",
                    PROVIDER_NAME,
                )

                raise

            status_code = _get_status_code(exc)

            delay = _get_retry_delay(
                attempt,
                status_code,
            )

            logger.warning(
                "%s request failed. Status: %s. "
                "Error: %s. Retrying in %s seconds (%s/%s)",
                PROVIDER_NAME,
                status_code,
                exc,
                delay,
                attempt + 2,
                MAX_ATTEMPTS,
            )

            time.sleep(delay)

    raise RuntimeError(
        f"{PROVIDER_NAME} request failed after all retry attempts"
    )



def generate_content_with_retry(
    contents: str | list,
    config: dict | None = None,
):
    """
    Generate content using the configured LLM provider.

    Supports:

    1. Text-only prompts:
       contents="Explain this document"

    2. Multimodal content lists:
       contents=[provider_specific_content, "Describe this image"]

    Returns:
    - response.text
    - response.raw_response
    - response.usage
    - response.metadata
    """

    _validate_contents(contents)

    if config is not None and not isinstance(config, dict):
        raise TypeError(
            "config must be a dictionary"
        )

    generation_config = config or {}

    return _generate_with_retry(
        contents=contents,
        generation_config=generation_config,
        generation_function=lambda: provider.generate_once(
            contents=contents,
            config=generation_config,
        ),
    )


def generate_content_with_image(
    prompt: str,
    image_bytes: bytes,
    mime_type: str = "image/png",
    config: dict | None = None,
):
    """
    Generate content using the configured LLM provider.

    The provider handles image-specific content construction.
    """

    if not isinstance(prompt, str) or not prompt.strip():

        raise ValueError(
            "Prompt cannot be empty"
        )

    if not isinstance(image_bytes, bytes) or not image_bytes:

        raise ValueError(
            "A valid image is required"
        )

    if config is not None and not isinstance(config, dict):
        raise TypeError(
            "config must be a dictionary"
        )

    generation_config = config or {}

    contents_for_logging = [
        "[IMAGE DATA]",
        prompt,
    ]

    logger.info(
        "Sending image to %s. MIME type: %s",
        PROVIDER_NAME,
        mime_type,
    )

    return _generate_with_retry(
        contents=contents_for_logging,
        generation_config=generation_config,
        generation_function=lambda: provider.generate_with_image_once(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            config=generation_config,
        ),
    )



def generate_diagram_summary(
    image_bytes: bytes,
    mime_type: str = "image/png",
    context: str | None = None,
) -> str:
    """
    Analyze a diagram, figure, chart, flowchart or other
    visual region using the configured LLM provider.

    Returns a structured Markdown description.
    """

    if not isinstance(image_bytes, bytes) or not image_bytes:

        raise ValueError(
            "A valid diagram image is required"
        )

    if mime_type not in {
        "image/png",
        "image/jpeg",
        "image/webp",
    }:

        raise ValueError(
            f"Unsupported diagram image MIME type: {mime_type}"
        )

    if context is not None and not isinstance(context, str):

        raise TypeError(
            "Diagram context must be a string"
        )

    document_context = (
        context.strip()
        if isinstance(context, str)
        else ""
    )

    context_section = (
        f"""
ADDITIONAL DOCUMENT CONTEXT:
{document_context}

Use this context only to clarify the visual.
Do not assume that information absent from the image
is visibly represented in the diagram.
"""
        if document_context
        else ""
    )

    prompt = f"""
You are an expert document-analysis assistant.

Analyze the supplied visual region from a PDF document.

The image may contain:
- A flowchart
- A process diagram
- A system architecture
- A network diagram
- A technical drawing
- A workflow
- A chart or graph
- An organizational diagram
- A schematic
- An infographic
- A scientific illustration
- A general figure or image

Your task is to explain what is actually visible in the image
so that a user can understand it without repeatedly referring
to the original PDF.

IMPORTANT ACCURACY RULES:

1. Base the explanation on the supplied image.
2. Do not invent missing labels, components, values or relationships.
3. Preserve visible technical terms, names, labels and numbers.
4. If text is unclear or unreadable, explicitly say so.
5. Do not assume that arrows or connections exist unless they
   are visually supported.
6. Distinguish clearly between visible information and
   reasonable interpretation.
7. If the image is not a diagram, describe its actual visual
   content instead of forcing a diagram interpretation.
8. Do not repeat the same information in multiple sections.
9. Do not mention that you are an AI model.

{context_section}

RETURN THE RESULT IN THE FOLLOWING MARKDOWN STRUCTURE:

# [Short descriptive title]

## Visual Type
Identify the type of visual, such as flowchart, architecture
diagram, chart, technical drawing, or general figure.

## Overview
Explain the overall purpose and what the visual represents.
Keep this concise but informative.

## Main Components
List the important visible components, entities, labels,
sections or elements.

For each component, explain its role when that role is
supported by the image.

## Relationships and Connections
Explain how the visible components are connected or related.

For flowcharts and process diagrams, describe the direction
of arrows and the sequence of operations.

For architecture diagrams, explain the visible relationships
between modules or layers.

For charts, describe the axes, categories, trends and values
that are readable.

If no meaningful connections are visible, state that clearly.

## Process Flow
Include this section only when the image contains a clear
sequence or workflow.

Describe the sequence in numbered steps.

## Key Observations
List the most important details a user should understand
from this visual.

## Extracted Labels
Include important readable labels, values or terminology
when they add value.

Do not include this section if there is nothing useful to list.

OUTPUT REQUIREMENTS:

- Return Markdown only.
- Use clear and professional language.
- Avoid unnecessary repetition.
- Keep the description proportional to the complexity
  of the image.
- Do not create empty headings.
- Do not add generic introductions or conclusions.
- Do not fabricate information.
"""

    logger.info(
        "Generating diagram summary using %s. "
        "MIME type: %s, context_available=%s",
        PROVIDER_NAME,
        mime_type,
        bool(document_context),
    )

    response = generate_content_with_image(
        prompt=prompt,
        image_bytes=image_bytes,
        mime_type=mime_type,
        config={
            "temperature": 0.2,
            "max_output_tokens": 4096,
        },
    )

    summary = (
        response.text or ""
    ).strip()

    if not summary:

        raise RuntimeError(
            "LLM returned an empty diagram summary"
        )

    logger.info(
        "Diagram summary generated successfully. "
        "Characters: %s",
        len(summary),
    )

    return summary



def generate_summary(text: str) -> str:
    """
    Generate a concise, document-grounded summary.

    Used for hierarchical document indexing.
    """

    if not text or not text.strip():

        return "No text available to summarize."

    prompt = f"""
You are summarizing a section of a document for a hierarchical
document index.

Create a concise summary that:
- Preserves the main topics, facts, names, and technical terms.
- Includes important details useful for answering questions later.
- Does not introduce facts that are absent from the source.
- Uses clear, factual language.

Return only the summary.

DOCUMENT SECTION:
{text}
"""

    response = generate_content_with_retry(
        prompt
    )

    summary = (
        response.text or ""
    ).strip()

    if not summary:

        raise RuntimeError(
            "LLM returned an empty summary"
        )

    return summary



def understand_query(question: str) -> dict:
    """
    Analyze a question for hierarchical,
    vectorless document retrieval.
    """

    if not isinstance(question, str) or not question.strip():

        raise ValueError(
            "Question cannot be empty"
        )

    prompt = f"""
You are the query-understanding component of a vectorless,
hierarchical document retrieval system.

Analyze the user's question and return a JSON object containing
exactly these fields:

1. topic: A string describing the main subject of the question.
2. keywords: A list of important search terms from the question.
3. information_needed: A string describing what information
   is required to answer the question.

Rules:
- Do not answer the question.
- Do not assume facts about any document.
- Extract useful search terms from the question.
- Preserve names, technologies, and important phrases.
- Return valid JSON only, without Markdown fences.

Example output:
{{
    "topic": "backend technologies",
    "keywords": ["backend", "technologies", "worked with"],
    "information_needed": "Identify the backend technologies mentioned in the relevant document sections."
}}

USER QUESTION:
{question}
"""

    response = generate_content_with_retry(
        prompt,
        config={
            "response_mime_type": "application/json",
            "temperature": 0.2,
        },
    )

    result = (
        response.text or ""
    ).strip()

    if not result:

        raise RuntimeError(
            "LLM returned an empty query analysis"
        )

    try:

        parsed = json.loads(result)

    except json.JSONDecodeError as exc:

        raise RuntimeError(
            "LLM returned invalid JSON for query understanding"
        ) from exc

    if not isinstance(parsed, dict):

        raise RuntimeError(
            "LLM returned an unexpected query format"
        )

    topic = parsed.get("topic")

    keywords = parsed.get("keywords")

    information_needed = parsed.get(
        "information_needed"
    )

    if (
        not isinstance(topic, str)
        or not topic.strip()
        or not isinstance(keywords, list)
        or not all(
            isinstance(keyword, str)
            for keyword in keywords
        )
        or not isinstance(information_needed, str)
        or not information_needed.strip()
    ):

        raise RuntimeError(
            "LLM returned an unexpected query format"
        )

    return {
        "topic": topic.strip(),
        "keywords": keywords,
        "information_needed": information_needed.strip(),
    }
