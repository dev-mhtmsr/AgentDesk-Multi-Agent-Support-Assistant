"""
LLM factory — returns a LangChain chat model for whichever provider the user
configured in .env. This is the single choke point for BYOK: every agent
node in the graph calls `get_chat_model()` instead of constructing a client
directly, so swapping providers or keys never requires touching agent logic.
"""
from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings


def get_chat_model(temperature: float = 0.2) -> BaseChatModel:
    settings = get_settings()
    settings.validate_llm_key()

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            temperature=temperature,
        )

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")
