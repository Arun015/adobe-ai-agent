import os

from langchain_core.language_models import BaseChatModel


def get_llm(config: dict) -> BaseChatModel:
    provider = config["llm"]["provider"]
    model_name = config["llm"]["model_name"]
    max_tokens = config["llm"]["max_tokens"]
    temperature = config["llm"]["temperature"]

    if provider == "azure_openai":
        from langchain_openai import AzureChatOpenAI
        return AzureChatOpenAI(
            azure_deployment=model_name,
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            max_tokens=max_tokens,
            temperature=temperature,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        return ChatAnthropic(
            model=model_name,
            max_tokens=max_tokens,
            temperature=temperature,
            anthropic_api_key=api_key,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        return ChatOpenAI(
            model=model_name,
            max_tokens=max_tokens,
            temperature=temperature,
            openai_api_key=api_key,
        )

    raise ValueError(f"Unknown LLM provider: {provider}. Supported: azure_openai, anthropic, openai")
