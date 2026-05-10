"""Configuracao centralizada e funcoes compartilhadas do agente RAG.

Este modulo carrega as variaveis de ambiente e expoe funcoes para
inicializar embeddings, LLM e obter o nome da collection no pgVector,
garantindo consistencia entre ingestao e busca.
"""

import os
from dotenv import load_dotenv

load_dotenv()

PDF_PATH: str | None = os.getenv("PDF_PATH")
DATABASE_URL: str | None = os.getenv("DATABASE_URL")
PG_VECTOR_COLLECTION_NAME: str | None = os.getenv("PG_VECTOR_COLLECTION_NAME")
PROVIDER: str = os.getenv("PROVIDER", "openai")

OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL: str | None = os.getenv("OPENAI_EMBEDDING_MODEL")
OPENAI_LLM_MODEL: str | None = os.getenv("OPENAI_LLM_MODEL")

GOOGLE_API_KEY: str | None = os.getenv("GOOGLE_API_KEY")
GOOGLE_EMBEDDING_MODEL: str | None = os.getenv("GOOGLE_EMBEDDING_MODEL")
GOOGLE_LLM_MODEL: str | None = os.getenv("GOOGLE_LLM_MODEL")


class MissingConfigError(ValueError):
    """Levantada quando uma variavel obrigatoria nao esta configurada no .env."""
    pass


def _require(var: str | None, name: str) -> str:
    """Valida que uma variavel de ambiente esta preenchida.

    Args:
        var: Valor da variavel.
        name: Nome da variavel para a mensagem de erro.

    Returns:
        O valor da variavel garantidamente nao-nulo.

    Raises:
        MissingConfigError: Se a variavel estiver vazia ou None.
    """
    if not var:
        raise MissingConfigError(f"{name} nao configurado no .env")
    return var


def get_collection_name() -> str:
    """Retorna o nome da collection no pgVector com sufixo do provider.

    O sufixo evita conflitos de dimensoes entre embeddings de provedores
    diferentes (ex: OpenAI 1536 vs Gemini 3072).

    Returns:
        Nome da collection no formato '{PG_VECTOR_COLLECTION_NAME}_{PROVIDER}'.

    Raises:
        MissingConfigError: Se PG_VECTOR_COLLECTION_NAME ou PROVIDER nao
            estiverem configurados.
    """
    base = _require(PG_VECTOR_COLLECTION_NAME, "PG_VECTOR_COLLECTION_NAME")
    provider = _require(PROVIDER, "PROVIDER")
    return f"{base}_{provider}"


def get_embeddings():
    """Inicializa o modelo de embeddings baseado no PROVIDER.

    Returns:
        Instancia de OpenAIEmbeddings ou GoogleGenerativeAIEmbeddings.

    Raises:
        MissingConfigError: Se o modelo do provider ativo nao estiver
            configurado no .env.
    """
    if PROVIDER == "gemini":
        model = _require(GOOGLE_EMBEDDING_MODEL, "GOOGLE_EMBEDDING_MODEL")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=model)
    else:
        model = _require(OPENAI_EMBEDDING_MODEL, "OPENAI_EMBEDDING_MODEL")
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=model)


def get_llm():
    """Inicializa o modelo de LLM baseado no PROVIDER.

    Returns:
        Instancia de ChatOpenAI ou ChatGoogleGenerativeAI.

    Raises:
        MissingConfigError: Se o modelo do provider ativo nao estiver
            configurado no .env.
    """
    if PROVIDER == "gemini":
        model = _require(GOOGLE_LLM_MODEL, "GOOGLE_LLM_MODEL")
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model)
    else:
        model = _require(OPENAI_LLM_MODEL, "OPENAI_LLM_MODEL")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model)
