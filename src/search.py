"""Busca vetorial e resposta via LLM baseada no conteudo do PDF.

Vetoriza a pergunta do usuario, busca os chunks mais relevantes no
pgVector e monta um prompt para a LLM responder estritamente com base
no contexto recuperado.
"""

import sys
import os

_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from langchain_core.prompts import PromptTemplate
from langchain_postgres import PGVector

from config import (
    DATABASE_URL,
    PROVIDER,
    OPENAI_LLM_MODEL,
    GOOGLE_LLM_MODEL,
    get_collection_name,
    get_embeddings,
    get_llm,
    MissingConfigError,
)

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def search_prompt(question: str | None = None) -> str:
    """Busca os chunks relevantes e invoca a LLM para responder.

    Args:
        question: Pergunta do usuario.

    Returns:
        Resposta da LLM baseada apenas no contexto recuperado.

    Raises:
        MissingConfigError: Se DATABASE_URL nao estiver configurado.
        ValueError: Se a pergunta for vazia.
    """
    if not question:
        raise ValueError("A pergunta nao pode ser vazia")
    if not DATABASE_URL:
        raise MissingConfigError("DATABASE_URL nao configurado no .env")

    embeddings = get_embeddings()

    collection_name = get_collection_name()
    vector_store = PGVector(
        connection=DATABASE_URL,
        collection_name=collection_name,
        embeddings=embeddings,
    )

    docs = vector_store.similarity_search_with_score(question, k=10)

    if not docs:
        return "Nao tenho informacoes necessarias para responder sua pergunta."

    contexto = "\n---\n".join([doc.page_content for doc, _score in docs])

    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

    print(f"Inicializando LLM -> provider: {PROVIDER}")
    llm = get_llm()

    chain = prompt | llm
    response = chain.invoke({"contexto": contexto, "pergunta": question})
    return response.content