"""Pipeline de ingestao de PDF no pgVector.

Carrega um PDF, divide em chunks, gera embeddings e persiste
no PostgreSQL com extensao pgVector.
"""

import sys
import os

_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector

from config import (
    PDF_PATH,
    DATABASE_URL,
    PROVIDER,
    OPENAI_EMBEDDING_MODEL,
    GOOGLE_EMBEDDING_MODEL,
    get_collection_name,
    get_embeddings,
    MissingConfigError,
)


def ingest_pdf() -> None:
    """Executa o pipeline completo de ingestao do PDF.

    Passos:
        1. Valida variaveis obrigatorias.
        2. Carrega o PDF com PyPDFLoader.
        3. Divide em chunks (1000/150).
        4. Inicializa embeddings conforme PROVIDER.
        5. Persiste no PGVector na collection apropriada.

    Raises:
        MissingConfigError: Se alguma variavel obrigatoria nao estiver
            configurada no .env.
    """
    if not PDF_PATH:
        raise MissingConfigError("PDF_PATH nao configurado no .env")
    if not DATABASE_URL:
        raise MissingConfigError("DATABASE_URL nao configurado no .env")

    print(f"Carregando PDF: {PDF_PATH}")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"Paginas carregadas: {len(documents)}")

    print("Dividindo em chunks (1000/150)...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    print(f"Chunks gerados: {len(chunks)}")

    model_name = GOOGLE_EMBEDDING_MODEL if PROVIDER == "gemini" else OPENAI_EMBEDDING_MODEL
    print(f"Inicializando embeddings -> provider: {PROVIDER}, modelo: {model_name}")
    embeddings = get_embeddings()

    collection_name = get_collection_name()
    print(f"Conectando ao PGVector -> collection: {collection_name}")
    vector_store = PGVector(
        connection=DATABASE_URL,
        collection_name=collection_name,
        embeddings=embeddings,
    )

    print("Inserindo chunks no banco...")
    vector_store.add_documents(chunks)

    print(f"Ingestao concluida! {len(chunks)} chunks persistidos.")


if __name__ == "__main__":
    ingest_pdf()