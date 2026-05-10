# Desafio MBA Engenharia de Software com IA - Full Cycle

Agente de ingestao e busca em PDF usando LangChain, PostgreSQL + pgVector e LLMs (OpenAI / Google Gemini).

## O que faz esta aplicacao

Esta aplicacao permite:
1. **Ingestao**: Ler um arquivo PDF, dividir em chunks, gerar embeddings e armazenar em um banco PostgreSQL com extensao pgVector.
2. **Busca via CLI**: Fazer perguntas no terminal e receber respostas baseadas **apenas** no conteudo do PDF.

Se a informacao nao estiver no PDF, o agente responde:
> "Nao tenho informacoes necessarias para responder sua pergunta."

## Exemplo de uso no CLI

```
Faca sua pergunta:
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhoes de reais.

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Nao tenho informacoes necessarias para responder sua pergunta.
```

## Tecnologias

- **Linguagem**: Python 3.10+
- **Framework**: LangChain
- **Banco de dados**: PostgreSQL 17 + pgVector (via Docker)
- **Embeddings**: OpenAI (`text-embedding-3-small`) ou Google Gemini (`gemini-embedding-2`)
- **LLM para respostas**: OpenAI (`gpt-5-nano`) ou Google Gemini (`gemini-2.5-flash-lite` / `gemini-3.1-flash-lite-preview`)
- **PDF Loader**: PyPDFLoader
- **Text Splitter**: RecursiveCharacterTextSplitter

## Escolha do provedor (OpenAI vs Gemini)

Um unico campo controla tanto **embeddings** quanto **LLM**:

| Variavel | Valores validos | Descricao |
|----------|-----------------|-----------|
| `PROVIDER` | `openai` ou `gemini` | Define o provedor para embeddings e respostas |

### Modelos configuraveis

```env
# OpenAI
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_LLM_MODEL=gpt-5-nano

# Google Gemini
GOOGLE_EMBEDDING_MODEL=gemini-embedding-2
GOOGLE_LLM_MODEL=gemini-2.5-flash-lite
```

### Nota sobre modelo de embedding do Gemini

A documentacao original do projeto indicava o modelo `models/embedding-001`. No entanto, a Google deprecou este modelo e ele nao e mais aceito pela API Gemini (retorna erro 404). Por este motivo, o projeto foi ajustado para utilizar o modelo atual:

| Modelo indicado na doc | Modelo utilizado neste projeto | Motivo |
|------------------------|-------------------------------|--------|
| `models/embedding-001` | `gemini-embedding-2` | `models/embedding-001` foi deprecado pela Google e retorna erro 404 na API |

Se voce estiver seguindo a documentacao do desafio, saiba que o modelo foi atualizado para garantir compatibilidade com a API Gemini atual.

### Segregacao automatica de collections

O projeto segrega automaticamente as collections no pgVector com base no valor de `PROVIDER`, evitando conflitos de dimensoes entre embeddings de diferentes provedores (OpenAI = 1536 dimensoes; Gemini = 3072 dimensoes).

| Variavel base | Valor de `PROVIDER` | Collection final usada |
|---------------|---------------------|------------------------|
| `pdf_documents` | `openai` | `pdf_documents_openai` |
| `pdf_documents` | `gemini` | `pdf_documents_gemini` |

**Nao e necessario alterar `PG_VECTOR_COLLECTION_NAME` ao trocar de provedor.** Basta mudar `PROVIDER` e executar `python src/ingest.py` novamente. A collection e criada automaticamente com o sufixo correspondente.

### Como saber qual provedor esta ativo

Ao executar `python src/ingest.py`, o terminal exibe:

```
Inicializando embeddings -> provider: openai, modelo: text-embedding-3-small
```

ou

```
Inicializando embeddings -> provider: gemini, modelo: gemini-embedding-2
```

## Requisitos

- Python 3.10 ou superior
- Docker e Docker Compose
- Chave de API da [OpenAI](https://platform.openai.com/) ou [Google Gemini](https://aistudio.google.com/app/apikey)

## Como subir a aplicacao

### 1. Configurar ambiente

Crie e ative um ambiente virtual:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

Instale as dependencias:

```bash
pip install -r requirements.txt
```

### 2. Configurar variaveis de ambiente

Copie o arquivo de exemplo:

```bash
cp .env.example .env
```

Edite `.env` e preencha as variaveis:

```env
# Provedor: openai ou gemini (afeta embeddings e LLM)
PROVIDER=openai

# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_LLM_MODEL=gpt-5-nano

# Google Gemini
GOOGLE_API_KEY=AI...
GOOGLE_EMBEDDING_MODEL=gemini-embedding-2
GOOGLE_LLM_MODEL=gemini-2.5-flash-lite

# Banco de dados
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag
PG_VECTOR_COLLECTION_NAME=pdf_documents

# Caminho do PDF
PDF_PATH=document.pdf
```

### 3. Subir o banco de dados

```bash
docker compose up -d
```

Aguarde ate que o container `postgres_rag` esteja `healthy`. O container `bootstrap_vector_ext` criara a extensao `vector` automaticamente.

Verifique o status:

```bash
docker compose ps
```

### 4. Ingerir o PDF

Execute o script de ingestao para carregar o PDF, dividir em chunks e armazenar os vetores:

```bash
python src/ingest.py
```

**Parametros de ingestao**:
- Chunk size: 1000 caracteres
- Chunk overlap: 150 caracteres

### 5. Iniciar o chat

Execute o CLI interativo:

```bash
python src/chat.py
```

**Como funciona**:
- Digite sua pergunta sobre o conteudo do PDF
- O sistema busca os 10 chunks mais relevantes no pgVector
- Monta o prompt com o contexto e envia para a LLM
- Exibe a resposta formatada

**Exemplo de interacao**:

```
==================================================
Agente RAG - Desafio MBA Full Cycle
==================================================
Digite sua pergunta sobre o PDF.
Comandos para sair: sair, exit, quit
==================================================

PERGUNTA: Qual o faturamento?
RESPOSTA: O faturamento foi de 10 milhoes de reais.

PERGUNTA: Qual a capital da Franca?
RESPOSTA: Nao tenho informacoes necessarias para responder sua pergunta.

PERGUNTA: sair
Encerrando. Ate logo!
```

**Comandos de saida**: `sair`, `exit` ou `quit`

## Estrutura do projeto

```
.
├── docker-compose.yml          # PostgreSQL + pgVector via Docker
├── requirements.txt            # Dependencias Python
├── .env.example                # Template de variaveis de ambiente
├── .env                        # Variaveis de ambiente (nao versionar!)
├── document.pdf                # PDF para ingestao
├── src/
│   ├── config.py               # Configuracao centralizada (env, embeddings, LLM)
│   ├── ingest.py               # Pipeline de ingestao do PDF
│   ├── search.py               # Busca vetorial + prompt LLM
│   └── chat.py                 # CLI interativo
├── .windsurf/workflows/        # Workflows PRP para guiar o desenvolvimento
│   ├── setup.md                # Setup inicial
│   ├── ingest.md               # Desenvolvimento da ingestao
│   ├── search.md               # Desenvolvimento da busca
│   ├── chat.md                 # Desenvolvimento do CLI
│   └── run.md                  # Execucao completa
└── README.md                   # Este arquivo
```

## Fluxo de dados

```
+-----------+     +-------------------+     +------------------+     +------------------+
| document. | --> | PyPDFLoader       | --> | RecursiveChar.   | --> | OpenAI / Gemini  |
| pdf       |     | (extrai texto)    |     | TextSplitter     |     | Embeddings       |
+-----------+     +-------------------+     | (1000/150)       |     +------------------+
                                              +------------------+              |
                                                                                v
                                              +------------------+     +------------------+
                                              | PostgreSQL       | <-- | Vetores          |
                                              | + pgVector       |     | (1536/768 dims)  |
                                              +------------------+     +------------------+
                                                         ^
                                                         |
+------------------+     +-------------------+     +------------------+
| Usuario (CLI)    | --> | Pergunta vetorizada| --> | similarity_search|
| chat.py          |     | (mesmo embedding)  |     | k=10             |
+------------------+     +-------------------+     +------------------+
                                                         |
                                                         v
                                              +------------------+
                                              | Prompt Template  |
                                              | + Contexto dos   |
                                              |   10 chunks      |
                                              +------------------+
                                                         |
                                                         v
                                              +------------------+
                                              | LLM (OpenAI /    |
                                              |  Gemini)         |
                                              +------------------+
                                                         |
                                                         v
                                              +------------------+
                                              | Resposta baseada |
                                              | apenas no PDF    |
                                              +------------------+
```

