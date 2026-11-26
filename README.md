# 📚 Assistente de Estudos com Banco Vetorial + RAG

Trabalho de Composição – Projeto de Banco de Dados (3ª Nota)

## Descrição e objetivo

Aplicação que permite ao usuário enviar documentos PDF (slides, apostilas, artigos) e fazer perguntas em linguagem natural. O sistema localiza, por **similaridade semântica**, os trechos mais relevantes no **banco de dados vetorial** e os utiliza como contexto para que a IA gere a resposta (**RAG**). A interface mostra a resposta e os trechos recuperados, com o respectivo score de similaridade.

## Tecnologias

| Componente | Tecnologia |
|---|---|
| Linguagem / Interface | Python + Streamlit |
| Banco de dados vetorial | ChromaDB (persistente, métrica cosseno) |
| Embeddings | Gemini `gemini-embedding-001` |
| LLM | Gemini `gemini-2.5-flash` |
| Leitura de PDF | pypdf |

## Arquitetura (fluxo RAG)

```
INGESTÃO:  PDF -> texto por página -> chunks (800 chars, overlap 150)
           -> embeddings (Gemini) -> ChromaDB (vetor + texto + metadados)

CONSULTA:  pergunta -> embedding -> busca top-4 por similaridade no ChromaDB
           -> chunks entram no prompt como contexto -> Gemini gera a resposta
           -> interface exibe resposta + trechos usados + score
```

## Como executar

1. Clone o repositório e entre na pasta:
   ```bash
   git clone <url-do-repositorio>
   cd projeto-rag
   ```
2. Crie o ambiente e instale as dependências:
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Gere uma chave gratuita em https://aistudio.google.com/apikey e crie um arquivo `.env` na raiz:
   ```
   GEMINI_API_KEY=sua_chave_aqui
   ```
4. Execute:
   ```bash
   streamlit run app.py
   ```

## Como usar

1. Na barra lateral, envie um ou mais PDFs. A indexação é automática: a base é refeita somente com os arquivos enviados.
2. Aguarde o contador de chunks subir.
3. Digite uma pergunta no campo de chat.
4. Veja a resposta e abra **Trechos recuperados** para conferir a busca vetorial.

Ao remover os PDFs da lista, a base vetorial é apagada.

## Estrutura

```
projeto-rag/
├── app.py            # ingestão, busca vetorial, RAG e interface
├── requirements.txt
├── .env.example      # modelo do arquivo .env (a chave real não é versionada)
├── .gitignore
└── README.md
```

## Autores

- Vladimir Gustavo Melo da Silva 
- João Eduardo de Sousa Pessoa
