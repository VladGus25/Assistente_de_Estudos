# Assistente de Estudos com Banco Vetorial + RAG

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B6B?style=for-the-badge&logo=databricks&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Retrieval--Augmented_Generation-blueviolet?style=for-the-badge)

**Projeto de Banco de Dados**

## Descrição e objetivo

Aplicação que permite ao usuário enviar documentos PDF (slides, apostilas e artigos) e fazer perguntas em linguagem natural.

O sistema localiza, por **similaridade semântica**, os trechos mais relevantes no **banco de dados vetorial** e os utiliza como contexto para que a inteligência artificial gere respostas contextualizadas por meio da técnica **RAG (Retrieval-Augmented Generation)**.

A interface apresenta as respostas e os trechos recuperados, incluindo suas respectivas páginas e informações de similaridade.

## Tecnologias

| Componente | Tecnologia |
|---|---|
| Linguagem / Interface | Python + Streamlit |
| Banco de dados vetorial | ChromaDB |
| Embeddings | Gemini `gemini-embedding-001` |
| Modelo de IA | Gemini `gemini-3.5-flash-lite` |
| Leitura de PDF | pypdf |

## Arquitetura (fluxo RAG)

```text
INGESTÃO:
PDF -> extração do texto por página
    -> divisão em chunks (800 caracteres, sobreposição de 150)
    -> geração de embeddings (Gemini)
    -> armazenamento no ChromaDB

CONSULTA:
pergunta -> geração do embedding
         -> busca por similaridade no ChromaDB
         -> recuperação dos trechos relevantes
         -> envio dos trechos como contexto ao Gemini
         -> geração da resposta
         -> exibição da resposta e dos trechos recuperados
```

Na consulta convencional, o sistema recupera os quatro trechos mais relevantes para compor o contexto da resposta.

## Funcionalidades

- Envio e leitura de documentos PDF.
- Extração de texto por página.
- Divisão do conteúdo em chunks.
- Geração de embeddings com Gemini.
- Armazenamento persistente no ChromaDB.
- Busca por similaridade semântica.
- Respostas contextualizadas utilizando RAG.
- Exibição dos trechos recuperados e suas páginas.
- Resumos completos de documentos em lotes.
- Análise de assuntos de um ou vários PDFs.
- Identificação das páginas associadas aos assuntos recuperados.
- Remoção individual de documentos.
- Limpeza completa do índice vetorial.
- Histórico de conversas.

O sistema utiliza identificação por hash para reconhecer documentos já indexados e evitar o reprocessamento quando o conteúdo não foi alterado.

## Como executar

### 1. Clonar o repositório

```bash
git clone https://github.com/VladGus25/Assistente_de_Estudos.git
cd Assistente_de_Estudos
```

### 2. Criar o ambiente virtual

```bash
python -m venv venv
```

No Windows:

```powershell
venv\Scripts\activate
```

No Linux:

```bash
source venv/bin/activate
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 4. Configurar a chave da API Gemini

Gere uma chave gratuita em:

https://aistudio.google.com/apikey

Crie um arquivo `.env` na raiz do projeto e adicione:

```env
GEMINI_API_KEY=sua_chave_aqui
```

Substitua `sua_chave_aqui` pela sua chave real. Não compartilhe esse arquivo nem envie sua chave ao GitHub.

### 5. Executar a aplicação

```bash
streamlit run app.py
```

## Como usar

1. Acesse a aplicação.
2. Na barra lateral, envie um ou mais documentos PDF.
3. Aguarde o processamento e a indexação.
4. Digite uma pergunta sobre o conteúdo dos documentos.
5. Consulte a resposta gerada pela inteligência artificial.
6. Abra **Trechos recuperados** para conferir as informações utilizadas como contexto.

Também é possível solicitar resumos e análises dos documentos, inclusive de vários PDFs.

Documentos já indexados podem ser reconhecidos pelo sistema para evitar processamento desnecessário quando seu conteúdo não foi alterado.

A aplicação permite remover documentos individualmente ou limpar todo o índice vetorial.

## Estrutura

```text
Assistente_de_Estudos/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── chroma_db/
```

O diretório `chroma_db` armazena os dados do banco vetorial quando a aplicação é executada localmente. Ele não deve ser enviado ao GitHub.
## Demonstração do projeto

[Assistir ao vídeo](https://drive.google.com/file/d/1eNen-mW_ZrDKcwFvMkDbR7heKXvqyy32/view?usp=sharing)

## Aplicação online

Acesse o Assistente de Estudos:

https://assistentedeestudos-venhaaprender.streamlit.app/

## Repositório GitHub

https://github.com/VladGus25/Assistente_de_Estudos

## Autores

- Vladimir Gustavo Melo da Silva
- João Eduardo de Sousa Pessoa