import os
import time

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
TOP_K = 4

# Instruções de estilo: definem COMO o assistente escreve em todas as respostas
ESTILO = """Você é um assistente de estudos para estudantes universitários brasileiros.

Como escrever:
- Escreva sempre em português do Brasil, com ortografia, acentuação, concordância e pontuação corretas.
- Use linguagem clara, didática e profissional, sem gírias e sem exageros.
- Seja direto: comece pela resposta e depois explique. Evite repetições e enrolação.
- Organize respostas longas em parágrafos curtos ou listas. Use **negrito** só para termos importantes.
- Explique siglas e termos técnicos na primeira vez que aparecerem.
- Quando útil, finalize com um exemplo prático curto.
- Nunca invente informações. Se não tiver certeza, diga isso.
- Se a pergunta tiver erros de digitação, interprete a intenção e responda normalmente, sem corrigir o usuário."""


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Banco vetorial (ChromaDB) salvo na pasta ./chroma_db
db = chromadb.PersistentClient(path="./chroma_db")
col = db.get_or_create_collection("documentos", metadata={"hnsw:space": "cosine"})


def com_retry(fn, tentativas=4):
    """Tenta de novo se a conexão com a API falhar."""
    for t in range(tentativas):
        try:
            return fn()
        except Exception:
            if t == tentativas - 1:
                raise
            time.sleep(2 ** t)


# ---------- 1. Embeddings ----------
def embed(texts, task_type):
    """Transforma uma lista de textos em vetores numéricos."""
    vetores = []
    for i in range(0, len(texts), 50):
        lote = texts[i : i + 50]
        r = com_retry(
            lambda: client.models.embed_content(
                model=EMBED_MODEL,
                contents=lote,
                config=types.EmbedContentConfig(task_type=task_type),
            )
        )
        vetores += [e.values for e in r.embeddings]
    return vetores


# ---------- 2. Ingestão: PDF -> chunks -> vetores -> ChromaDB ----------
def chunkar(texto, tamanho=800, sobreposicao=150):
    pedacos, i = [], 0
    while i < len(texto):
        pedacos.append(texto[i : i + tamanho])
        i += tamanho - sobreposicao
    return pedacos


def indexar_pdf(arquivo):
    leitor = PdfReader(arquivo)
    ids, textos, metas = [], [], []
    for n_pag, pagina in enumerate(leitor.pages, start=1):
        texto = (pagina.extract_text() or "").strip()
        for n_chunk, c in enumerate(chunkar(texto)):
            if c.strip():
                ids.append(f"{arquivo.name}-p{n_pag}-c{n_chunk}")
                textos.append(c)
                metas.append({"arquivo": arquivo.name, "pagina": n_pag})
    if not textos:
        return 0
    vetores = embed(textos, "RETRIEVAL_DOCUMENT")
    col.upsert(ids=ids, embeddings=vetores, documents=textos, metadatas=metas)
    return len(textos)


# ---------- 3. Recuperação (busca vetorial) ----------
def buscar(pergunta, k=TOP_K):
    vetor = embed([pergunta], "RETRIEVAL_QUERY")[0]
    r = col.query(query_embeddings=[vetor], n_results=k)
    return [
        {"texto": d, "meta": m, "score": 1 - dist}
        for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]


# ---------- 4. Geração (RAG) ----------
def responder(pergunta, trechos):
    contexto = "\n\n".join(
        f"[{t['meta']['arquivo']} - pág. {t['meta']['pagina']}]\n{t['texto']}"
        for t in trechos
    )
    prompt = f"""Regras sobre o uso das fontes:
1. Priorize SEMPRE o contexto dos documentos abaixo e cite o arquivo e a página quando usá-lo.
2. Se o contexto não tiver a resposta, responda com seu conhecimento geral, mas avise no início: "Isso não está nos documentos, mas posso explicar:".
3. Se a pergunta for conversa simples (cumprimento, agradecimento), responda normalmente.

CONTEXTO DOS DOCUMENTOS:
{contexto}

PERGUNTA: {pergunta}"""
    r = com_retry(
        lambda: client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=ESTILO, temperature=0.3),
        )
    )
    return r.text


# ---------- 5. Interface ----------
st.set_page_config(page_title="Assistente de Estudos RAG", page_icon="📚")
st.title("📚 Assistente de Estudos (RAG)")
st.caption("Envie PDFs e faça perguntas. A resposta é gerada a partir dos trechos recuperados do banco vetorial.")

with st.sidebar:
    st.header("Documentos")
    arquivos = st.file_uploader("Envie PDFs", type="pdf", accept_multiple_files=True)

    # Ao abrir o app, começa com a base vazia (sem sobras de testes antigos)
    if "assinatura" not in st.session_state:
        db.delete_collection("documentos")
        col = db.get_or_create_collection("documentos", metadata={"hnsw:space": "cosine"})
        st.session_state["assinatura"] = None

    # Indexação automática: quando os PDFs enviados mudam, a base é
    # apagada e recriada só com os arquivos atuais.
    assinatura = [(a.name, a.size) for a in arquivos]
    if arquivos and assinatura != st.session_state.get("assinatura"):
        with st.spinner("Limpando base e indexando os novos PDFs..."):
            db.delete_collection("documentos")
            col = db.get_or_create_collection("documentos", metadata={"hnsw:space": "cosine"})
            for a in arquivos:
                n = indexar_pdf(a)
                st.success(f"{a.name}: {n} chunks indexados")
        st.session_state["assinatura"] = assinatura
    elif not arquivos and st.session_state.get("assinatura"):
        # Todos os PDFs foram removidos: apaga a base também
        db.delete_collection("documentos")
        col = db.get_or_create_collection("documentos", metadata={"hnsw:space": "cosine"})
        st.session_state["assinatura"] = None

    st.metric("Chunks no banco vetorial", col.count())

pergunta = st.chat_input("Faça uma pergunta sobre os documentos")
if pergunta:
    st.chat_message("user").write(pergunta)
    if col.count() == 0:
        st.warning("Indexe pelo menos um PDF antes de perguntar.")
    else:
        with st.spinner("Buscando trechos e gerando resposta..."):
            trechos = buscar(pergunta)
            resposta = responder(pergunta, trechos)
        st.chat_message("assistant").write(resposta)
        with st.expander("🔎 Trechos recuperados (busca vetorial)"):
            for t in trechos:
                st.markdown(
                    f"**{t['meta']['arquivo']} — pág. {t['meta']['pagina']}** "
                    f"(similaridade: {t['score']:.2f})"
                )
                st.text(t["texto"])