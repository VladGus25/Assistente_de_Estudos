            except Exception:
                st.error(
                    f"Não foi possível processar {a.name}. "
                    "Verifique se o PDF está válido e não está protegido."
                )

        st.session_state["assinatura"] = assinatura

    elif not arquivos:
        st.session_state["assinatura"] = []

    # Mostra os documentos armazenados
    documentos = col.get(include=["metadatas"])

    nomes_documentos = sorted({
        m["arquivo"] for m in documentos["metadatas"]
    })

    st.divider()
    st.subheader("Documentos cadastrados")

    if nomes_documentos:
        for nome in nomes_documentos:
            st.write(f"📄 {nome}")
    else:
        st.caption("Nenhum documento cadastrado.")

    st.metric("Chunks no banco vetorial", col.count())

    # Botão para limpar somente o histórico da conversa
    if st.button("Limpar conversa"):
        st.session_state["mensagens"] = []
        st.rerun()

    # Apaga os vetores e metadados, mas mantém a coleção e o banco persistente.
    if st.button("Limpar índice", help="Apaga todos os PDFs e chunks cadastrados no banco vetorial."):
        ids = col.get()["ids"]

        if ids:
            col.delete(ids=ids)

        # Limpa o seletor de arquivos para evitar que os PDFs antigos
        # sejam enviados novamente automaticamente após a limpeza.
        st.session_state["assinatura"] = []
        st.session_state["versao_uploader"] += 1

        st.success("Índice limpo. Envie os novos PDFs para criar outro índice.")
        st.rerun()


# ---------- 6. Chat e histórico ----------
pergunta = st.chat_input("Faça uma pergunta sobre os documentos")

if pergunta:

    # Guarda a pergunta no histórico
    st.session_state["mensagens"].append({
        "role": "user",
        "conteudo": pergunta
    })

    if col.count() == 0:

        resposta = "Indexe pelo menos um PDF antes de perguntar."
        trechos = []

    else:
        try:
            with st.spinner("Buscando trechos e gerando resposta..."):
                trechos = buscar(pergunta)

                if trechos:
                    resposta = responder(pergunta, trechos)
                else:
                    resposta = "Não foram encontrados trechos relevantes."

        except Exception:
            resposta = (
                "Ocorreu um erro ao processar sua pergunta. "
                "Verifique a conexão e tente novamente."
            )
            trechos = []

    # Guarda a resposta e os trechos recuperados
    st.session_state["mensagens"].append({
        "role": "assistant",
        "conteudo": resposta,
        "trechos": trechos
    })


# Exibe todo o histórico da conversa
for mensagem in st.session_state["mensagens"]:

    with st.chat_message(mensagem["role"]):
        st.write(mensagem["conteudo"])

        # Exibe os trechos recuperados pelo RAG
        if mensagem["role"] == "assistant" and mensagem.get("trechos"):

            with st.expander("🔎 Trechos recuperados (busca vetorial)"):

                for t in mensagem["trechos"]:

                    st.markdown(
                        f"**{t['meta']['arquivo']} — pág. {t['meta']['pagina']}** "
                        f"(similaridade: {t['score']:.2f})"
                    )

                    st.text(t["texto"])