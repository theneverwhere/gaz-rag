import streamlit as st
from retriever import retrieve
from generator import generate_answer

st.set_page_config(
    page_title="Ассистент по нефтегазовой отрасли",
    page_icon="🛢️",
    layout="centered"
)

st.title("Gas Assistant")
st.caption("Интеллектуальный поиск по нефтегазовой документации")
st.divider()

# Боковая панель
with st.sidebar:
    st.header("База знаний")
    st.write("Булатовские чтения, 2025")

    top_k = st.slider("Количество источников", 1, 10, 5)

    if st.button("Очистить чат"):
        st.session_state.messages = []

# Создаём историю сообщений
if "messages" not in st.session_state:
    st.session_state.messages = []

# Отображаем историю
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Получаем вопрос пользователя
question = st.chat_input("Задайте вопрос по нефтегазовой отрасли")

if question:

    st.chat_message("user").write(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("assistant"):

        try:
            with st.spinner("Анализирую документацию..."):

                results = retrieve(question, top_k=top_k)

                chunks = results["documents"][0]
                metadatas = results["metadatas"][0]

                answer = generate_answer(question, chunks, metadatas)

            st.markdown(answer)

            with st.expander("Найденные источники"):
                for chunk, meta in zip(chunks, metadatas):
                    st.write(f"**{meta['source']} — стр. {meta['page']}**")
                    st.write(chunk)
                    st.divider()

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception:
            st.error("Не удалось получить ответ. Попробуйте повторить запрос.")