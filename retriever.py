import chromadb

from embeddings import get_embeddings


# Открываем локальную коллекцию с текстами и эмбеддингами документов.
client = chromadb.PersistentClient(path="index/chroma")
collection = client.get_collection(name="gaz-document", embedding_function=None)


def retrieve(question: str, top_k: int = 5) -> dict:
    if top_k < 1:
        raise ValueError("top_k должен быть не меньше 1")
    # Векторизуем вопрос и ищем top_k ближайших фрагментов в ChromaDB.
    embedding = get_embeddings([question])[0]
    return collection.query(query_embeddings=[embedding], n_results=top_k)


if __name__ == "__main__":
    question = input("Введите вопрос: ").strip()
    if question:
        results = retrieve(question)
        for text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            print("Источник:", metadata["source"])
            print("Страница:", metadata["page"])
            print("Расстояние:", distance)
            print("Текст:", text)
            print("-" * 80)
