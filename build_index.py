import hashlib
from pathlib import Path

import chromadb
from pypdf import PdfReader

from embeddings import get_embeddings


DATA_DIR = Path("data")
INDEX_DIR = Path("index/chroma")
COLLECTION_NAME = "gaz-document"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 10
UPSERT_BATCH_SIZE = 100


def split_text(text: str) -> list[str]:
    # Режем текст на чанки с перекрытием, чтобы не терять контекст на границах.
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [text[start : start + CHUNK_SIZE] for start in range(0, len(text), step)]


def main() -> None:
    # Подключаемся к локальной базе ChromaDB.
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    current_sources = {file.name for file in pdf_files}
    processed_chunks = 0

    for file in pdf_files:
        file_hash = hashlib.sha256(file.read_bytes()).hexdigest()
        existing = collection.get(where={"source": file.name}, include=["metadatas"])
        old_ids = existing["ids"]
        old_metadata = existing["metadatas"] or []

        # Пропускаем PDF только если его хеш и число чанков совпадают с индексом.
        if old_metadata and all(
            metadata.get("hash") == file_hash
            and metadata.get("total_chunks") == len(old_metadata)
            for metadata in old_metadata
        ):
            print("Без изменений, пропускаем:", file.name)
            continue

        # Извлекаем текст страниц исходного PDF.
        reader = PdfReader(file)
        file_chunks = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for chunk in split_text(text):
                if chunk.strip():
                    # Сохраняем источник и страницу для последующих ссылок в ответе.
                    file_chunks.append(
                        {"source": file.name, "page": page_num, "text": chunk}
                    )

        if not file_chunks:
            if old_ids:
                collection.delete(ids=old_ids)
            print("Текст не извлечён, старые чанки удалены:", file.name)
            continue

        # Векторизуем чанки пакетами, чтобы не отправлять весь документ одним запросом.
        vectors = []
        texts = [chunk["text"] for chunk in file_chunks]
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch_vectors = get_embeddings(texts[start : start + EMBEDDING_BATCH_SIZE])
            vectors.extend(batch_vectors)

        if len(file_chunks) != len(vectors):
            raise ValueError(f"Число чанков и эмбеддингов не совпадает: {file.name}")

        # Записываем новую версию, затем удаляем оставшиеся чанки старой версии.
        ids = [f"{file.name}:{file_hash}:{i}" for i in range(len(file_chunks))]
        for start in range(0, len(file_chunks), UPSERT_BATCH_SIZE):
            batch = file_chunks[start : start + UPSERT_BATCH_SIZE]
            # Записываем чанки и их эмбеддинги в ChromaDB пакетами.
            collection.upsert(
                ids=ids[start : start + UPSERT_BATCH_SIZE],
                embeddings=vectors[start : start + UPSERT_BATCH_SIZE],
                documents=[chunk["text"] for chunk in batch],
                metadatas=[
                    {
                        "source": file.name,
                        "page": chunk["page"],
                        "hash": file_hash,
                        "total_chunks": len(file_chunks),
                    }
                    for chunk in batch
                ],
            )

        stale_ids = list(set(old_ids) - set(ids))
        if stale_ids:
            collection.delete(ids=stale_ids)
        processed_chunks += len(file_chunks)
        print("Проиндексирован:", file.name, "чанков:", len(file_chunks))

    # Удаляем записи источников, PDF которых больше нет в каталоге данных.
    indexed = collection.get(include=["metadatas"])
    orphan_ids = [
        record_id
        for record_id, metadata in zip(indexed["ids"], indexed["metadatas"] or [])
        if metadata.get("source") not in current_sources
    ]
    if orphan_ids:
        collection.delete(ids=orphan_ids)
        print("Удалено устаревших чанков отсутствующих PDF:", len(orphan_ids))

    print("Новых/обновлённых чанков:", processed_chunks)
    print("Всего чанков в базе:", collection.count())


if __name__ == "__main__":
    main()
