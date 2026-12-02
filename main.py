from generator import generate_answer
from retriever import retrieve


def main() -> None:
    while True:
        question = input("\nВведите вопрос (или 'выход' для завершения): ").strip()
        if question.lower() in {"выход", "exit", "quit"}:
            break
        if not question:
            continue

        result = retrieve(question=question)
        chunks = result["documents"][0]
        metadatas = result["metadatas"][0]
        print(generate_answer(question, chunks, metadatas))


if __name__ == "__main__":
    main()
