import os

import requests
from dotenv import load_dotenv


load_dotenv()

ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
MODEL = "@cf/baai/bge-m3"


def get_embeddings(texts: list[str]) -> list[list[float]]:
    # Проверяем настройки до отправки запроса в Cloudflare.
    if not ACCOUNT_ID or not API_TOKEN:
        raise RuntimeError(
            "Укажите CLOUDFLARE_ACCOUNT_ID и CLOUDFLARE_API_TOKEN в .env"
        )

    url = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/v1/embeddings"
    # Получаем вектор для каждого переданного текста.
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {API_TOKEN}"},
        json={"model": MODEL, "input": texts},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    # Возвращаем список эмбеддингов в том же порядке, что и входные тексты.
    return [item["embedding"] for item in data["data"]]


if __name__ == "__main__":
    vectors = get_embeddings(["Тестовый запрос"])
    print("Количество эмбеддингов:", len(vectors))
    print("Размерность вектора:", len(vectors[0]))
