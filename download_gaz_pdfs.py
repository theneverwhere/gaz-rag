import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


DATA_DIR = Path("data")
BASE_URL = "https://id-yug.com/index.php/ru/bulatovread/bulatov2025/"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    pdf_links = []

    # Собираем ссылки на PDF из двух томов сборника за 2025 год.
    for volume in (1, 2):
        page_url = f"{BASE_URL}2025-v{volume}"
        response = requests.get(page_url, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        for link in soup.find_all("a"):
            if link.get_text(strip=True).lower().endswith("pdf") and link.get("href"):
                pdf_url = urljoin(page_url, link["href"])
                if pdf_url not in pdf_links:
                    pdf_links.append(pdf_url)

    print("Найдено PDF:", len(pdf_links))
    # Скачиваем не более 100 файлов; уже загруженные пропускаем.
    for i, url in enumerate(pdf_links[:100], start=1):
        filename = url.split("/")[-1]
        path = DATA_DIR / filename
        if path.exists():
            continue

        response = requests.get(url, timeout=30)
        response.raise_for_status()
        path.write_bytes(response.content)
        print("Скачан:", i, filename)
        time.sleep(1)


if __name__ == "__main__":
    main()
