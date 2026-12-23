"""
llm_chat.py — RAG-поиск квартир по описаниям объявлений.

Документы берутся из SQLite-базы, которую готовит extract_descriptions.py.
Каждое описание векторизуется моделью эмбеддингов Ollama и индексируется
в Haystack InMemoryDocumentStore; ответ на вопрос пользователя генерирует
локальная LLM через Ollama.

Всё общение с Ollama/Haystack инкапсулировано здесь, Flask-слой в app.py
лишь вызывает ask().
"""

import os
import sqlite3
import re
import threading
from typing import Any

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.retrievers.in_memory.embedding_retriever import InMemoryEmbeddingRetriever
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack_integrations.components.embedders.ollama import OllamaDocumentEmbedder, OllamaTextEmbedder
from haystack_integrations.components.generators.ollama import OllamaChatGenerator

DEFAULT_DB_PATH = "features/listings.db"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_LLM_MODEL = "qwen2.5:3b"
DEFAULT_TOP_K = 5

PROMPT_TEMPLATE = [
    ChatMessage.from_system(
        "Ты — ассистент по подбору квартир. Отвечай по-русски, кратко и по делу, "
        "опираясь ТОЛЬКО на фрагменты объявлений из контекста. "
        "Если подходящих квартир в контексте нет — честно скажи об этом. "
        "Указывай адрес, площадь, комнаты, этаж и цену найденных вариантов."
    ),
    ChatMessage.from_user(
        "Контекст (объявления Циан):\n"
        "{% for document in documents %}"
        "---\n{{ document.content }}\n"
        "{% endfor %}"
        "---\n"
        "Запрос пользователя: {{ question }}\n"
        "Ответ:"
    ),
]


class ChatError(RuntimeError):
    """Ошибка RAG-чата, текст которой можно показать пользователю."""


def _config() -> dict[str, Any]:
    try:
        top_k = int(os.getenv("RAG_TOP_K", DEFAULT_TOP_K))
    except ValueError:
        top_k = DEFAULT_TOP_K
    return {
        "db_path": os.getenv("LISTINGS_DB_PATH", DEFAULT_DB_PATH),
        "ollama_url": os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        "embed_model": os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "llm_model": os.getenv("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL),
        "top_k": top_k,
    }


def load_documents(db_path: str | None = None) -> list[Document]:
    """Читает описания объявлений из SQLite и превращает их в Haystack-документы."""
    db_path = db_path or _config()["db_path"]
    if not os.path.exists(db_path):
        raise ChatError(
            f"База с описаниями '{db_path}' не найдена. "
            "Сначала выполните: python extract_descriptions.py"
        )

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, url, description, rooms, area, floor, total_floors,
                   price, address, metro, source_file
            FROM listing_descriptions
            """
        ).fetchall()

    documents = []
    for row in rows:
        meta = {
            "id": row["id"],
            "url": row["url"],
            "description": row["description"],
            "rooms": row["rooms"],
            "area": row["area"],
            "floor": row["floor"],
            "total_floors": row["total_floors"],
            "price": row["price"],
            "address": row["address"],
            "metro": row["metro"],
            "source_file": row["source_file"],
        }
        content = (
            f"Адрес: {row['address'] or 'не указан'}. "
            f"Метро: {row['metro'] or 'не указано'}. "
            f"Комнат: {row['rooms'] if row['rooms'] is not None else '?'}. "
            f"Площадь: {row['area'] or '?'} м². "
            f"Этаж: {row['floor'] or '?'}/{row['total_floors'] or '?'}. "
            f"Цена: {row['price'] or '?'} руб.\n"
            f"{row['description']}"
        )
        documents.append(Document(content=content, meta=meta))

    if not documents:
        raise ChatError("В базе нет описаний объявлений. Запустите python extract_descriptions.py")
    return documents

def build_vector_index(db_path: str) -> None:
    """Создаёт и сохраняет векторный индекс объявлений."""

    # Получаем настройки Ollama
    cfg = _config()

    # Загружаем объявления из SQLite
    documents = load_documents(db_path)

    print(f"Начинаем векторизацию {len(documents)} объявлений")

    # Создаём векторное хранилище
    store = InMemoryDocumentStore(
        embedding_similarity_function="cosine"
    )

    # Создаём компонент векторизации
    embedder = OllamaDocumentEmbedder(
        model=cfg["embed_model"],
        url=cfg["ollama_url"],
        progress_bar=True,
    )

    # Получаем эмбеддинги объявлений
    result = embedder.run(documents=documents)

    # Записываем документы с эмбеддингами в хранилище
    store.write_documents(result["documents"])

    # Сохраняем индекс на диск
    index_path = os.path.splitext(db_path)[0] + "_index.json"
    store.save_to_disk(index_path)

    print(f"Индекс сохранён в {index_path}")
    print(f"Количество документов: {store.count_documents()}")


def price_filter(question):
    """Извлекает ограничение стоимости из вопроса пользователя."""

    match = re.search(
        r"\bдо\s+(\d+(?:[.,]\d+)?)\s*(?:млн|миллион\w*)\b",
        question,
        re.I,
    )

    if not match:
        return None

    # Переводим миллионы в рубли
    limit = round(float(match[1].replace(",", ".")) * 1_000_000)

    return {
        "field": "meta.price",
        "operator": "<=",
        "value": limit,
    }


class _RagEngine:
    """Ленивая инициализация индекса и RAG-пайплайна Haystack."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._document_store: InMemoryDocumentStore | None = None
        self._rag_pipeline: Pipeline | None = None
        self._top_k = DEFAULT_TOP_K
        self._documents_count = 0

    def _build(self) -> None:
        cfg = _config()
        self._top_k = max(1, min(cfg["top_k"], 20))

        # Определяем путь к сохранённому индексу
        index_path = os.path.splitext(cfg["db_path"])[0] + "_index.json"

        # Проверяем наличие индекса
        if not os.path.exists(index_path):
            raise ChatError(
                "Индекс не найден. Запустите "
                "python extract_descriptions.py --data-dir data/raw"
            )

        # Загружаем готовый индекс с диска
        store = InMemoryDocumentStore.load_from_disk(index_path)

        rag_pipeline = Pipeline()
        rag_pipeline.add_component(
            "embedder",
            OllamaTextEmbedder(model=cfg["embed_model"], url=cfg["ollama_url"]),
        )
        rag_pipeline.add_component(
            "retriever",
            InMemoryEmbeddingRetriever(document_store=store, top_k=self._top_k),
        )
        rag_pipeline.add_component(
            "prompt",
            ChatPromptBuilder(template=PROMPT_TEMPLATE, required_variables=["question", "documents"]),
        )
        rag_pipeline.add_component(
            "llm",
            OllamaChatGenerator(
                model=cfg["llm_model"],
                url=cfg["ollama_url"],
                generation_kwargs={"temperature": 0.2},
            ),
        )
        rag_pipeline.connect("embedder.embedding", "retriever.query_embedding")
        rag_pipeline.connect("retriever.documents", "prompt.documents")
        rag_pipeline.connect("prompt.prompt", "llm.messages")

        self._document_store = store
        self._rag_pipeline = rag_pipeline
        self._documents_count = store.count_documents()

    def _ensure_ready(self) -> Pipeline:
        with self._lock:
            if self._rag_pipeline is None:
                try:
                    self._build()
                except ChatError:
                    raise
                except Exception as exc:  # сеть/Ollama/модели
                    raise ChatError(
                        f"Не удалось построить индекс описаний: {exc}. "
                        "Проверьте, что Ollama запущена (`ollama serve`) и модель эмбеддингов "
                        f"'{_config()['embed_model']}' загружена (`ollama pull ...`)."
                    ) from exc
            return self._rag_pipeline

    def ask(self, question: str) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ChatError("Пустой запрос.")

        pipeline = self._ensure_ready()
        try:
            result = pipeline.run(
                {
                    "embedder": {"text": question},
                    "prompt": {"question": question},
                    "retriever": {"filters": price_filter(question)},
                },
                include_outputs_from={"retriever"},
            )
        except Exception as exc:
            raise ChatError(
                f"Ошибка обращения к Ollama: {exc}. "
                "Проверьте, что сервер Ollama доступен и модели загружены."
            ) from exc

        documents = result["retriever"]["documents"]
        replies = result["llm"]["replies"]
        answer = replies[0].text if replies else ""

        return {
            "answer": answer,
            "documents": [self._serialize_document(doc) for doc in documents],
        }

    def refresh(self) -> int:
        """Перечитывает SQLite и пересобирает индекс (например, после новых выгрузок)."""
        with self._lock:
            self._rag_pipeline = None
            self._document_store = None
        self._ensure_ready()
        return self._documents_count

    @property
    def documents_count(self) -> int:
        return self._documents_count

    @staticmethod
    def _serialize_document(document: Document) -> dict[str, Any]:
        meta = document.meta or {}
        return {
            "id": meta.get("id"),
            "url": meta.get("url"),
            "address": meta.get("address"),
            "metro": meta.get("metro"),
            "rooms": meta.get("rooms"),
            "area": meta.get("area"),
            "floor": meta.get("floor"),
            "total_floors": meta.get("total_floors"),
            "price": meta.get("price"),
            "description": (meta.get("description") or "").strip(),
            "score": document.score,
        }


_engine = _RagEngine()


def ask(question: str) -> dict[str, Any]:
    """Задаёт вопрос RAG-ассистенту и возвращает ответ + найденные объявления."""
    return _engine.ask(question)


def refresh_index() -> int:
    """Пересобирает индекс из актуальной SQLite-базы, возвращает число документов."""
    return _engine.refresh()
