"""Ембединги — текстови и кросмодални.

Anthropic не предлага embeddings endpoint, затова векторите се смятат локално.
За CPU това е напълно практично: multilingual MiniLM обработва порядъка на
1000 заглавия за десетина секунди, а резултатите се кешират на диск, така че
всяко следващо пускане на експеримент е моментално.

Провайдъри:
* `local`  — sentence-transformers (препоръчително)
* `tfidf`  — резервен вариант без външни модели, за да върви проектът навсякъде
* `voyage` — външно API, само за сравнителната глава за валидност на признаците
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import Config, get_config


class EmbeddingCache:
    """Кеш на диска: sha256(текст) + име на модел → вектор.

    SQLite е нарочен избор — един файл, без сървър, издържа паралелен достъп от
    Streamlit и от скриптове, и се вози заедно с проекта.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                key    TEXT PRIMARY KEY,
                model  TEXT NOT NULL,
                dim    INTEGER NOT NULL,
                vector BLOB NOT NULL
            )
            """
        )
        self._connection.commit()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        if not keys:
            return {}
        found: dict[str, np.ndarray] = {}
        # SQLite ограничава броя параметри в един IN — четем на порции.
        for start in range(0, len(keys), 500):
            chunk = keys[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            rows = self._connection.execute(
                f"SELECT key, dim, vector FROM embeddings WHERE key IN ({placeholders})",
                chunk,
            ).fetchall()
            for key, dim, blob in rows:
                found[key] = np.frombuffer(blob, dtype=np.float32).reshape(dim)
        return found

    def put_many(self, items: dict[str, np.ndarray], model: str) -> None:
        if not items:
            return
        rows = [
            (key, model, int(vector.shape[0]), vector.astype(np.float32).tobytes())
            for key, vector in items.items()
        ]
        self._connection.executemany(
            "INSERT OR REPLACE INTO embeddings (key, model, dim, vector) VALUES (?, ?, ?, ?)",
            rows,
        )
        self._connection.commit()

    def clear(self, model: str | None = None) -> int:
        cursor = (
            self._connection.execute("DELETE FROM embeddings WHERE model = ?", (model,))
            if model
            else self._connection.execute("DELETE FROM embeddings")
        )
        self._connection.commit()
        return cursor.rowcount


class TextEmbedder:
    """Единен интерфейс към избрания провайдър, с кеш отпред."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()
        self.settings = self.config.embeddings
        self._model = None
        self._tfidf = None
        # TF-IDF векторите зависят от партидата, върху която е обучен SVD —
        # кеширането им би смесило вектори от различни пространства.
        use_cache = self.settings.cache and self.settings.provider != "tfidf"
        cache_path = self.config.paths.resolved("cache") / "embeddings.sqlite"
        self._cache = EmbeddingCache(cache_path) if use_cache else None

    @property
    def model_name(self) -> str:
        if self.settings.provider == "tfidf":
            return "tfidf-svd-256"
        return self.settings.text_model

    def encode(self, texts: Iterable[str], *, show_progress: bool = False) -> np.ndarray:
        """Връща матрица (n × d) с ембединги, в реда на подадените текстове."""
        items = [(_normalize(text)) for text in texts]
        if not items:
            return np.zeros((0, 1), dtype=np.float32)

        keys = [_cache_key(text, self.model_name) for text in items]
        cached = self._cache.get_many(keys) if self._cache else {}

        pending_index = [i for i, key in enumerate(keys) if key not in cached]
        if pending_index:
            pending_texts = [items[i] for i in pending_index]
            fresh = self._encode_uncached(pending_texts, show_progress=show_progress)
            new_items = {keys[i]: fresh[j] for j, i in enumerate(pending_index)}
            cached.update(new_items)
            if self._cache:
                self._cache.put_many(new_items, self.model_name)

        matrix = np.vstack([cached[key] for key in keys]).astype(np.float32)
        if self.settings.normalize:
            matrix = normalize_rows(matrix)
        return matrix

    # -- провайдъри --------------------------------------------------------

    def _encode_uncached(self, texts: list[str], *, show_progress: bool) -> np.ndarray:
        match self.settings.provider:
            case "local":
                return self._encode_local(texts, show_progress=show_progress)
            case "tfidf":
                return self._encode_tfidf(texts)
            case "voyage":
                return self._encode_voyage(texts)
        raise ValueError(f"непознат провайдър за ембединги: {self.settings.provider}")

    def _encode_local(self, texts: list[str], *, show_progress: bool) -> np.ndarray:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "провайдър 'local' изисква sentence-transformers "
                    "(pip install -r requirements-embeddings.txt). "
                    "Като бърз заместител превключи `embeddings.provider: tfidf` в "
                    "config.yaml — близостта там е системно завишена и праговете "
                    "трябва да се вдигнат."
                ) from exc
            # PyTorch по подразбиране не използва всички ядра за inference —
            # при кодиране на десетки хиляди заглавия разликата е значителна.
            import torch

            torch.set_num_threads(max(1, os.cpu_count() or 1))
            self._model = SentenceTransformer(self.settings.text_model, device="cpu")
        return np.asarray(
            self._model.encode(
                texts,
                batch_size=self.settings.batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=False,
            ),
            dtype=np.float32,
        )

    def _encode_tfidf(self, texts: list[str]) -> np.ndarray:
        """Резервен вариант: символни n-грами + SVD.

        Работи за всеки език без токенизатор и е детерминиран при фиксиран seed.
        Понеже се обучава върху подадената партида, кешът се държи консистентен
        само ако цялата колекция се кодира наведнъж — затова E6/E8 го правят.
        """
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        n_components = min(256, max(2, len(texts) - 1))
        vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), max_features=50_000, min_df=1
        )
        counts = vectorizer.fit_transform(texts)
        svd = TruncatedSVD(
            n_components=n_components, random_state=self.config.project.random_seed
        )
        return np.asarray(svd.fit_transform(counts), dtype=np.float32)

    def _encode_voyage(self, texts: list[str]) -> np.ndarray:
        import os

        api_key = os.environ.get("VOYAGE_API_KEY")
        if not api_key:
            raise RuntimeError("провайдър 'voyage' изисква VOYAGE_API_KEY в .env")
        try:
            import voyageai
        except ImportError as exc:
            raise RuntimeError("липсва пакет voyageai (pip install voyageai)") from exc

        client = voyageai.Client(api_key=api_key)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 128):
            chunk = texts[start : start + 128]
            result = client.embed(chunk, model="voyage-3", input_type="document")
            vectors.extend(result.embeddings)
        return np.asarray(vectors, dtype=np.float32)


class CrossModalEmbedder:
    """Обща векторна равнина за текст и изображения (нужна за S7).

    Използват се **два** модела: изображенията минават през оригиналния CLIP,
    а текстът — през многоезичния енкодер, дестилиран така, че да попада в
    същото пространство. Оригиналният текстов енкодер на CLIP е обучен само на
    английски и върху кирилица дава практически шум — разпределението се свива
    около средното и всички сравнения стават безсмислени.
    """

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()
        self.image_model_name = self.config.embeddings.clip_image_model
        self.text_model_name = self.config.embeddings.clip_text_model
        self._image_model = None
        self._text_model = None
        # Без кеш C1 и S7 прекодират по 48 000 заглавия и 88 000 миниатюри при
        # всяко пускане — по три четвърти час на CPU. Затова използват същия
        # SQLite файл като текстовите вложения; ключът носи името на модела, тъй
        # че двата енкодера не се смесват.
        self._cache = (
            EmbeddingCache(self.config.paths.resolved("cache") / "embeddings.sqlite")
            if self.config.embeddings.cache
            else None
        )

    def _load(self, name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Кросмодалната съгласуваност (S7) изисква sentence-transformers. "
                "Инсталирай: pip install -r requirements-embeddings.txt"
            ) from exc

        import torch

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        return SentenceTransformer(name, device="cpu")

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, 512), dtype=np.float32)

        keys = [_cache_key(text, self.text_model_name) for text in items]
        cached = self._cache.get_many(keys) if self._cache else {}
        липсващи = [i for i, key in enumerate(keys) if key not in cached]

        if липсващи:
            if self._text_model is None:
                self._text_model = self._load(self.text_model_name)
            свежи = normalize_rows(
                np.asarray(
                    self._text_model.encode(
                        [items[i] for i in липсващи], convert_to_numpy=True
                    ),
                    dtype=np.float32,
                )
            )
            нови = {keys[i]: свежи[ред] for ред, i in enumerate(липсващи)}
            cached.update(нови)
            if self._cache:
                self._cache.put_many(нови, self.text_model_name)

        return np.vstack([cached[key] for key in keys]).astype(np.float32)

    def encode_images(
        self,
        paths: Sequence[str | None],
        root: Path | None = None,
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Кодира изображения; редовете без файл получават вектор от NaN.

        Кодира се на порции и с кеш. Преди това всички файлове се отваряха
        наведнъж — при 48 000 миниатюри това е близо 9 GB и процесът беше
        убиван, когато нещо друго вървеше едновременно.
        """
        from PIL import Image

        решени: dict[int, np.ndarray] = {}
        ключове: dict[int, str] = {}
        файлове: dict[int, Path] = {}
        for i, value in enumerate(paths):
            if not isinstance(value, str) or not value.strip():
                continue
            path = Path(value)
            if root is not None and not path.is_absolute():
                path = root / path
            if not path.exists():
                continue
            файлове[i] = path
            # Размерът влиза в ключа: ако миниатюрата бъде свалена наново и
            # се различава, кешът не бива да върне стария вектор.
            ключове[i] = _cache_key(
                f"{path.as_posix()}|{path.stat().st_size}", self.image_model_name
            )

        if self._cache and ключове:
            намерени = self._cache.get_many(list(ключове.values()))
            for i, key in ключове.items():
                if key in намерени:
                    решени[i] = намерени[key]

        липсващи = [i for i in файлове if i not in решени]
        измерение = next((v.shape[0] for v in решени.values()), 512)

        for начало in range(0, len(липсващи), batch_size):
            порция = липсващи[начало : начало + batch_size]
            изображения, позиции = [], []
            for i in порция:
                try:
                    изображения.append(Image.open(файлове[i]).convert("RGB"))
                    позиции.append(i)
                except Exception:
                    continue
            if not изображения:
                continue
            if self._image_model is None:
                self._image_model = self._load(self.image_model_name)
            вектори = normalize_rows(
                np.asarray(
                    self._image_model.encode(изображения, convert_to_numpy=True),
                    dtype=np.float32,
                )
            )
            измерение = вектори.shape[1]
            нови = {ключове[i]: вектори[ред] for ред, i in enumerate(позиции)}
            for ред, i in enumerate(позиции):
                решени[i] = вектори[ред]
            if self._cache:
                self._cache.put_many(нови, self.image_model_name)
            for изображение in изображения:
                изображение.close()

        result = np.full((len(paths), измерение), np.nan, dtype=np.float32)
        for i, вектор in решени.items():
            result[i] = вектор
        return result


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-нормализация по редове — прави скаларното произведение косинус."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Косинусова близост по двойки редове (изисква еднакъв брой редове)."""
    return np.sum(normalize_rows(left) * normalize_rows(right), axis=1)


def _normalize(text: object) -> str:
    return "" if text is None or text != text else str(text).strip()


def _cache_key(text: str, model: str) -> str:
    digest = hashlib.sha256(f"{model}\x00{text}".encode("utf-8")).hexdigest()
    return digest
