"""S4 — Кросплатформена адаптация на едно и също съдържание.

Изследователски въпрос: когато една и съща редакция публикува едно и също
събитие на сайта си, във Facebook и в YouTube, как преопакова заглавието за
всяка платформа?

Това е най-прекият тест за тезата, че различните пазари на внимание налагат
различни средства: редакцията, събитието и моментът са същите, различава се само
платформата. Затова сравнението е по **сдвоени** наблюдения — контролът е вграден
в дизайна, а не добавен статистически.

Съответствията се търсят само в рамките на една медия и в тесен времеви прозорец,
след което се потвърждават със семантична близост между заглавията.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import viz
from ..embeddings import TextEmbedder
from ..features.text import extract_text_features
from ..loaders import load_window
from ..pipeline import AnalysisData, construct_scores_frame
from ..stats import adjust_p_values
from ..timeutils import epoch_seconds
from .base import Experiment, ExperimentResult, Param


class CrossPlatformExperiment(Experiment):
    id = "S4"
    title = "Кросплатформена адаптация на едно и също съдържание"
    question = (
        "Как една и съща редакция преопакова едно и също събитие за различните "
        "платформи и кои сигнали се усилват къде?"
    )
    modalities = ("текст",)
    construct = "адаптация към пазара на внимание"
    platform_scope = "кросплатформен"
    requires = ("embeddings",)

    params = (
        Param(
            "window_hours",
            "Времеви прозорец за съответствие (± часа)",
            "int",
            default=24,
            minimum=2,
            maximum=96,
            step=2,
        ),
        Param(
            "similarity_threshold",
            "Праг на семантична близост",
            "float",
            default=0.7,
            minimum=0.4,
            maximum=0.95,
            step=0.05,
            help="По-висок праг дава по-малко, но по-сигурни двойки.",
        ),
        Param(
            "months_back",
            "Период назад (месеци)",
            "int",
            default=3,
            minimum=1,
            maximum=24,
            help=(
                "Работи се върху пълния поток за този период, а не върху глобалната "
                "извадка — при разреден поток съответствията просто не се намират. "
                "Три месеца дават около 8000 съответствия; повече месеци са предимно "
                "по-дълго кодиране."
            ),
        ),
        Param(
            "max_per_outlet",
            "Таван на записи на медия и платформа",
            "int",
            default=40000,
            minimum=500,
            maximum=40000,
            step=500,
            help=(
                "Ограничава колко записа на медия и платформа влизат в търсенето на "
                "съответствия. Съответствията са редки, затова таванът пряко определя "
                "колко двойки изобщо ще се намерят."
            ),
        ),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)

        try:
            frame, feature_columns = self._load_dense_window(int(options["months_back"]))
        except (KeyError, FileNotFoundError) as exc:
            return self._insufficient(str(exc))

        if frame.empty:
            return self._insufficient("няма данни за избрания период")

        shared = _outlets_on_multiple_platforms(frame)
        if not shared:
            return self._insufficient(
                "нито една медия не присъства на повече от една платформа в този период"
            )

        try:
            embedder = TextEmbedder(self.config)
        except RuntimeError as exc:
            return self._insufficient(str(exc))

        scores = construct_scores_frame(frame, feature_columns)

        pairs: list[pd.DataFrame] = []
        coverage_rows: list[dict[str, object]] = []

        for outlet, platforms in shared.items():
            for i, left_platform in enumerate(platforms):
                for right_platform in platforms[i + 1 :]:
                    try:
                        matched = self._match(
                            frame, scores, feature_columns, embedder,
                            outlet, left_platform, right_platform, options,
                        )
                    except RuntimeError as exc:
                        return self._insufficient(str(exc))

                    coverage_rows.append(
                        {
                            "медия": outlet,
                            "двойка": f"{left_platform} → {right_platform}",
                            "намерени двойки": len(matched),
                        }
                    )
                    if not matched.empty:
                        pairs.append(matched)

        coverage = pd.DataFrame(coverage_rows)
        if not pairs:
            return self._insufficient(
                "не бяха намерени съответстващи публикации — намали прага на "
                "близост или разшири времевия прозорец"
            )

        matched_all = pd.concat(pairs, ignore_index=True)

        construct_columns = [c for c in scores.columns]
        results = _paired_tests(matched_all, construct_columns, feature_columns)
        results["p (коригирано)"] = adjust_p_values(
            results["p"], self.config.stats.multiple_testing
        )
        results["значимо"] = results["p (коригирано)"] < self.config.stats.alpha

        constructs_only = results[results["ниво"] == "конструкт"].copy()

        # Конструктите са z-стойности, признаците — сурови единици. Една обща
        # колона „средна разлика (SD)“ за двете четеше −25.7 като стандартни
        # отклонения, а това са думи.
        features_only = results[results["ниво"] == "признак"].copy()
        tables: dict[str, pd.DataFrame] = {
            "Разлики по конструкти": constructs_only.round(4).rename(
                columns={"средна разлика": "средна разлика (SD)"}
            ),
            "Разлики по отделни признаци": features_only.round(4).rename(
                columns={
                    "средна разлика": "средна разлика (в единиците на признака)",
                    "медианна разлика": "медианна разлика (в единиците на признака)",
                }
            ),
            "Намерени съответствия": coverage,
        }

        # Няколко примера — качественият материал за текста.
        examples = matched_all.nlargest(12, "близост")[
            ["медия", "двойка", "близост", "заглавие A", "заглавие B"]
        ].reset_index(drop=True)
        tables["Примерни съответствия"] = examples

        # --- пренася ли се профилът на медията между платформите ------------
        # Тази проверка НЕ иска съответстващи двойки — само профили по медии.
        # Затова ползва целия корпус, а не тримесечния прозорец: при шест медии
        # ранговата корелация е достатъчно нестабилна и без да я смятаме върху
        # една осма от данните.
        portability = _portability(data.frame, MIN_ITEMS_FOR_PROFILE)
        if not portability.empty:
            tables["Пренасяне на профила между платформите"] = portability

        figures: dict[str, object] = {}
        if not portability.empty:
            figures["Пренася ли се профилът"] = viz.horizontal_bar(
                portability.set_index("конструкт")["ρ (уеб ↔ facebook)"],
                title="Съгласие между подредбите на медиите по платформа",
                x_label="Spearman ρ",
            )
        if not constructs_only.empty:
            matrix = constructs_only.pivot(
                index="конструкт", columns="двойка", values="средна разлика"
            ).round(3)
            figures["Кой сигнал се усилва къде"] = viz.heatmap(
                matrix, title="Разлика в стандартни отклонения (B − A)"
            )
            figures["Разпределение на близостта"] = viz.distribution(
                matched_all["близост"].rename("косинусова близост"),
                title="Семантична близост на съответстващите заглавия",
            )

        start, end = frame["published_at"].min(), frame["published_at"].max()
        notes = [
            f"Работи се върху пълния поток за периода {start:%Y-%m-%d} — {end:%Y-%m-%d}, "
            "а не върху глобалната извадка: кросплатформените съответствия са редки "
            "събития и разреждането ги унищожава."
        ]
        notes.append(
            f"Съответствие = същата медия, разлика под {options['window_hours']} ч. "
            f"и косинусова близост ≥ {options['similarity_threshold']:.2f} "
            f"(провайдър: {self.config.embeddings.provider})."
        )
        notes.append(
            "Двойките са сдвоени наблюдения — редакцията и събитието са фиксирани, "
            "затова разликата се дължи на платформата, а не на подбора на теми."
        )
        if matched_all["двойка"].str.contains("facebook").any():
            # Числото се смята от самите двойки. Дълго стоеше вписано на ръка
            # („7.6 думи, d = 0.57“) и остаря тихо, когато Facebook сегментът
            # беше заменен: при изнесените таблици разликата е тройно по-голяма.
            дължина = results[
                (results["ниво"] == "признак")
                & (results.get("признак").astype(str) == "t_words")
                & (results["двойка"].str.contains("facebook"))
            ]
            ред = дължина.reindex(дължина["средна разлика"].abs().sort_values(ascending=False).index)
            колко = "систематично по-дълъг от заглавие"
            if not ред.empty:
                отсреща = str(ред.iloc[0]["двойка"]).split("→")[-1].strip()
                колко = (
                    f"с {abs(float(ред.iloc[0]['средна разлика'])):.1f} думи по-дълъг "
                    f"от заглавието в {отсреща} при сдвоените двойки "
                    f"(ранг-бисериална r = {float(ред.iloc[0]['ранг-бисериална r']):+.2f})"
                )
            notes.append(
                "⚠ Facebook няма поле заглавие — това е свойство на платформата, не "
                "избор при поглъщането: публикацията е текст, не заглавие плюс текст. "
                f"Постът е {колко}, а "
                "седем от деветте признака за натоварване зависят пряко от дължината. "
                "Затова разликите по **когнитивно натоварване** и по дължинните "
                "признаци във всяка двойка с Facebook са измервателен артефакт, не "
                "находка. Сравними остават конструктите, чиито съставки са дялове: "
                "негативност, положителност, възбуда и въпросна рамка. "
                "**Забележимостта също не е сравнима** — четири от осемте ѝ признака "
                "са броеве (главни думи, възклицания, емоджита, кавички) и растат с "
                "дължината. Двойката web → youtube е сравнима изцяло."
            )

        if not portability.empty:
            travels = portability[portability["ρ (уеб ↔ facebook)"] > 0.4]["конструкт"]
            flips = portability[portability["ρ (уеб ↔ facebook)"] < -0.2]["конструкт"]
            if len(travels) and len(flips):
                notes.append(
                    "Профилът на медията се пренася между платформите при "
                    + ", ".join(travels)
                    + ", но се обръща при "
                    + ", ".join(flips)
                    + ". Тоест редакционната идентичност пътува в емоционалния и "
                    "реторичния регистър, но не и в типографските сигнали — заглавен "
                    "слот и социална публикация са различни платна. Следствие за "
                    "текста: твърдение „медия X е по-сензационна“ трябва да посочва "
                    "платформата, ако се отнася за забележимост."
                )
            # Колко медии носят корелацията решава дали отделната стойност
            # изобщо може да се цитира. Дълго стоеше вписано „малкото медии“ —
            # вярно при шест, невярно при тринайсет. Критичната стойност на
            # Spearman при α = 0.05 (двустранно) се смята, вместо да се твърди.
            медии = int(portability["медии"].max())
            критична = _критична_ρ(медии)
            if критична >= 0.7:
                notes.append(
                    f"⚠ Ранговата корелация е върху {медии} медии, присъстващи и на "
                    "двете платформи. При толкова малка извадка отделната стойност не "
                    "е значима; тежест има само систематичността на модела през "
                    "всички конструкти. Това е основателна хипотеза, не установен факт."
                )
            else:
                notes.append(
                    f"Ранговата корелация е върху {медии} медии, присъстващи и на "
                    f"двете платформи. При n = {медии} стойности над {критична:.2f} са "
                    "значими на 5%, тъй че отделният конструкт вече се цитира сам, а "
                    "не само моделът през всички."
                )

        strongest = (
            constructs_only.loc[constructs_only["средна разлика"].abs().idxmax()]
            if not constructs_only.empty
            else None
        )

        return self._result(
            summary=(
                f"{len(matched_all)} съответстващи публикации от "
                f"{matched_all['медия'].nunique()} медии. "
                + (
                    f"Най-голяма разлика: {strongest['конструкт']} при "
                    f"{strongest['двойка']} ({strongest['средна разлика']:+.3f} SD, "
                    f"p = {strongest['p (коригирано)']:.4f})."
                    if strongest is not None
                    else ""
                )
            ),
            metrics={
                "съответстващи двойки": float(len(matched_all)),
                "медии": float(matched_all["медия"].nunique()),
                "средна близост": float(matched_all["близост"].mean()),
                "значими разлики": float(results["значимо"].sum()),
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )

    def _load_dense_window(self, months_back: int) -> tuple[pd.DataFrame, list[str]]:
        """Пълният поток от трите платформи за периода, с изчислени текстови признаци.

        Глобалната извадка се заобикаля нарочно: съответствията между платформи
        са редки събития и разреждането ги унищожава, вместо просто да ги намали.
        """
        frames = []
        for platform in ("web", "facebook", "youtube"):
            try:
                frames.append(load_window(platform, self.config, months_back=months_back))
            except (KeyError, FileNotFoundError):
                continue

        if not frames:
            return pd.DataFrame(), []

        frame = pd.concat(frames, ignore_index=True)
        frame = frame.dropna(subset=["published_at", "title"])

        # Само медиите, които изобщо могат да дадат двойки.
        shared = _outlets_on_multiple_platforms(frame)
        frame = frame[frame["outlet_name"].isin(shared)].reset_index(drop=True)
        if frame.empty:
            return frame, []

        features = extract_text_features(frame)
        return pd.concat([frame, features], axis=1), list(features.columns)

    def _match(
        self,
        frame: pd.DataFrame,
        scores: pd.DataFrame,
        feature_columns: list[str],
        embedder: TextEmbedder,
        outlet: str,
        left_platform: str,
        right_platform: str,
        options: dict,
    ) -> pd.DataFrame:
        """Намира съответстващи публикации между две платформи на една медия."""
        left = _slice(frame, outlet, left_platform, options["max_per_outlet"])
        right = _slice(frame, outlet, right_platform, options["max_per_outlet"])
        if left.empty or right.empty:
            return pd.DataFrame()

        left_vectors = embedder.encode(left["title"].fillna("").astype(str).tolist())
        right_vectors = embedder.encode(right["title"].fillna("").astype(str).tolist())

        left_time = epoch_seconds(left["published_at"])
        right_time = epoch_seconds(right["published_at"])
        order = np.argsort(right_time)
        right_time_sorted = right_time[order]

        window = options["window_hours"] * 3600.0
        threshold = float(options["similarity_threshold"])

        left_index, right_index, similarity = [], [], []
        for i, timestamp in enumerate(left_time):
            start = np.searchsorted(right_time_sorted, timestamp - window, side="left")
            end = np.searchsorted(right_time_sorted, timestamp + window, side="right")
            if end <= start:
                continue
            candidates = order[start:end]
            sims = right_vectors[candidates] @ left_vectors[i]
            best = int(np.argmax(sims))
            if sims[best] >= threshold:
                left_index.append(i)
                right_index.append(int(candidates[best]))
                similarity.append(float(sims[best]))

        if not left_index:
            return pd.DataFrame()

        left_rows = left.iloc[left_index]
        right_rows = right.iloc[right_index]

        record = pd.DataFrame(
            {
                "медия": outlet,
                "двойка": f"{left_platform} → {right_platform}",
                "близост": similarity,
                "заглавие A": left_rows["title"].to_numpy(),
                "заглавие B": right_rows["title"].to_numpy(),
            }
        )

        for column in scores.columns:
            record[f"Δ {column}"] = (
                scores.loc[right_rows.index, column].to_numpy()
                - scores.loc[left_rows.index, column].to_numpy()
            )
        for column in feature_columns:
            record[f"Δ {column}"] = (
                right_rows[column].to_numpy() - left_rows[column].to_numpy()
            )
        return record


def _slice(frame: pd.DataFrame, outlet: str, platform: str, limit: int) -> pd.DataFrame:
    subset = frame[(frame["outlet_name"] == outlet) & (frame["platform"] == platform)]
    subset = subset.dropna(subset=["published_at", "title"])
    if len(subset) > limit:
        subset = subset.sample(limit, random_state=42)
    return subset.sort_values("published_at", kind="stable")


def _outlets_on_multiple_platforms(frame: pd.DataFrame) -> dict[str, list[str]]:
    grouped = frame.groupby("outlet_name")["platform"].unique()
    return {
        str(outlet): sorted(platforms)
        for outlet, platforms in grouped.items()
        if len(platforms) > 1
    }


def _paired_tests(
    matched: pd.DataFrame, constructs: list[str], features: list[str]
) -> pd.DataFrame:
    """Сдвоен тест на Wilcoxon за всяка двойка платформи и всеки показател."""
    from scipy.stats import wilcoxon

    rows: list[dict[str, object]] = []

    for pair_name, group in matched.groupby("двойка"):
        for level, names in (("конструкт", constructs), ("признак", features)):
            for name in names:
                column = f"Δ {name}"
                if column not in group:
                    continue
                deltas = pd.to_numeric(group[column], errors="coerce").dropna().to_numpy()
                if deltas.size < 20 or np.allclose(deltas, 0):
                    continue
                try:
                    statistic, p_value = wilcoxon(deltas)
                except ValueError:
                    continue
                # Ранг-бисериална корелация: интерпретируем размер на ефекта
                # за сдвоени наблюдения, устойчив на извънредни стойности.
                positive = float(np.mean(deltas > 0))
                negative = float(np.mean(deltas < 0))
                rows.append(
                    {
                        "двойка": pair_name,
                        "ниво": level,
                        "конструкт" if level == "конструкт" else "признак": name,
                        "n": int(deltas.size),
                        # Името е неутрално нарочно: конструктите са
                        # z-стандартизирани, а признаците НЕ са — те носят
                        # собствените си единици (думи, знаци, брой емоджита).
                        # Единицата се дописва в заглавието на всяка от двете
                        # изнасяни таблици, вместо да се твърди „SD“ за двете.
                        "средна разлика": float(np.mean(deltas)),
                        "медианна разлика": float(np.median(deltas)),
                        "ранг-бисериална r": positive - negative,
                        "p": float(p_value),
                    }
                )

    table = pd.DataFrame(rows)
    if "конструкт" in table.columns and "признак" in table.columns:
        table["конструкт"] = table["конструкт"].fillna(table["признак"])
    return table


def _критична_ρ(n: int, alpha: float = 0.05) -> float:
    """Критична стойност на Spearman ρ при дадена извадка от медии.

    Смята се, а не се вписва: същият праг беше „малка извадка, не се цитира“
    при шест медии и „значимо“ при тринайсет, а границата се мести с n.
    """
    if n < 4:
        return 1.0
    from scipy.stats import t as _t

    крит = float(_t.ppf(1 - alpha / 2, n - 2))
    return float((крит**2 / (крит**2 + n - 2)) ** 0.5)


#: Минимум публикации, за да има медия профил на дадена платформа. Под този
#: праг средното е шум и внася фалшиви разминавания в подредбата.
MIN_ITEMS_FOR_PROFILE = 200

#: Конструкти, чиито съставки са **дялове**, а не броеве. Само те са сравними
#: между платформи: броят расте с дължината на текста, а публикацията във
#: Facebook е системно по-дълга от заглавие. Забележимостта тук е орязана до
#: относителните си признаци точно по тази причина.
COMPARABLE_CONSTRUCTS: dict[str, list[str]] = {
    "негативност": ["t_negative"],
    "положителност": ["t_positive"],
    "емоционална възбуда": ["t_arousal"],
    "въпросна рамка": ["t_has_question", "t_question_word"],
    "подмамване": [
        "t_deictic", "t_curiosity_lexicon", "t_second_person",
        "t_imperative", "t_superlative",
    ],
    "забележимост (само дялове)": [
        "t_upper_share", "t_media_marker", "t_attribution", "t_punct_density",
    ],
    "четимост": ["t_lix", "t_long_word_share", "t_type_token_ratio"],
}


def _portability(frame: pd.DataFrame, min_items: int) -> pd.DataFrame:
    """Съвпада ли подредбата на медиите по конструкт между уеб и Facebook.

    Въпросът е дали „медия X е по-сензационна“ изобщо има смисъл без да се
    посочи платформата. Ако подредбите съвпадат, медията е стабилна единица;
    ако се обръщат, профилът ѝ е свойство на двойката медия × платформа.
    """
    if "platform" not in frame.columns:
        return pd.DataFrame()

    both = set(frame.loc[frame["platform"] == "facebook", "outlet_name"]) & set(
        frame.loc[frame["platform"] == "web", "outlet_name"]
    )
    if len(both) < 4:
        return pd.DataFrame()

    work = frame[frame["outlet_name"].isin(both)]
    rows: list[dict[str, object]] = []

    for construct, columns in COMPARABLE_CONSTRUCTS.items():
        present = [c for c in columns if c in work.columns]
        if not present:
            continue

        profiles = {}
        for platform in ("web", "facebook"):
            block = work[work["platform"] == platform]
            counts = block.groupby("outlet_name").size()
            keep = counts[counts >= min_items].index
            block = block[block["outlet_name"].isin(keep)]
            if block.empty:
                break
            standardized = (block[present] - block[present].mean()) / block[
                present
            ].std().replace(0, np.nan)
            profiles[platform] = standardized.mean(axis=1).groupby(
                block["outlet_name"]
            ).mean()

        if len(profiles) < 2:
            continue
        shared = profiles["web"].index.intersection(profiles["facebook"].index)
        if len(shared) < 4:
            continue

        rho = profiles["web"][shared].corr(profiles["facebook"][shared], method="spearman")
        rows.append(
            {
                "конструкт": construct,
                "ρ (уеб ↔ facebook)": round(float(rho), 3),
                "медии": len(shared),
                "пренася се": bool(rho > 0.4),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("ρ (уеб ↔ facebook)", ascending=False)
