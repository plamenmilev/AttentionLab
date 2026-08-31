"""A1 — NLP подготовка: лематизация и честотни речници на N-грами.

Съответства на експеримент A1 от пътната карта (Глава 2, т. 2.2 и Глава 3).

Целта е двойна: да произведе чистите леми, върху които стъпват B1 и всичко
останало, и да даде честотните речници като самостоятелно доказателство —
какво изобщо говорят медиите и с какви думи.

Лематизацията подминава собствените имена (виж `nlp.looks_like_proper_noun`):
без това „Стара Загора“ става „старая загора“ и честотните речници стават
неизползваеми, защото имената са голяма част от новинарските заглавия.
"""

from __future__ import annotations

import pandas as pd

from .. import viz
from ..loaders import load_window
from ..nlp import (
    STOP_LEMMAS_BG,
    STOP_WORDS_BG,
    frequency_table,
    lexical_stats,
    normalized_entropy,
    preprocess,
)
from ..pipeline import AnalysisData
from ..timeutils import study_year, study_year_label
from .base import Experiment, ExperimentResult, Param


def _thousands(value: float) -> str:
    """Число с интервал за хиляди — прилага се само на самото число."""
    return f"{int(value):,}".replace(",", " ")


class PreprocessingExperiment(Experiment):
    id = "A1"
    title = "NLP подготовка и честотни речници на N-грами"
    question = (
        "Какъв е лексикалният профил на корпуса и кои изрази го доминират?"
    )
    modalities = ("текст",)
    construct = "подготвителен"
    platform_scope = "една платформа"

    params = (
        Param(
            "platform",
            "Платформа",
            "select",
            default="web",
            options=["web", "facebook", "youtube", "всички"],
        ),
        Param(
            "group_by",
            "Разрез",
            "select",
            default="няма",
            options=["няма", "медия", "година"],
            help="Сравнява честотните речници между медии или между години.",
        ),
        Param("top", "Брой изрази в речника", "int", default=100, minimum=20, maximum=500, step=20),
        Param(
            "min_count",
            "Минимална честота",
            "int",
            default=3,
            minimum=1,
            maximum=50,
            help="Изрази под този праг отпадат — иначе речникът е пълен с грешки от лематизацията.",
        ),
        Param(
            "max_rows",
            "Таван на записите",
            "int",
            default=200000,
            minimum=5000,
            maximum=4000000,
            step=5000,
            help=(
                "Лематизацията е около 30 000 заглавия в секунда, тоест целият корпус е "
                "по силите ѝ. Таванът обаче се ЗАПАЗВА нарочно: type-token ratio и "
                "ентропията зависят от размера на извадката — речникът расте подлинейно "
                "спрямо токените. При 3.7 млн. TTR неизбежно пада и числото не става "
                "по-точно, а мери друго. Такива показатели се докладват при фиксирано n."
            ),
        ),
        Param("use_full_corpus", "Пълен корпус вместо извадката", "bool", default=True),
    )

    def run(self, data: AnalysisData, **params) -> ExperimentResult:
        options = self.resolve_params(params)

        frame = self._source(data, options)
        if frame.empty:
            return self._insufficient("няма записи за избраната платформа")

        documents = [preprocess(title) for title in frame["title"].astype(str)]
        frame = frame.assign(_леми=documents)

        stats = lexical_stats(documents)
        stats["нормализирана ентропия"] = normalized_entropy(documents)

        tables: dict[str, pd.DataFrame] = {
            "Лексикален профил": pd.DataFrame(
                [{"показател": k, "стойност": round(v, 4)} for k, v in stats.items()]
            )
        }

        top = int(options["top"])
        min_count = int(options["min_count"])
        for n in (1, 2, 3):
            tables[f"{n}-грами"] = frequency_table(
                documents, n=n, top=top, min_count=min_count
            )

        figures: dict[str, object] = {
            "Топ униграми": viz.horizontal_bar(
                tables["1-грами"].head(25).set_index("израз")["честота"],
                title="Най-чести леми",
                x_label="честота",
            ),
            "Топ биграми": viz.horizontal_bar(
                tables["2-грами"].head(25).set_index("израз")["честота"],
                title="Най-чести двойки",
                x_label="честота",
            ),
        }

        notes = [
            "Лематизацията подминава собствените имена (главна буква извън "
            "началото или изцяло главни букви). Цената е, че първата дума в "
            "заглавието не се разпознава като име — обратната грешка обаче би "
            "развалила всяко име в корпуса.",
            f"Стоп-думи: {len(STOP_WORDS_BG)} словоформи и {len(STOP_LEMMAS_BG)} "
            "леми на служебни думи. Вторите са нужни, защото филтърът работи "
            "след лематизацията: „ще“ става „ща“ и иначе излиза най-честата дума "
            "в целия корпус.",
        ]

        # --- разрез по медии или години --------------------------------
        if options["group_by"] != "няма":
            key = (
                frame["outlet_name"].astype(str)
                if options["group_by"] == "медия"
                else pd.Series(
                    # Същата конвенция като в B1: годината тече от юли до юни,
                    # иначе първата и последната кошница са половинки.
                    [
                        study_year_label(y)
                        for y in study_year(
                            pd.to_datetime(frame["published_at"], utc=True).dt.tz_convert(
                                self.config.project.timezone
                            )
                        )
                    ],
                    index=frame.index,
                )
            )
            frame = frame.assign(_група=key.to_numpy())

            rows = []
            distinctive: list[pd.DataFrame] = []
            skipped: list[str] = []
            for group, subset in frame.groupby("_група", sort=True):
                docs = list(subset["_леми"])
                table = frequency_table(docs, n=1, top=15, min_count=min_count)
                if table.empty:
                    # Група под прага `min_count` не дава речник. Среща се при
                    # остатъчни записи извън периода на събиране и при много
                    # малка медия — пропуска се, вместо да проваля разреза.
                    skipped.append(f"{group} ({len(docs)} записа)")
                    continue

                group_stats = lexical_stats(docs)
                rows.append(
                    {
                        options["group_by"]: group,
                        "документи": int(group_stats["документи"]),
                        "токени": int(group_stats["токени"]),
                        "различни леми": int(group_stats["различни леми"]),
                        "средна дължина": round(group_stats["средна дължина"], 2),
                        "нормализирана ентропия": round(normalized_entropy(docs), 4),
                    }
                )
                table.insert(0, options["group_by"], group)
                distinctive.append(table)

            if skipped:
                notes.append(
                    "Пропуснати групи без достатъчно записи за речник: "
                    + ", ".join(skipped)
                )

            profile = pd.DataFrame(rows)
            tables[f"Профил по {options['group_by']}"] = profile
            tables[f"Топ леми по {options['group_by']}"] = pd.concat(
                distinctive, ignore_index=True
            )

            figures[f"Ентропия по {options['group_by']}"] = viz.bar(
                profile, options["group_by"], "нормализирана ентропия",
                title="Разнообразие на речника",
            )

        return self._result(
            summary=(
                f"{_thousands(stats['документи'])} заглавия, "
                f"{_thousands(stats['токени'])} токена, "
                f"{_thousands(stats['различни леми'])} различни леми "
                f"(TTR {stats['type-token ratio']:.3f}, "
                f"нормализирана ентропия {stats['нормализирана ентропия']:.3f})."
            ),
            metrics={
                "документи": stats["документи"],
                "токени": stats["токени"],
                "различни леми": stats["различни леми"],
                "type-token ratio": stats["type-token ratio"],
                "нормализирана ентропия": stats["нормализирана ентропия"],
            },
            tables=tables,
            figures=figures,
            notes=notes,
            params=options,
        )

    def _source(self, data: AnalysisData, options: dict) -> pd.DataFrame:
        """Пълният корпус или глобалната извадка, според параметъра."""
        max_rows = int(options["max_rows"])

        if not options["use_full_corpus"]:
            frame = data.frame
            if options["platform"] != "всички":
                frame = frame[frame["platform"] == options["platform"]]
            return frame.head(max_rows)

        platforms = (
            ["web", "facebook", "youtube"]
            if options["platform"] == "всички"
            else [options["platform"]]
        )
        frames = []
        for platform in platforms:
            try:
                # 600 месеца назад = целият наличен период.
                frames.append(load_window(platform, self.config, months_back=600))
            except (KeyError, FileNotFoundError):
                continue

        if not frames:
            return pd.DataFrame()

        frame = pd.concat(frames, ignore_index=True).dropna(subset=["title"])
        if len(frame) > max_rows:
            frame = frame.sample(max_rows, random_state=self.config.project.random_seed)
        return frame.reset_index(drop=True)
