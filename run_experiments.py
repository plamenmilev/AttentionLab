"""Изпълнение на експериментите от команден ред — за пакетни пускания и CI.

Примери:

    python run_experiments.py --list
    python run_experiments.py --all
    python run_experiments.py E3 E4 --param target=y_log_engagement
    python run_experiments.py --demo --all
"""

from __future__ import annotations

import argparse
import sys

from attentionlab.config import get_config
from attentionlab.experiments import all_experiments, catalogue, get_experiment
from attentionlab.export import export_result, summary_report
from attentionlab.pipeline import build_analysis_frame, invalidate_cache
from attentionlab.synthetic import generate_all


from attentionlab.console import writable_console as _writable_console


def _пускания(experiments, data, overrides) -> list[tuple[object, str | None]]:
    """Кои пускания се правят за всеки експеримент.

    Експеримент с `platform_scope == "обединен"` се пуска **по платформи и
    обединено**, а не само обединено. Причината е измерена, не предпазливост:
    при E1 обединеният модел дава R² = 0.125, а поотделно 0.206 в YouTube и
    0.133 във Facebook — обединеното е ПОД двете, защото моделът се учи на
    правила, които на едната платформа важат в обратна посока. Същото
    разминаване се появи при валентността, при асиметрията на негативността и
    при товара на платформата.

    Списък с изключения по име тук би остарял тихо при следващия добавен
    експеримент. Затова решението идва от декларацията при самия експеримент:
    „платформата е вътре“ (S1, S6) значи, че обединяването е предметът, не риск.

    Изрично подаден `--param platform=…` изключва цикъла: щом човек е поискал
    една платформа, той знае какво иска.
    """
    ако_поискана = overrides.get("platform")
    налични = (
        sorted(data.frame["platform"].dropna().unique())
        if "platform" in data.frame.columns
        else []
    )
    редове: list[tuple[object, str | None]] = []
    for e in experiments:
        има_параметър = any(p.name == "platform" for p in e.params)
        if (
            getattr(e, "platform_scope", "") != "обединен"
            or not има_параметър
            or ако_поискана
            or len(налични) < 2
        ):
            редове.append((e, None))
            continue
        иска_метрики = any("ангажираност" in r for r in getattr(e, "requires", ()))
        for платформа in налични:
            част = data.frame[data.frame["platform"] == платформа]
            # Под 500 наблюдения пускането е предизвестен отказ, а отказите
            # раздуват списъка с провали и крият истинските.
            if len(част) < 500:
                continue
            # Уеб няма метрики; пускане на E-експеримент там е сигурен отказ.
            if иска_метрики and "y_age_adjusted" in част.columns:
                if част["y_age_adjusted"].notna().sum() < 500:
                    continue
            редове.append((e, платформа))
        редове.append((e, "всички"))
    return редове


def main(argv: list[str] | None = None) -> int:
    _writable_console()
    parser = argparse.ArgumentParser(description="AttentionLab — изпълнение на експерименти")
    parser.add_argument("experiments", nargs="*", help="номера на експерименти, напр. E2 E3")
    parser.add_argument("--all", action="store_true", help="изпълни всички")
    parser.add_argument("--list", action="store_true", help="покажи плана и излез")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="преобразувай суровите .ods файлове в parquet преди изпълнение",
    )
    parser.add_argument("--demo", action="store_true", help="генерирай демо данни преди изпълнение")
    parser.add_argument("--rebuild", action="store_true", help="преизчисли признаците от нулата")
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="КЛЮЧ=СТОЙНОСТ",
        help="параметър за експериментите (може да се повтаря)",
    )
    args = parser.parse_args(argv)

    config = get_config()

    if args.list:
        for row in catalogue():
            print(f"{row['№']:<4} {row['експеримент']}")
            print(f"     {row['изследователски въпрос']}")
        return 0

    if args.ingest:
        from attentionlab.ingest import ingest_all

        for report in ingest_all(config, progress=lambda m: print("  ", m, flush=True)):
            print(report.to_frame().to_string(index=False))
        args.rebuild = True

    if args.demo:
        written = generate_all(config)
        print("демо данни:", ", ".join(f"{k}={v}" for k, v in written.items()))
        args.rebuild = True

    if args.rebuild:
        invalidate_cache(config)

    print("подготовка на аналитичната таблица…")
    data = build_analysis_frame(
        config,
        use_cache=not args.rebuild,
        progress=lambda message: print(f"  {message}", flush=True),
    )
    if data.frame.empty:
        print("няма данни — постави файловете или пусни с --demo", file=sys.stderr)
        return 1
    print(f"  {len(data.frame)} наблюдения, {len(data.feature_columns)} признака")
    for note in data.notes:
        print(f"  бележка: {note}")

    if args.all or not args.experiments:
        selected = all_experiments(config)
    else:
        selected = [get_experiment(name, config) for name in args.experiments]

    overrides = dict(_parse_param(item) for item in args.param)

    results = []
    failures: list[str] = []
    for experiment, платформа in _пускания(selected, data, overrides):
        етикет = experiment.id if платформа is None else f"{experiment.id} · {платформа}"
        print(f"\n=== {етикет} — {experiment.title} ===")
        applicable = {
            k: v for k, v in overrides.items() if k in {p.name for p in experiment.params}
        }
        if платформа is not None:
            applicable["platform"] = платформа
        try:
            result = experiment.run(data, **applicable)
            if платформа is not None:
                result.variant = платформа
        except Exception as exc:
            # Провалът се брои: иначе при `--all` един счупен експеримент минава
            # незабелязано и липсата му се открива чак в експорта.
            failures.append(f"{етикет}: {type(exc).__name__}: {exc}")
            print(f"  ПРОВАЛ: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        print(f"  {result.summary}")
        for name, value in result.metrics.items():
            formatted = f"{value:.4f}" if isinstance(value, float) else value
            print(f"    {name}: {formatted}")
        for note in result.notes:
            print(f"    бележка: {note}")

        if result.tables or result.figures:
            folder = export_result(result, config)
            print(f"    записано в: {folder}")
        results.append(result)

    if results:
        path = summary_report(results, config)
        print(f"\nобобщение: {path}")

    if failures:
        print(f"\nПРОВАЛЕНИ: {len(failures)} от {len(results) + len(failures)} пускания", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1

    return 0


def _parse_param(item: str) -> tuple[str, object]:
    key, _, raw = item.partition("=")
    key = key.strip()
    raw = raw.strip()

    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return key, lowered == "true"
    try:
        return key, int(raw)
    except ValueError:
        pass
    try:
        return key, float(raw)
    except ValueError:
        return key, raw


if __name__ == "__main__":
    raise SystemExit(main())
