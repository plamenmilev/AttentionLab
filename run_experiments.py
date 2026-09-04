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
from attentionlab.runner import пускания
from attentionlab.synthetic import generate_all


from attentionlab.console import writable_console as _writable_console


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
    # Два флага за едно и също нарочно: „demo“ описва как се ползва
    # (бърза проверка, че всичко върви), „synthetic“ — какво е това
    # (съвкупност с вградени известни ефекти, върху която процедурите се
    # проверяват без никакви реални данни). Вторият е името, с което разделът
    # за възпроизводимост описва проверката, и трябва да съществува.
    parser.add_argument(
        "--demo",
        "--synthetic",
        dest="demo",
        action="store_true",
        help="генерирай синтетични данни с известни ефекти преди изпълнение",
    )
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
    for experiment, платформа in пускания(selected, data, overrides):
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
