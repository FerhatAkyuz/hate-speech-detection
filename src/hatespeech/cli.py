"""`hsd` komut satırı arayüzü.

hsd data-report                               veri kalite raporu
hsd train    --config configs/x.yaml [--set train.epochs=1 ...]
hsd baseline --config configs/baseline_tfidf.yaml
hsd explain  --model outputs/x --methods occlusion lime ...
hsd predict  --model outputs/x "metin" ["metin" ...] [--explain occlusion]
hsd compare  outputs/* [--output results.md]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

logger = logging.getLogger("hatespeech")


# --------------------------------------------------------------------------- #
def cmd_data_report(args) -> None:
    from .data import BIAS_COMMUNITIES, build_splits, get_scheme, label_distribution, load_raw

    data, divisions = load_raw(args.cache_dir)
    print(f"Ham gönderi: {len(data)}  |  bölünmelerde: {sum(len(v) for v in divisions.values())}")
    for name in ("binary", "three_class"):
        scheme = get_scheme(name)
        splits, stats = build_splits(data, divisions, scheme=scheme)
        print(f"\n=== {name} ===")
        for split, posts in splits.items():
            st = stats[split]
            print(
                f"{split:5s}: {st.kept:6d}/{st.total:<6d} {label_distribution(posts, scheme)}"
                f"  [çoğunluk yok: {st.no_majority}, boş: {st.empty_after_cleaning},"
                f" gerekçesiz toksik (atılan): {st.toxic_without_rationale}]"
            )
    splits, _ = build_splits(data, divisions, scheme="binary")
    test = splits["test"]
    print("\nTest setinde hedef topluluklar (>= 2 etiketleyici):")
    c = Counter(t for p in test for t in p.targets)
    for g in BIAS_COMMUNITIES:
        tox = sum(1 for p in test if g in p.targets and p.label == 1)
        print(f"  {g:11s} n={c.get(g, 0):4d}  toksik={tox:4d}  normal={c.get(g, 0) - tox:4d}")
    lens = sorted(len(p.tokens) for p in splits["train"])
    print(
        f"\nTrain kelime uzunluğu: medyan={lens[len(lens) // 2]}, %99={lens[int(len(lens) * 0.99)]}, maks={lens[-1]}"
    )


def cmd_train(args) -> None:
    from .config import load_config
    from .training import run_training

    cfg = load_config(args.config, args.set)
    run_training(cfg)


def cmd_baseline(args) -> None:
    from .baseline import run_baseline
    from .config import load_config

    cfg = load_config(args.config, args.set)
    run_baseline(cfg)


def cmd_explain(args) -> None:
    from .explain import run_explanation_eval
    from .predictor import load_predictor
    from .utils import dump_json

    predictor = load_predictor(args.model)
    methods = list(predictor.methods) if args.methods == ["all"] else args.methods
    k = args.k if args.k == "auto" else int(args.k)
    result = run_explanation_eval(
        predictor,
        methods,
        cache_dir=args.cache_dir,
        num_examples=args.num_examples or None,
        only_correct=args.only_correct,
        k=k,
        seed=args.seed,
        lime_samples=args.lime_samples,
        ig_steps=args.ig_steps,
    )
    run_dir = Path(args.model)
    if run_dir.name == "final" or run_dir.suffix == ".joblib":
        run_dir = run_dir.parent
    output = Path(args.output) if args.output else run_dir / "explanations.json"
    dump_json(result, output)
    print(f"\n{'yöntem':22s} {'token F1':>9s} {'IOU F1':>8s} {'AUPRC':>7s} {'comp.':>7s} {'suff.':>7s}")
    for m, r in result["methods"].items():
        s = r["summary"]
        pl, fa = s["plausibility"], s["faithfulness"]
        print(
            f"{m:22s} {pl['token_f1']:9.4f} {pl['iou_f1']:8.4f} {pl['auprc']:7.4f}"
            f" {fa['comprehensiveness']:7.4f} {fa['sufficiency']:7.4f}"
        )
    print(f"\nKaydedildi: {output}")


def cmd_predict(args) -> None:
    from .predictor import load_predictor

    predictor = load_predictor(args.model)
    texts = args.texts or [line.rstrip("\n") for line in sys.stdin if line.strip()]
    for text, res in zip(texts, predictor.predict(texts), strict=True):
        if args.explain and res["tokens"]:
            scores = predictor.word_scores(res["tokens"], args.explain)
            res["word_scores"] = {
                f"{i}:{t}": round(float(s), 4)
                for i, (t, s) in enumerate(zip(res["tokens"], scores, strict=True))
            }
        res["text"] = text
        print(json.dumps(res, ensure_ascii=False))


def cmd_compare(args) -> None:
    from .reporting import compare_runs

    md = compare_runs(args.runs)
    print(md)
    if args.output:
        Path(args.output).write_text(md + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hsd", description="HateXplain nefret söylemi tespiti")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("data-report", help="veri kalite raporu")
    s.add_argument("--cache-dir", default="data/raw")
    s.set_defaults(func=cmd_data_report)

    for name, func, help_ in (
        ("train", cmd_train, "transformer eğit"),
        ("baseline", cmd_baseline, "TF-IDF baseline eğit"),
    ):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--config", help="YAML yapılandırma dosyası")
        s.add_argument("--set", nargs="*", default=[], metavar="ANAHTAR=DEĞER", help="ör. train.epochs=1")
        s.set_defaults(func=func)

    s = sub.add_parser("explain", help="açıklama yöntemlerini değerlendir (plausibility + faithfulness)")
    s.add_argument("--model", required=True, help="çalışma klasörü, final/ klasörü ya da model.joblib")
    s.add_argument("--methods", nargs="+", default=["occlusion"], help="yöntem adları ya da 'all'")
    s.add_argument("--num-examples", type=int, default=200, help="0 = uygun tüm örnekler")
    s.add_argument("--k", default="5", help="top-k kelime; 'auto' = insan gerekçesi uzunluğu")
    s.add_argument("--only-correct", action="store_true", help="yalnızca modelin toksik dediği örnekler")
    s.add_argument("--lime-samples", type=int, default=1000)
    s.add_argument("--ig-steps", type=int, default=32)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--cache-dir", default="data/raw")
    s.add_argument("--output", help="varsayılan: <çalışma klasörü>/explanations.json")
    s.set_defaults(func=cmd_explain)

    s = sub.add_parser("predict", help="metin(ler) için tahmin")
    s.add_argument("--model", required=True)
    s.add_argument("--explain", help="kelime skorları için yöntem (ör. occlusion)")
    s.add_argument("texts", nargs="*", help="metinler (verilmezse stdin'den satır satır)")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("compare", help="çalışmaları karşılaştıran Markdown tablosu")
    s.add_argument("runs", nargs="+")
    s.add_argument("--output")
    s.set_defaults(func=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> None:
    from .utils import setup_logging

    args = build_parser().parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    args.func(args)


if __name__ == "__main__":
    main()
