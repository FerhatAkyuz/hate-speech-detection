"""Veri kalite raporu (eski data/analyze_quality + cleaning.py yerine).

Kullanım:
    python -m src.quality
"""

from __future__ import annotations

import argparse
from collections import Counter

from .data import (
    TOXIC_RAW_LABELS,
    binary_label,
    build_splits,
    label_counts,
    load_raw,
    three_way_disagreement,
)


def report(data: dict, divisions: dict) -> None:
    for split in ("train", "val", "test"):
        ids = divisions[split]
        n = len(ids)
        three_way = sum(three_way_disagreement(data[i]["annotators"]) for i in ids)
        toxic_ids = [i for i in ids if binary_label(data[i]["annotators"]) == 0]
        no_rat = sum(
            1
            for i in toxic_ids
            if not data[i]["rationales"] or all(sum(r) == 0 for r in data[i]["rationales"])
        )
        raw = Counter(
            max(Counter(a["label"] for a in data[i]["annotators"]).items(), key=lambda kv: kv[1])[0]
            for i in ids
            if not three_way_disagreement(data[i]["annotators"])
        )
        print(f"--- {split} ({n} gönderi) ---")
        print(f"  3 farklı etiket (3 sınıfta çoğunluk yok): {three_way} (%{three_way / n * 100:.2f})")
        print(f"  3 sınıflı çoğunluk dağılımı (kararsızlar hariç): {dict(raw)}")
        print(f"  İkili Toxic: {len(toxic_ids)}, gerekçesiz Toxic: {no_rat}")

    splits = build_splits(data, divisions)
    print("\n--- Filtre + temizlik sonrası (ikili) ---")
    for k, v in splits.items():
        print(f"  {k}: {len(v)} örnek, {label_counts(v)}")
    print(f"\n(Toxic ham etiketleri: {sorted(TOXIC_RAW_LABELS)})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", default="data/raw")
    args = p.parse_args()
    data, divisions = load_raw(args.cache_dir)
    report(data, divisions)


if __name__ == "__main__":
    main()
