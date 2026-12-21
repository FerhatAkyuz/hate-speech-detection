"""Çalışma klasörlerindeki metrics.json / explanations.json dosyalarından karşılaştırma tablosu üretir."""

from __future__ import annotations

from pathlib import Path

from .utils import load_json


def _fmt(v) -> str:
    return "–" if v is None else f"{v:.4f}"


def _collect(run_dir: Path) -> dict | None:
    mpath = run_dir / "metrics.json"
    if not mpath.exists():
        return None
    m = load_json(mpath)
    c = m["test"]["classification"]
    b = m["test"]["bias"]["summary"]
    row = {
        "run": m.get("name", run_dir.name),
        "scheme": m.get("label_scheme", "?"),
        "accuracy": c.get("accuracy"),
        "f1_macro": c.get("f1_macro"),
        "auroc": c.get("auroc_toxicity"),
        "gmb_subgroup": b.get("gmb_subgroup"),
        "gmb_bpsn": b.get("gmb_bpsn"),
        "gmb_bnsp": b.get("gmb_bnsp"),
        "explanations": {},
    }
    epath = run_dir / "explanations.json"
    if epath.exists():
        for method, r in load_json(epath)["methods"].items():
            s = r["summary"]
            row["explanations"][method] = {
                "token_f1": s["plausibility"]["token_f1"],
                "iou_f1": s["plausibility"]["iou_f1"],
                "auprc": s["plausibility"]["auprc"],
                "comprehensiveness": s["faithfulness"]["comprehensiveness"],
                "sufficiency": s["faithfulness"]["sufficiency"],
            }
    return row


def compare_runs(run_dirs: list[str | Path]) -> str:
    rows = [r for r in (_collect(Path(d)) for d in run_dirs) if r is not None]
    if not rows:
        return "_metrics.json içeren çalışma bulunamadı._"
    lines = [
        "### Sınıflandırma ve yanlılık (test)",
        "",
        "| Çalışma | Şema | Accuracy | Macro F1 | AUROC | GMB-Subgroup | GMB-BPSN | GMB-BNSP |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['scheme']} | {_fmt(r['accuracy'])} | {_fmt(r['f1_macro'])} | {_fmt(r['auroc'])}"
            f" | {_fmt(r['gmb_subgroup'])} | {_fmt(r['gmb_bpsn'])} | {_fmt(r['gmb_bnsp'])} |"
        )
    if any(r["explanations"] for r in rows):
        lines += [
            "",
            "### Açıklanabilirlik (test, toksik gönderiler)",
            "",
            "| Çalışma | Yöntem | Token F1 | IOU F1 | AUPRC | Comprehensiveness ↑ | Sufficiency ↓ |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            for m, e in r["explanations"].items():
                lines.append(
                    f"| {r['run']} | {m} | {_fmt(e['token_f1'])} | {_fmt(e['iou_f1'])} | {_fmt(e['auprc'])}"
                    f" | {_fmt(e['comprehensiveness'])} | {_fmt(e['sufficiency'])} |"
                )
    return "\n".join(lines)
