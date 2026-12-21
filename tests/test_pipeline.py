"""Uçtan uca entegrasyon testleri: minik modellerle gerçek eğitim, değerlendirme, açıklama ve CLI."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")

from conftest import tiny_overrides  # noqa: E402
from hatespeech.cli import main as cli  # noqa: E402
from hatespeech.config import load_config  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def teacher_run(raw_dir, tiny_models, tmp_path_factory):
    from hatespeech.training import run_training

    out = tmp_path_factory.mktemp("teacher")
    cfg = load_config(
        None, tiny_overrides(raw_dir, tiny_models["bert"], out, "name=teacher", "train.class_weights=true")
    )
    return out, run_training(cfg)


def test_training_outputs(teacher_run):
    out, res = teacher_run
    for f in (
        "config.yaml",
        "metrics.json",
        "log_history.json",
        "predictions_test.csv",
        "predictions_val.csv",
        "confusion_matrix_test.png",
    ):
        assert (out / f).exists(), f
    assert (out / "final" / "config.json").exists() and (out / "final" / "hatespeech_meta.json").exists()
    assert not (out / "checkpoints").exists()
    metrics = json.loads((out / "metrics.json").read_text())  # geçerli JSON (NaN yok)
    c = metrics["test"]["classification"]
    assert 0.0 <= c["accuracy"] <= 1.0 and c["n"] == res["n_examples"]["test"]
    assert "gmb_bpsn" in metrics["test"]["bias"]["summary"]
    assert metrics["environment"]["torch"]


def test_distillation_and_rationale(raw_dir, tiny_models, teacher_run, tmp_path):
    from hatespeech.training import run_training

    teacher_out, _ = teacher_run
    cfg = load_config(
        None,
        tiny_overrides(
            raw_dir, tiny_models["distilbert"], tmp_path, "name=student",
            f"distill.teacher={teacher_out / 'final'}", "rationale.supervision_weight=1.0",
        ),
    )  # fmt: skip
    res = run_training(cfg)
    assert res["test"]["classification"]["n"] > 0
    cfg_json = json.loads((tmp_path / "final" / "config.json").read_text())
    assert cfg_json.get("attn_implementation") in (None, "sdpa")  # eager kalıcı olarak kaydedilmez


def test_teacher_vocab_mismatch(raw_dir, tiny_models, teacher_run, tmp_path):
    from transformers import BertModel

    from hatespeech.modeling import load_tokenizer
    from hatespeech.training import run_training

    other = tmp_path / "other"
    tok = load_tokenizer(tiny_models["bert"])
    tok.add_tokens(["brandnewword"])
    tok.save_pretrained(other)
    BertModel.from_pretrained(tiny_models["bert"]).save_pretrained(other)
    teacher_out, _ = teacher_run
    cfg = load_config(
        None, tiny_overrides(raw_dir, str(other), tmp_path / "o", f"distill.teacher={teacher_out / 'final'}")
    )
    with pytest.raises(ValueError, match="kelime dağarcığı"):
        run_training(cfg)


def test_three_class(raw_dir, tiny_models, tmp_path):
    from hatespeech.training import run_training

    cfg = load_config(
        None,
        tiny_overrides(
            raw_dir, tiny_models["bert"], tmp_path, "data.label_scheme=three_class", "train.epochs=1"
        ),
    )
    res = run_training(cfg)
    assert len(res["test"]["classification"]["confusion_matrix"]) == 3
    assert "auroc_macro_ovr" in res["test"]["classification"]


def test_predictor_methods(teacher_run):
    from hatespeech.predictor import TRANSFORMER_METHODS, load_predictor

    out, _ = teacher_run
    p = load_predictor(out)
    res = p.predict(["@bob you are filthy vermin", ""])
    assert res[0]["tokens"] == ["you", "are", "filthy", "vermin"] and res[1]["tokens"] == []
    assert abs(sum(res[0]["probs"].values()) - 1) < 1e-5
    toks = ["they", "are", "filthy", "vermin"]
    for m in TRANSFORMER_METHODS:
        s = p.word_scores(toks, m, num_samples=50)
        assert s.shape == (4,) and np.isfinite(s).all(), m
    with pytest.raises(ValueError):
        p.word_scores(toks, "shap")


def test_integrated_gradients_completeness(teacher_run):
    import torch

    from hatespeech.predictor import load_predictor

    out, _ = teacher_run
    p = load_predictor(out)
    enc = p._encode([["they", "are", "filthy", "vermin"]])
    inp = p._model_inputs(enc)
    with torch.no_grad():
        emb = p.model.get_input_embeddings()(inp["input_ids"])
        f1 = p._toxic_logprob(p.model(inputs_embeds=emb, attention_mask=inp["attention_mask"]).logits).item()
        f0 = p._toxic_logprob(
            p.model(inputs_embeds=emb * 0, attention_mask=inp["attention_mask"]).logits
        ).item()
    attr = p._integrated(enc, steps=256, baseline_scale=0.0)
    assert attr.sum() == pytest.approx(f1 - f0, abs=1e-3)


def test_explanation_eval(teacher_run, raw_dir):
    from hatespeech.explain import run_explanation_eval
    from hatespeech.predictor import load_predictor

    out, _ = teacher_run
    res = run_explanation_eval(
        load_predictor(out), ["occlusion", "attention"], cache_dir=str(raw_dir), num_examples=5
    )
    for m in ("occlusion", "attention"):
        s = res["methods"][m]["summary"]
        assert s["n_explained"] == 5 and s["n_failed"] == 0
        assert 0 <= s["plausibility"]["token_f1"] <= 1


def test_baseline_and_cli(raw_dir, teacher_run, tmp_path, capsys):
    base_out = tmp_path / "tfidf"
    cli(
        [
            "baseline",
            "--set",
            f"data.cache_dir={raw_dir}",
            f"train.output_dir={base_out}",
            "name=tfidf",
            "baseline.min_df=1",
        ]
    )
    assert (base_out / "model.joblib").exists()
    cli(
        [
            "explain",
            "--model",
            str(base_out),
            "--methods",
            "all",
            "--num-examples",
            "4",
            "--lime-samples",
            "50",
            "--cache-dir",
            str(raw_dir),
        ]
    )
    assert set(json.loads((base_out / "explanations.json").read_text())["methods"]) == {"occlusion", "lime"}

    capsys.readouterr()
    cli(["predict", "--model", str(base_out), "--explain", "occlusion", "they are vermin"])
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["label"] in ("normal", "toxic") and "2:vermin" in line["word_scores"]

    teacher_out, _ = teacher_run
    md_path = tmp_path / "results.md"
    cli(["compare", str(base_out), str(teacher_out), str(tmp_path / "missing"), "--output", str(md_path)])
    md = md_path.read_text()
    assert "| tfidf |" in md and "| teacher |" in md and "Açıklanabilirlik" in md
