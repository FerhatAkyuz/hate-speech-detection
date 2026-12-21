from pathlib import Path

import pytest

from hatespeech.config import ExperimentConfig, apply_overrides, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_defaults():
    cfg = load_config()
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.data.label_scheme == "binary" and cfg.distill.teacher is None


def test_overrides_and_type_coercion():
    cfg = load_config(
        None,
        [
            "train.learning_rate=5e-4",
            "train.epochs=2",
            "train.class_weights=yes",
            "data.max_train_samples=null",
        ],
    )
    assert cfg.train.learning_rate == pytest.approx(5e-4) and isinstance(cfg.train.learning_rate, float)
    assert cfg.train.epochs == 2.0 and cfg.train.class_weights is True and cfg.data.max_train_samples is None


@pytest.mark.parametrize(
    "override",
    [
        "train.batch_size=abc",
        "train.unknown=1",
        "data.label_scheme=five",
        "distill.alpha=1.5",
        "rationale.supervision_weight=-1",
        "noequals",
    ],
)
def test_invalid(override):
    with pytest.raises(ValueError):
        load_config(None, [override])


def test_apply_overrides_nested():
    assert apply_overrides({}, ["a.b.c=3"]) == {"a": {"b": {"c": 3}}}


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_load(path, tmp_path):
    cfg = load_config(path)
    assert cfg.name and cfg.train.output_dir.startswith("outputs/")
    assert isinstance(cfg.train.learning_rate, float)
    cfg.save(tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").to_dict() == cfg.to_dict()
