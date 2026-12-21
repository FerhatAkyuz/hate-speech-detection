"""Deney yapılandırması: YAML dosyası + komut satırından `a.b=c` geçersiz kılmaları."""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    cache_dir: str = "data/raw"
    label_scheme: str = "binary"  # binary | three_class
    rationale_aggregation: str = "majority"  # majority | any | all
    drop_placeholders: list[str] = field(default_factory=lambda: ["<user>", "<url>", "<email>", "<phone>"])
    drop_toxic_without_rationale: bool = True
    use_synthetic: bool = False
    synthetic_path: str = "data/synthetic.csv"
    max_length: int = 128
    max_train_samples: int | None = None
    max_eval_samples: int | None = None


@dataclass
class ModelConfig:
    name_or_path: str = "distilbert-base-uncased"


@dataclass
class DistillConfig:
    teacher: str | None = None  # eğitilmiş öğretmen modelin klasörü
    alpha: float = 0.5  # CE ağırlığı; (1 - alpha) KD ağırlığı
    temperature: float = 2.0


@dataclass
class RationaleConfig:
    # > 0 ise son katmandaki [CLS] dikkat dağılımı insan gerekçesine yaklaştırılır (HateXplain [Attn]).
    supervision_weight: float = 0.0


@dataclass
class BaselineConfig:
    # TF-IDF (kelime 1..ngram_max) + lojistik regresyon; C değeri val macro F1 ile seçilir.
    c_grid: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ngram_max: int = 2
    min_df: int = 2
    max_features: int | None = 200000
    class_weight: str | None = "balanced"


@dataclass
class TrainConfig:
    output_dir: str = "outputs/run"
    epochs: float = 3.0
    learning_rate: float = 2e-5
    batch_size: int = 16
    eval_batch_size: int = 64
    gradient_accumulation_steps: int = 1
    weight_decay: float = 0.01
    warmup_steps: int = 0
    scheduler: str = "linear"
    early_stopping_patience: int = 0  # 0 = kapalı
    metric_for_best_model: str = "f1_macro"
    class_weights: bool = False  # sınıf dengesizliği için ağırlıklı CE
    fp16: str = "auto"  # auto | true | false
    seed: int = 42
    logging_steps: int = 50
    save_total_limit: int = 1
    keep_checkpoints: bool = False  # False: eğitim sonunda checkpoints/ silinir, yalnızca final/ kalır


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    rationale: RationaleConfig = field(default_factory=RationaleConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True))


def _coerce(value: Any, tp: Any, name: str) -> Any:
    """YAML değerini alan tipine çevirir (ör. YAML'ın metin olarak okuduğu '2e-5' -> float)."""
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if value is None:
            return None
        return _coerce(value, args[0], name) if len(args) == 1 else value
    if value is None:
        return value
    try:
        if tp is bool:
            if isinstance(value, str):
                low = value.strip().lower()
                if low in ("true", "1", "yes", "on"):
                    return True
                if low in ("false", "0", "no", "off"):
                    return False
                raise ValueError
            return bool(value)
        if tp is float:
            return float(value)
        if tp is int:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            return int(value)
        if tp is str:
            return str(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name}: {value!r} değeri {getattr(tp, '__name__', tp)} tipine çevrilemiyor") from e
    return value


def _build(cls, values: dict[str, Any]):
    known = {f.name: f for f in dataclasses.fields(cls)}
    hints = typing.get_type_hints(cls)
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"{cls.__name__}: bilinmeyen alan(lar): {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        sub = known[name].default_factory if known[name].default_factory is not dataclasses.MISSING else None
        if sub is not None and dataclasses.is_dataclass(sub) and isinstance(value, dict):
            kwargs[name] = _build(sub, value)
        else:
            kwargs[name] = _coerce(value, hints[name], f"{cls.__name__}.{name}")
    return cls(**kwargs)


def apply_overrides(raw: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """`train.epochs=1` gibi ifadeleri iç içe sözlüğe uygular (değerler YAML olarak çözülür)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Geçersiz override (anahtar=değer beklenir): {item!r}")
        key, value = item.split("=", 1)
        node = raw
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ExperimentConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw = apply_overrides(raw, overrides)
    cfg = _build(ExperimentConfig, raw)
    validate(cfg)
    return cfg


def validate(cfg: ExperimentConfig) -> None:
    if cfg.data.label_scheme not in ("binary", "three_class"):
        raise ValueError("data.label_scheme 'binary' veya 'three_class' olmalı")
    if cfg.data.rationale_aggregation not in ("majority", "any", "all"):
        raise ValueError("data.rationale_aggregation 'majority', 'any' veya 'all' olmalı")
    if not 0.0 <= cfg.distill.alpha <= 1.0:
        raise ValueError("distill.alpha [0, 1] aralığında olmalı")
    if cfg.distill.temperature <= 0:
        raise ValueError("distill.temperature pozitif olmalı")
    if cfg.rationale.supervision_weight < 0:
        raise ValueError("rationale.supervision_weight negatif olamaz")
    if str(cfg.train.fp16).lower() not in ("auto", "true", "false"):
        raise ValueError("train.fp16 'auto', 'true' veya 'false' olmalı")
