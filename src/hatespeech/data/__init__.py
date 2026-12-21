from .download import ensure_raw_files, load_raw
from .hatexplain import (
    BIAS_COMMUNITIES,
    Post,
    SplitStats,
    aggregate_rationale,
    aggregate_targets,
    build_splits,
    label_distribution,
    load_synthetic,
    parse_post,
)
from .labels import BINARY, NORMAL_ID, THREE_CLASS, LabelScheme, get_scheme
from .preprocessing import clean_token, clean_tokens, tokenize_raw_text

__all__ = [
    "BIAS_COMMUNITIES", "BINARY", "NORMAL_ID", "THREE_CLASS", "LabelScheme", "Post", "SplitStats",
    "aggregate_rationale", "aggregate_targets", "build_splits", "clean_token", "clean_tokens",
    "ensure_raw_files", "get_scheme", "label_distribution", "load_raw", "load_synthetic",
    "parse_post", "tokenize_raw_text",
]  # fmt: skip


def load_dataset_from_config(cfg):
    """DataConfig'ten bölünmeleri (ve isteğe bağlı sentetik veriyi) yükler."""
    data, divisions = load_raw(cfg.cache_dir)
    scheme = get_scheme(cfg.label_scheme)
    splits, stats = build_splits(
        data,
        divisions,
        scheme=scheme,
        rationale_mode=cfg.rationale_aggregation,
        drop=tuple(cfg.drop_placeholders),
        drop_toxic_without_rationale=cfg.drop_toxic_without_rationale,
    )
    if cfg.use_synthetic:
        splits["train"] = splits["train"] + load_synthetic(cfg.synthetic_path, scheme)
    return splits, stats, scheme
