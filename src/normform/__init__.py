"""NormForm: Context-aware Norwegian morphological standardization, alternative generation, and style auditing.

WARNING — EXPERIMENTAL & REVIEW-ONLY SOFTWARE:
NormForm is still experimental and is intended solely for review and feedback.
It is NOT meant for production use, and outputs MUST NOT be used to train
machine learning or large language models (LLMs). At this stage, we cannot
guarantee that NormForm will not introduce patterns that degrade LLM
performance; please do not use this software for training until it has been
checked and officially released.
"""
from __future__ import annotations

from .audit import (
    extract_approximate_cache_usage,
    extract_changed_alternatives,
    find_inconsistencies,
)
from .batch import (
    export_sealed_cache,
    greedy_set_cover,
    render_cached_template,
    run_batch_standardization,
)
from .categories import (
    CATEGORY_META,
    CategoryClassification,
    classify_candidate_group,
    organize_choices_by_category,
)
from .contract import (
    DIRECT_TASK,
    PROHIBITED,
    STYLE_RULE,
    STYLE_TASK,
    Template,
    clean_direct,
    parse,
    prohibited,
    style_example,
)
from .evidence import SelectionResult, find_representative_evidence
from .harness import (
    CACHE_SCHEMA,
    DEFAULT_MODEL_BY_LANG,
    DEFAULT_MODEL_ID,
    DEFAULT_NNO_MODEL_ID,
    DEFAULT_NNO_MODEL_REVISION,
    DEFAULT_NOB_MODEL_ID,
    DEFAULT_NOB_MODEL_REVISION,
    DocumentHarness,
    HarnessSummary,
    SentenceSpan,
    Standardizer,
    forced_choice,
    model_revision,
    parse_prompt_words,
    pinned_model_identifier,
    split_sentences,
)
from .model import MultitaskModel, Resolution, load_adapter, resolve
from .styles import (
    DEFAULT_STYLE_REPOS,
    DEFAULT_STYLE_REVISIONS,
    STYLE_ALIASES,
    ChoiceCache,
    NormFormYamlLoader,
    StyleProfile,
    canonical_choice_key,
    choice_key,
    invalid_pair_signature,
    is_invalid_pair,
    load_invalid_pairs,
    load_seed_cache,
    load_style_profile,
    load_yaml,
    pull_style,
    push_style,
    resolve_candidate_choice,
    resolve_style_path,
)

__version__ = "0.1.4"

__all__ = [
    "CACHE_SCHEMA",
    "CATEGORY_META",
    "CategoryClassification",
    "ChoiceCache",
    "DEFAULT_MODEL_BY_LANG",
    "DEFAULT_MODEL_ID",
    "DEFAULT_NNO_MODEL_ID",
    "DEFAULT_NNO_MODEL_REVISION",
    "DEFAULT_NOB_MODEL_ID",
    "DEFAULT_NOB_MODEL_REVISION",
    "DEFAULT_STYLE_REPOS",
    "DEFAULT_STYLE_REVISIONS",
    "DIRECT_TASK",
    "DocumentHarness",
    "HarnessSummary",
    "MultitaskModel",
    "NormFormYamlLoader",
    "PROHIBITED",
    "Resolution",
    "STYLE_ALIASES",
    "STYLE_RULE",
    "STYLE_TASK",
    "SelectionResult",
    "SentenceSpan",
    "Standardizer",
    "StyleProfile",
    "Template",
    "canonical_choice_key",
    "choice_key",
    "classify_candidate_group",
    "clean_direct",
    "export_sealed_cache",
    "extract_approximate_cache_usage",
    "extract_changed_alternatives",
    "find_inconsistencies",
    "find_representative_evidence",
    "forced_choice",
    "greedy_set_cover",
    "invalid_pair_signature",
    "is_invalid_pair",
    "load_adapter",
    "load_invalid_pairs",
    "load_seed_cache",
    "load_style_profile",
    "load_yaml",
    "model_revision",
    "organize_choices_by_category",
    "parse",
    "parse_prompt_words",
    "pinned_model_identifier",
    "prohibited",
    "pull_style",
    "push_style",
    "render_cached_template",
    "resolve",
    "resolve_candidate_choice",
    "resolve_style_path",
    "run_batch_standardization",
    "split_sentences",
    "style_example",
]
