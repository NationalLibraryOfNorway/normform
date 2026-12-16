"""Unit tests for the standalone NormForm package."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from normform import (
    ChoiceCache,
    DocumentHarness,
    StyleProfile,
    canonical_choice_key,
    classify_candidate_group,
    clean_direct,
    export_sealed_cache,
    extract_changed_alternatives,
    find_inconsistencies,
    forced_choice,
    greedy_set_cover,
    load_invalid_pairs,
    load_seed_cache,
    load_style_profile,
    load_yaml,
    organize_choices_by_category,
    parse,
    render_cached_template,
    resolve,
    resolve_candidate_choice,
    split_sentences,
)
from normform.cli import main as cli_main


class FakeAdapter:
    def alternatives(
        self, text: str, *, temperature: float = 0.0, strict: bool = False
    ) -> dict[str, object]:
        mapping = {
            "Jenta hoppa høyt.": "[Jenta|Jenten] [hoppa|hoppet] høyt.",
            "Boka lå på bordet.": "[Boka|Boken] lå på bordet.",
            "Jeg leste boka.": "Jeg leste [boka|boken].",
            "Jeg leste boken.": "Jeg leste [boka|boken].",
            "Boken var ny.": "[Boka|Boken] var ny.",
            "Han så et band.": "Han så et [band|bånd].",
        }
        out = mapping.get(text, text)
        return {
            "task": "create_morphological_alternatives",
            "text": out,
            "raw_proposal": out,
            "source_copy_fallback": False,
        }

    def style(
        self,
        words: Sequence[str],
        input_text: str,
        *,
        temperature: float = 0.0,
        strict: bool = False,
    ) -> dict[str, object]:
        tmpl = parse(input_text)
        chosen = []
        for grp in tmpl.groups:
            if "jenta" in [w.lower() for w in words] and "Jenta" in grp:
                chosen.append("Jenta")
            elif "hoppa" in [w.lower() for w in words] and "hoppa" in grp:
                chosen.append("hoppa")
            else:
                chosen.append(grp[-1])
        rendered = tmpl.render(tuple(chosen))
        return {
            "task": "skriv_i_samme_morfologiske_stil",
            "text": rendered,
            "raw_proposal": rendered,
            "choices": tuple(chosen),
        }


def test_contract_parse_align_and_clean_direct() -> None:
    tmpl = parse("[Katta|Katten] ligger på [matta|matten] [1].")
    assert tmpl.groups == (("Katta", "Katten"), ("matta", "matten"))
    assert tmpl.align("Katta ligger på matten [1].") == ("Katta", "matten")

    # Prohibited group [et|ett] is automatically collapsed to source token
    cleaned = clean_direct("Jeg har et hus.", "Jeg har [et|ett] [hus|huset].")
    assert cleaned == "Jeg har et [hus|huset]."


def test_constrained_beam_resolve() -> None:
    sentence = "[Katta|Katten] ligger på [matta|matten]."
    res = resolve(
        sentence,
        proposal="Invalid literal modification",
        score=lambda cands: [1.0 if "Katten" in c and "matten" in c else 0.0 for c in cands],
        beam_size=2,
    )
    assert res.used_constrained_search is True
    assert res.text == "Katten ligger på matten."
    assert res.choices == ("Katten", "matten")


def test_yaml_loader_preserves_norwegian_no(tmp_path: Path) -> None:
    yaml_file = tmp_path / "style.yaml"
    yaml_file.write_text(
        "_metadata:\n  language: nno\n  preserve_unreviewed: true\n"
        "choices:\n  no | nå: no\n  boka | boken: boka\n"
        "invalid_pairs:\n  band | bånd: cross-role homograph\n",
        encoding="utf-8",
    )
    parsed = load_yaml(yaml_file.read_text(encoding="utf-8"))
    assert parsed["_metadata"]["preserve_unreviewed"] is True
    assert parsed["choices"]["no | nå"] == "no"

    seed = load_seed_cache(yaml_file)
    assert seed[canonical_choice_key(("no", "nå"))] == "no"
    invalid = load_invalid_pairs(yaml_file)
    assert ("band", "bånd") in invalid

    profile = load_style_profile(yaml_file, lang="nno")
    assert profile is not None
    assert profile.choices[canonical_choice_key(("boka", "boken"))] == "boka"
    assert ("band", "bånd") in profile.invalid_pairs


def test_resolve_candidate_choice_casing_and_invalid_pairs() -> None:
    invalid = {("band", "bånd"): "polysemous"}
    choice, hit = resolve_candidate_choice(("band", "bånd"), "band", "bånd", invalid)
    assert (choice, hit) == ("band", False)

    choice2, hit2 = resolve_candidate_choice(("Boka", "Boken"), "Boken", "boka", {})
    assert (choice2, hit2) == ("Boka", True)

    choice3, hit3 = resolve_candidate_choice(("vebb-TV", "web-TV"), "web-TV", "vebb-tv", {})
    assert (choice3, hit3) == ("vebb-TV", True)


def test_document_harness_with_style_profile_and_invalid_pairs(tmp_path: Path) -> None:
    yaml_file = tmp_path / "style.yaml"
    yaml_file.write_text(
        "_metadata:\n  language: nob\n  prompt_words: [jenta, hoppa]\n"
        "choices:\n  boka | boken: boka\n"
        "invalid_pairs:\n  band | bånd: homograph\n",
        encoding="utf-8",
    )
    profile = load_style_profile(yaml_file, lang="nob")
    cache = ChoiceCache(tmp_path / "cache.json", model_identifier="test-model")
    harness = DocumentHarness(
        FakeAdapter(),
        cache,
        style_profile=profile,
        preserve_unreviewed=True,
    )
    out = harness.process_record(
        {"text": "Boken var ny. Han så et band."},
        record_index=0,
        default_prompt_words=[],
    )
    # 'Boken' -> 'Boka' from style_profile; 'band' preserved due to invalid_pairs
    assert out["standardised_text"] == "Boka var ny. Han så et band."


def test_greedy_set_cover_selects_minimal_sentences() -> None:
    cand_to_sents = {
        "g1": [0, 1],
        "g2": [1, 2],
        "g3": [1],
    }
    sent_to_cands = {
        0: ["g1"],
        1: ["g1", "g2", "g3"],
        2: ["g2"],
    }
    selected = greedy_set_cover(cand_to_sents, sent_to_cands)
    assert selected == [1]


def test_audit_inconsistencies_and_stats(tmp_path: Path) -> None:
    cache = ChoiceCache(tmp_path / "cache.json", model_identifier="test-model")
    harness = DocumentHarness(FakeAdapter(), cache)
    records = [
        {"text": "Boka lå på bordet."},
        {"text": "Jeg leste boka."},
        {"text": "Jeg leste boken."},
    ]
    issues = find_inconsistencies(records, harness, [], raw_mode=True)
    assert len(issues) == 1
    assert issues[0]["candidate_group"] == ["boka", "boken"]
    assert issues[0]["first_occurrence"]["choice"] == "Boka"
    assert issues[0]["inconsistent_occurrence"]["choice"] == "boken"

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        '{"text": "Boken var ny.", "normalized": "Boka var ny."}\n',
        encoding="utf-8",
    )
    ranked, scanned, changed = extract_changed_alternatives(corpus_file)
    assert scanned == 1
    assert changed == 1
    assert ranked[0][1] == "boka"


def test_export_sealed_cache_and_cli_styles_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sealed = tmp_path / "sealed.yaml"
    decision_stats: dict[str, dict[str, object]] = {}
    tmpl = parse("[Boka|Boken] var ny.")
    rendered = render_cached_template(
        tmpl,
        "Boken var ny.",
        {canonical_choice_key(("Boka", "Boken")): "boka"},
        {},
        decision_stats,
    )
    assert rendered == "Boka var ny."
    export_sealed_cache(
        choices={canonical_choice_key(("Boka", "Boken")): "boka"},
        output_path=sealed,
        metadata={"language": "nob", "sealed_at": "2026-11-09T00:00:00Z"},
        decision_stats=decision_stats,
        invalid_pairs={("band", "bånd"): "homograph"},
    )
    assert sealed.is_file()
    loaded = load_seed_cache(sealed)
    assert loaded[canonical_choice_key(("boka", "boken"))] == "boka"

    rc = cli_main(["styles", "list"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "NbAiLab/normform-bokmaal-redaksjonsnorm" in captured
    assert "NbAiLab/normform-nynorsk-nasjonalbiblioteknorm" in captured


def test_split_sentences_and_forced_choice() -> None:
    spans = split_sentences("Hei! Hvordan går det? Bra.")
    assert [s.text.strip() for s in spans] == ["Hei!", "Hvordan går det?", "Bra."]
    assert forced_choice(("boka", "boken"), ["Boka"]) == "boka"


def test_grammatical_and_stem_family_categorization() -> None:
    c_noun = classify_candidate_group(("boka", "boken"), lang="nob")
    assert c_noun.category_id == "NOUN_FEM_DEF_SG"
    assert c_noun.tag == "NOUN.Fem.Sing.Def"

    c_verb = classify_candidate_group(("kasta", "kastet"), lang="nob")
    assert c_verb.category_id == "VERB_PAST_PART"
    assert c_verb.tag == "VERB.Past/PerfPart"

    c_nno_inf = classify_candidate_group(("bruka", "bruke"), lang="nno")
    assert c_nno_inf.category_id == "VERB_INF"
    assert c_nno_inf.tag == "VERB.Inf"

    c_stem = classify_candidate_group(("sjukehuset", "sykehuset"), lang="nob")
    assert c_stem.category_id == "LEXICAL_STEM"
    assert c_stem.stem_family == ("sjuk", "syk")
    assert c_stem.tag == "STEM:sjuk/syk"

    c_combined = classify_candidate_group(
        ("framtida", "framtiden", "fremtida", "fremtiden"), lang="nob"
    )
    assert c_combined.category_id == "LEXICAL_STEM"
    assert c_combined.stem_family == ("fram", "frem")
    assert c_combined.tag == "STEM:fram/frem + NOUN.Fem.Sing.Def"

    sections = organize_choices_by_category(
        [
            {
                "cands": ("sjukehuset", "sykehuset"),
                "disp": "sjukehuset | sykehuset",
                "chosen": "sjukehuset",
                "seen": 100,
                "changed": 80,
                "stats_comment": "seen: 100, changed: 80",
            },
            {
                "cands": ("sjuk", "syk"),
                "disp": "sjuk | syk",
                "chosen": "syk",
                "seen": 50,
                "changed": 10,
                "stats_comment": "seen: 50, changed: 10",
            },
            {
                "cands": ("boka", "boken"),
                "disp": "boka | boken",
                "chosen": "boka",
                "seen": 200,
                "changed": 150,
                "stats_comment": "seen: 200, changed: 150",
            },
        ],
        lang="nob",
    )
    assert [s["category_id"] for s in sections] == ["NOUN_FEM_DEF_SG", "LEXICAL_STEM"]
    # Simplex root 'sjuk | syk' is listed first inside its stem family block
    assert [r["disp"] for r in sections[1]["rows"]] == [
        "sjuk | syk",
        "sjukehuset | sykehuset",
    ]


def test_experimental_review_only_notices(capsys: pytest.CaptureFixture[str]) -> None:
    import normform
    from normform import Standardizer
    from normform.cli import KNOWN_COMMANDS, build_parser

    parser = build_parser()
    top_help = parser.format_help()
    for phrase in ("EXPERIMENTAL", "review and feedback", "NOT use", "LLMs"):
        assert phrase in top_help

    for cmd in sorted(KNOWN_COMMANDS):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([cmd, "--help"])
        assert exc_info.value.code == 0
        sub_help = capsys.readouterr().out
        assert "EXPERIMENTAL & REVIEW-ONLY" in sub_help
        assert "LLMs" in sub_help

    for doc in (normform.__doc__ or "", Standardizer.__doc__ or ""):
        assert "experimental" in doc.lower()
        assert "not" in doc.lower()
        assert "llm" in doc.lower()


def test_cli_normliste_flag_aliases() -> None:
    from normform.cli import build_parser

    parser = build_parser()
    a1 = parser.parse_args(
        ["batch", "-i", "in.jsonl", "--normliste-output", "out.yaml", "--seed-normliste", "seed.yaml"]
    )
    a2 = parser.parse_args(
        ["batch", "-i", "in.jsonl", "--sealed-cache-output", "out.yaml", "--seed-cache", "seed.yaml"]
    )
    assert a1.sealed_cache_output == Path("out.yaml")
    assert a2.sealed_cache_output == Path("out.yaml")
    assert a1.seed_cache == Path("seed.yaml")
    assert a2.seed_cache == Path("seed.yaml")



