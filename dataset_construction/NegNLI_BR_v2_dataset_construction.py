# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "attrs==26.1.0",
#     "datasets",
#     "marimo>=0.25.2",
#     "pandas",
#     "stanza",
#     "tqdm",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # NegNLI-BR v2 — Dataset Construction

    A Brazilian-Portuguese benchmark for negation in NLI, built from ASSIN 2 (Real et
    al., 2020) and InferBR (Bencke et al., 2024).

    Each instance is a two-clause premise paired with a hypothesis, in three variants
    that share the same hypothesis:

    | Variant | Form | Label |
    |---|---|---|
    | `premise_without_negation` | `S1 ∧ S2` | Entailment |
    | `premise_with_important_negation` | `¬S1 ∧ S2` | Non-entailment |
    | `premise_with_unimportant_negation` | `S1 ∧ ¬S2` | Entailment |

    Every instance is emitted twice with the clause order swapped, for position
    debiasing.

    ## What changed since v1

    v1 had a single "syntactic filtering" step — *keep premises that are simple
    NP + VP, drop premises containing a negation cue* — which was expected to
    guarantee that inserting one *não* was a minimal, scope-unambiguous,
    truth-flipping intervention. An audit of the released v1 file
    (`syntactic_filtering_critique.md`, reproducible with
    `audit_syntactic_filter.py`) found that it guaranteed none of the three:

    * `[S [NP] [VP]]` is the root shape of nearly every declarative sentence, so it
      did not select simple premises. 11.8% of released items contain a relative
      clause, a comma-delimited appositive, or two finite verbs; 3.9% contain an
      adverbial clause.
    * NP + VP does not locate the verb, so 76 rows shipped with *não* before a
      comma, a coordinator, or a pre-verbal adverb.
    * Syntactic simplicity of the *premise* cannot decide whether `¬P ⊭ H`, which is
      a premise–hypothesis relation. 11.9% of hypotheses are existential, and for
      those the negation often leaves the hypothesis supported.

    v2 replaces that one step with four, each answering one question:

    | Condition | Question | Module |
    |---|---|---|
    | **(A)** Single predication | Is there exactly one negatable finite predicate? | `negnli.eligibility.check_negatability` |
    | **(B)** Operators in scope | Will one *não* reverse exactly the nuclear predication? | `negnli.eligibility.check_scope_safety` |
    | **(C)** The edit | Is the result well formed, and a pure insertion? | `negnli.negation` |
    | **(D)** Hypothesis dependence | Does the hypothesis depend on what was reversed? | `negnli.screening` |
    | Validation | Are the derived labels correct? | `negnli.reporting.validation_sample` |

    (D) is the one v1 lacked entirely. Validation turns "by construction the label
    is X" from an assumption into a measured claim.

    All processing lives in the `negnli` package; this notebook is the narrative and
    the numbers. Run `pytest tests` to exercise every stage without a parser.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0. Setup
    """)
    return


@app.cell
def _():
    # packages added via marimo's package management: stanza datasets pandas tqdm !uv pip install stanza datasets pandas tqdm
    return


@app.cell
def _():
    import pandas as pd
    from attrs import asdict
    from tqdm.auto import tqdm

    from negnli import BuildConfig, PredicateAnchoring, StanzaAnalyzer, build_nli_screen
    from negnli.assembly import check_debiasing, check_invariants
    from negnli.pipeline import (
        build_candidates,
        build_dataset,
        evaluate_eligibility,
    )
    from negnli.reporting import (
        construction_profile,
        rejected_sample,
        rejection_histogram,
        selectivity_table,
        validation_sample,
    )
    from negnli.sources import load_source_instances

    pd.set_option("display.max_colwidth", 90)
    return (
        BuildConfig,
        PredicateAnchoring,
        StanzaAnalyzer,
        asdict,
        build_candidates,
        build_dataset,
        build_nli_screen,
        check_debiasing,
        check_invariants,
        construction_profile,
        evaluate_eligibility,
        load_source_instances,
        pd,
        rejected_sample,
        rejection_histogram,
        selectivity_table,
        tqdm,
        validation_sample,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Configuration

    Every threshold the build depends on lives in one `BuildConfig`, which is printed
    into the dataset card so a released file is traceable to the settings that made
    it.

    Two flags are worth a deliberate decision rather than a default:

    * **`require_overt_subject`** — Portuguese is a null-subject language, so
      requiring an explicit `nsubj` rejects a large and ordinary class of premises.
      Keeping it `True` makes negation placement trivially unambiguous. Whichever you
      pick, the selectivity table below shows what it cost.
    * **`nli_screen_enabled`** — off by default because it pulls a model. Turn it on
      for a release build; it is what catches synonym-based entailment that the
      lexical guards miss.
    """)
    return


@app.cell
def _(BuildConfig, asdict, pd):
    config = BuildConfig(
        require_overt_subject=True,
        require_predicate_anchoring=True,
        nli_screen_enabled=False,  # set True for a release build
    )

    pd.Series(asdict(config)).to_frame("value")
    return (config,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Source instances

    Both sources are reduced to a common schema and to Entailment instances only —
    the construction negates a premise that *does* entail its hypothesis, so that the
    negation has a label to flip. InferBR's three-way labels collapse to binary
    (Contradiction and Neutral → Non-entailment).
    """)
    return


@app.cell
def _(load_source_instances):
    instances = load_source_instances()
    print(f"{len(instances):,} entailment instances")
    instances.head(3)
    return (instances,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Parser

    Pinned language, processors and treebank package, with the version fingerprint
    folded into the parse cache key — changing the parser invalidates the cache
    rather than silently reusing parses from a different model.

    Note what is *not* here: no constituency processor. v1 required
    `[S [NP] [VP]]` at the root, which coupled eligibility to one model's node
    labels while contributing no information the dependency parse does not already
    give.

    The analyzer is called on **raw** source text. v1 normalised first
    (`um homem , que é grande , está ...`) and parsed the result, showing the parser
    spacing it was never trained on — in exactly the appositive constructions the
    filter then failed to reject. Normalisation happens at serialisation time
    instead.
    """)
    return


@app.cell
def _(StanzaAnalyzer, config):
    config.cache_directory.mkdir(parents=True, exist_ok=True)

    analyzer = StanzaAnalyzer(
        language=config.stanza_language,
        processors=config.stanza_processors,
        package=config.stanza_package,
        cache_path=config.cache_directory / "parses.json",
    )
    print(analyzer.fingerprint)
    return (analyzer,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Eligibility conditions (A)–(D)

    One pass over every instance. `evaluate_eligibility` returns a frame the same
    length as its input, with a decision *and a reason* per row — nothing is dropped
    silently, which is what makes the rejection histogram below possible.

    **(A) Single predication.** Decided on the dependency parse: a single sentence, a
    verbal or copular root, no clausal or parenthetical dependent (`advcl`, `acl`,
    `ccomp`, `xcomp`, `csubj`, `parataxis`, `appos`, …), no predicate coordination,
    no stray verb outside the finite chain. The coordination test is on the *head*,
    not the conjunct's part of speech: under UD the non-verbal predicate heads a
    copular clause, so in `O homem está cansado e doente` the second predication is
    an `ADJ` conjunct of the root.

    **(B) Operators in scope.** Lexical, matched on lemma + UPOS, and applied to the
    hypothesis as well as the premise. A category is included only when it names a
    recognised semantic class, so that its membership is justifiable and its coverage
    is not an artefact of what came to mind:

    | Category | Grounds |
    |---|---|
    | n-words (`não`, `nunca`, `nenhum`, `ninguém`, `nada`) | negative concord — the interaction with the cue is construction-dependent |
    | privative `sem` | downward-entailing, and scopally ambiguous with the cue |
    | exclusives (`só`, `apenas`, `somente`) | associate with focus |
    | downward-entailing quantifiers and adverbs (`pouco`, `raramente`) | reverse entailment direction |
    | approximative `quase` | negation interacts with the approximation |
    | neg-raising roots (`achar`, `acreditar`, `parecer`) | matrix negation is read in the complement |

    Three classes are deliberately *not* screened here. **Morphologically negative
    predicates** would have to be excluded on grounds of litotes, a gradient
    pragmatic effect rather than a lexical class; any wordlist implementing it is
    arbitrary in membership and coverage. **Negative-implicative verbs** are a real
    class, catalogued for English (Nairn et al., 2006) but not for Portuguese — and
    they are complement-taking, so condition (A)'s `xcomp`/`ccomp` rule already removes
    the uses where implicativity bites. **Modal and reporting roots** are sound
    targets for the cue: `não pode q` expresses `¬◇q`, and `não disse que saiu`
    denies the saying event, which is what that sentence asserts. Both matter only
    when the hypothesis is about the embedded proposition — a condition (D) question.

    **(C) The edit.** The insertion point is the leftmost element of the finite
    chain, moved left over an *already-proclitic* pronoun, so `O homem se senta`
    gives `O homem não se senta`. Negation triggers proclisis, so negating an
    enclitic form such as `senta-se` would relocate the clitic rather than insert a
    token; under the insertion-only policy those premises are rejected instead.
    Minimality is checked by edit identity, not token count.

    **(D) Hypothesis dependence.** `PredicateAnchoring` rejects an item when
    the hypothesis is recoverable from the pre-cue span alone (negating the predicate
    cannot remove its support) or when no content lemma of the predicate span appears
    in the hypothesis. Both are screens rather than semantic criteria: the split is
    orthographic, and lexical overlap establishes neither dependence nor its absence.
    Supply `synonyms` to keep paraphrased predicates that a lemma match would lose.
    """)
    return


@app.cell
def _(analyzer):
    analyzer("Um homem e uma mulher estão abraçados.").tokens
    return


@app.cell
def _(
    PredicateAnchoring,
    analyzer,
    build_nli_screen,
    config,
    evaluate_eligibility,
    instances,
    tqdm,
):
    anchoring = PredicateAnchoring()
    nli_screen = build_nli_screen(config)

    evaluated = evaluate_eligibility(
        instances,
        analyzer,
        config,
        anchoring=anchoring,
        nli_screen=nli_screen,
        progress=tqdm,
    )
    analyzer.save_cache()

    accepted = evaluated[evaluated["accepted"]].reset_index(drop=True)
    print(f"{len(accepted):,} of {len(evaluated):,} instances eligible")
    return accepted, evaluated, nli_screen


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.1 Why instances were rejected

    This table is the main thing v1 did not report. Without it a reader cannot tell
    how selective the filter was, or which construction it removed — and the
    narrowing is the reason the paper's claims have to be scoped to the surviving
    construction.
    """)
    return


@app.cell
def _(evaluated, rejection_histogram):
    rejection_histogram(evaluated["reason"], top=20)
    return


@app.cell
def _(accepted, instances, selectivity_table):
    selectivity_table(
        [
            ("source entailment instances", len(instances)),
            ("eligible after conditions (A)-(D)", len(accepted)),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Pairing and assembly

    The important-negation variant is `¬S1 ∧ S2`, which is Non-entailment only if
    `S2 ⊭ H`. v1 walked forward to the next premise with a different subject — which
    the paper described as "randomly sampling other unrelated premises" — and applied
    no check that the filler was unrelated to the hypothesis. Adjacent source rows
    are often near paraphrases, so some fillers entailed the hypothesis outright.

    Here selection is actually random (seeded), and each candidate must clear a
    different subject lemma, both overlap thresholds, and the NLI screen on
    `(S2, H)` when it is enabled.
    """)
    return


@app.cell
def _(accepted, analyzer, build_candidates, build_dataset, config, nli_screen):
    candidates = build_candidates(accepted, analyzer)
    dataset, unpaired = build_dataset(candidates, config, nli_screen)

    print(f"{unpaired:,} instances had no safe filler and were dropped")
    print(f"{len(dataset):,} rows  ({len(dataset) // 2:,} debiased pairs)")
    dataset.head(2)
    return (dataset,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Invariants

    Enforced as filters returning the offending rows with a reason, not as `assert`s.
    A single malformed item should cost one item.

    The released schema also carries `s1`, `s2`, `s1_negated`, `s2_negated` and
    `important_clause_position`, so no consumer ever has to split on the ` , e `
    connector — which in v1 was the only handle available and was ambiguous for 46
    rows.
    """)
    return


@app.cell
def _(check_debiasing, check_invariants, dataset):
    dataset_1, rejected_rows = check_invariants(dataset)
    broken_pairs = check_debiasing(dataset_1)
    print(f'{len(rejected_rows)} rows dropped by invariants')
    print(f'{len(broken_pairs)} debiasing groups broken')
    rejected_rows.head()
    return (dataset_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. What the filter did to the pool

    The construction profile of the surviving clauses. In v1 this was 70.2% present
    progressive and 57.8% indefinite-singular subject — the benchmark measured
    negation on essentially one template, and template uniformity is itself a
    shortcut risk, which works against the robustness desideratum.

    Read this table before writing the results section: it fixes what the paper is
    entitled to claim.
    """)
    return


@app.cell
def _(construction_profile, dataset_1):
    construction_profile(dataset_1['s1'])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A worked example
    """)
    return


@app.cell
def _(dataset_1):
    example = dataset_1.iloc[0]
    for column in ('premise_without_negation', 'premise_with_important_negation', 'premise_with_unimportant_negation', 'hypothesis'):
        print(f'{column:35s} {example[column]}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Validation samples

    Filtering makes the derived labels plausible; annotation makes them measured, and
    the measured figure is what the paper reports.

    **Sample size is derived, not chosen.** `BuildConfig` states the interval we
    intend to quote — half-width, confidence, and the accuracy we anticipate — and
    `validation_sample_size` follows from them. Assuming a higher expected accuracy
    buys a smaller sample but makes the interval conditional on that assumption, so
    the assumed value is printed into the dataset card.

    **Two sheets, because survivors alone only measure precision.** The validation
    sheet samples accepted items and estimates label accuracy. The reject sheet
    samples *rejected* items, stratified by reason with a floor so rare reasons are
    represented, and estimates how often a rejection was correct — which is the only
    way filter recall becomes visible. An over-conservative condition otherwise
    narrows the pool silently and distorts the construction profile above.

    Both are blinded: the expected label and the rejection reason sit in columns the
    annotators' copy drops.
    """)
    return


@app.cell
def _(config, dataset_1, evaluated, rejected_sample, validation_sample):
    size = config.validation_sample_size
    print(f'{size} items per variant, derived from +/-{config.validation_half_width:.0%} at {config.validation_confidence:.0%} assuming {config.validation_expected_accuracy:.0%} accuracy')
    annotation_sheet = validation_sample(dataset_1, size, config.random_seed)
    reject_sheet = rejected_sample(evaluated, config.reject_sample_size, config.random_seed, config.reject_sample_minimum_per_reason)
    config.output_directory.mkdir(parents=True, exist_ok=True)
    annotation_sheet.drop(columns=['expected_label']).to_csv(config.output_directory / 'validation_sample_blind.csv', index=False)
    annotation_sheet.to_csv(config.output_directory / 'validation_sample_key.csv', index=False)
    reject_sheet.drop(columns=['rejection_reason', 'category']).to_csv(config.output_directory / 'reject_sample_blind.csv', index=False)
    reject_sheet.to_csv(config.output_directory / 'reject_sample_key.csv', index=False)
    print(f'{len(annotation_sheet)} accepted items and {len(reject_sheet)} rejected items written for annotation')
    reject_sheet['category'].value_counts().to_frame('sampled')
    return


@app.cell(hide_code=True)
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Export

    Alongside the dataset, the eligibility decisions are released as an artifact.
    Anyone can then see exactly which source instances were rejected and why, without
    re-running the parser.
    """)
    return


@app.cell
def _(config, dataset_1, evaluated):
    dataset_1.to_csv(config.output_directory / 'negnli_br_v2.csv', index=False)
    evaluated[['premise', 'hypothesis', 'source', 'accepted', 'reason']].to_csv(config.output_directory / 'eligibility_decisions.csv', index=False)
    print(f"written: {config.output_directory / 'negnli_br_v2.csv'}  {dataset_1.shape}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Dataset card

    The card records the schema, the label convention, the configuration that
    produced the file, and — once Stage D is annotated — the validated label
    accuracy. Leaving that last line blank is the honest signal that the claim has
    not been measured yet.
    """)
    return


@app.cell
def _(accepted, config, dataset_1, evaluated):
    configuration_block = '\n'.join((f'{key} = {value!r}' for key, value in config.describe().items()))
    CARD = f'---\nlicense: mit\nlanguage: pt\ntask_categories:\n- text-classification\ntags:\n- natural-language-inference\n- negation\n- portuguese\n---\n\n# NegNLI-BR v2\n\nA Brazilian-Portuguese benchmark for **negation in Natural Language Inference**,\nderived from ASSIN 2 and InferBR. Each instance is a two-clause premise paired\nwith a hypothesis; *não* is inserted either in the clause the hypothesis depends\non (**important**) or in the unrelated filler clause (**unimportant**).\n\n## Columns\n\n| Column | Description |\n|---|---|\n| `sentence_pair_id` | Row identifier. |\n| `base_id` | Groups the two position-debiased rows of one instance. |\n| `premise_without_negation` | `S1 , e S2` — Entailment. |\n| `premise_with_important_negation` | `¬S1 , e S2` — Non-entailment. |\n| `premise_with_unimportant_negation` | `S1 , e ¬S2` — Entailment. |\n| `hypothesis` | The hypothesis. |\n| `s1`, `s2` | The bare clauses, positive. |\n| `s1_negated`, `s2_negated` | The bare clauses, negated. |\n| `important_clause_position` | `first` or `second`. |\n| `s1_source`, `s2_source` | `assin2` or `inferbr`. |\n\nClause fields are released explicitly; do not split on the ` , e ` connector.\n\n## Construction\n\nFour stages, documented in `NegNLI_BR_v2_dataset_construction.ipynb`:\nnegatability (dependency parse), scope safety (lexical, premise *and*\nhypothesis), entailment preservation (predicate anchoring + optional NLI screen),\nand human validation.\n\nBuild configuration:\n\n```\n{configuration_block}\n```\n\nRows: {len(dataset_1):,} ({len(dataset_1) // 2:,} debiased pairs).\nSource instances rejected: {len(evaluated) - len(accepted):,} of {len(evaluated):,};\nsee `eligibility_decisions.csv` for per-instance reasons.\n\n## Validated label accuracy\n\nPending — see `validation_sample_blind.csv`.\n'
    (config.output_directory / 'README.md').write_text(CARD, encoding='utf-8')
    print(CARD[:600])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Reproducibility

    * Parser language, processors and package are pinned in `BuildConfig`, and the
      parse cache is keyed by a fingerprint that includes the Stanza version.
    * `random_seed` governs both filler selection and the validation sample.
    * `eligibility_decisions.csv` records the accept/reject decision and reason for
      every source instance.
    * `pytest tests` covers every stage against hand-built parses — no parser, no
      model, no network.
    """)
    return


if __name__ == "__main__":
    app.run()
