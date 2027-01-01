"""Tunable parameters for the NegNLI-BR v2 construction pipeline.

Every threshold the pipeline depends on lives here, so a run is fully described
by one `BuildConfig` instance. The notebook prints it into the dataset card.
"""

from __future__ import annotations

from attrs import define, field
from pathlib import Path

from .stats import sample_size_for_proportion


@define(frozen=True)
class BuildConfig:
    """Configuration for one end-to-end build."""

    random_seed: int = 56

    # --- (A) single predication -------------------------------------------------
    require_overt_subject: bool = True
    """Require an explicit nsubj/nsubj:pass.

    Portuguese is a null-subject language, so this rejects a large and
    linguistically ordinary class of premises. Keeping it True makes negation
    placement trivially unambiguous; setting it False roughly widens coverage at
    the cost of needing a placement rule for verb-initial clauses. Whichever you
    choose, `reporting.selectivity_table` will show what it cost.
    """

    # --- (D) hypothesis dependence --------------------------------------
    require_predicate_anchoring: bool = True
    """Reject items whose hypothesis does not depend on the negated predicate."""

    nli_screen_enabled: bool = False
    """Run a model-based screen on (negated premise, hypothesis).

    Off by default because it pulls a model; turn it on for a release build.
    """

    nli_model_name: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    nli_minimum_confidence: float = 0.70

    # --- Pairing ----------------------------------------------------------------
    max_filler_hypothesis_overlap: float = 0.30
    max_filler_premise_overlap: float = 0.50
    pairing_candidate_pool: int = 400
    """How many randomly drawn candidates to try before giving up on an item."""

    # --- Serialisation ----------------------------------------------------------
    clause_connector: str = " , e "
    sentence_terminator: str = " ."

    # --- Validation -------------------------------------------------------------
    validation_half_width: float = 0.05
    """Half-width of the interval we intend to quote on label accuracy."""

    validation_confidence: float = 0.95

    validation_expected_accuracy: float = 0.90
    """Accuracy anticipated for the derived labels.

    The sample size is smallest at 0.5 (worst case) and shrinks as this moves
    towards 1. Assuming 0.90 buys a much smaller sample than the worst case, but
    makes the quoted interval conditional on the assumption — so state it in the
    paper, and re-derive if the observed accuracy comes in far below it.
    """

    validation_sample_size_override: int | None = None
    """Set to bypass the derivation, e.g. in tests."""

    reject_sample_size: int = 200
    """Rejected instances annotated to estimate filter recall."""

    reject_sample_minimum_per_reason: int = 5

    @property
    def validation_sample_size(self) -> int:
        """Items per premise variant, derived from the target interval."""
        if self.validation_sample_size_override is not None:
            return self.validation_sample_size_override

        return sample_size_for_proportion(
            half_width=self.validation_half_width,
            confidence=self.validation_confidence,
            expected_proportion=self.validation_expected_accuracy,
        )

    # --- Paths ------------------------------------------------------------------
    cache_directory: Path = field(factory=lambda: Path("negnli_cache"))
    output_directory: Path = field(factory=lambda: Path("build"))

    # --- Reproducibility --------------------------------------------------------
    stanza_language: str = "pt"
    stanza_processors: str = "tokenize,mwt,pos,lemma,depparse"
    stanza_package: str | None = None
    """Pin an explicit treebank package (e.g. "bosque") for reproducible parses."""
