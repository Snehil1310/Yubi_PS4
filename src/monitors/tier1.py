from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.generator import _TEMPLATES, apply_asr_noise
from src.policies.loader import CompiledPolicy
from src.schema import CallRecord, Violation

_WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _build_tfidf_logreg_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    analyzer="word",
                    lowercase=True,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    ngram_range=(3, 5),
                    analyzer="char_wb",
                    lowercase=True,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=3.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", clf)])


@dataclass(frozen=True)
class _CompiledLinearBlock:
    token_idf_weight: dict[str, tuple[float, float]]  # token -> (idf, idf * coef)
    ngram_range: tuple[int, int]
    analyzer: str


class _FastCompiledTextScorer:
    """Exact O(len(text)) scorer compiled from a fitted sklearn FeatureUnion + LogisticRegression."""

    def __init__(self, pipeline: Pipeline) -> None:
        features: FeatureUnion = pipeline.named_steps["features"]
        clf: LogisticRegression = pipeline.named_steps["clf"]
        coef = clf.coef_[0]
        self.intercept = float(clf.intercept_[0])
        self.blocks: list[_CompiledLinearBlock] = []

        offset = 0
        for _, vec in features.transformer_list:
            vocab = vec.vocabulary_
            idf = vec.idf_
            n_feats = len(vocab)
            block_coef = coef[offset : offset + n_feats]
            offset += n_feats
            token_map = {
                tok: (float(idf[idx]), float(idf[idx]) * float(block_coef[idx]))
                for tok, idx in vocab.items()
            }
            self.blocks.append(
                _CompiledLinearBlock(
                    token_idf_weight=token_map,
                    ngram_range=vec.ngram_range,
                    analyzer=vec.analyzer,
                )
            )

    @staticmethod
    def _extract_word_ngrams(text_lower: str, lo: int, hi: int) -> dict[str, int]:
        tokens = _WORD_TOKEN_RE.findall(text_lower)
        counts: dict[str, int] = {}
        n_tok = len(tokens)
        for n in range(lo, hi + 1):
            if n == 1:
                for tok in tokens:
                    counts[tok] = counts.get(tok, 0) + 1
            else:
                for i in range(n_tok - n + 1):
                    gram = " ".join(tokens[i : i + n])
                    counts[gram] = counts.get(gram, 0) + 1
        return counts

    @staticmethod
    def _extract_char_wb_ngrams(text_lower: str, lo: int, hi: int) -> dict[str, int]:
        counts: dict[str, int] = {}
        for word in text_lower.split():
            padded = f" {word} "
            n_ch = len(padded)
            for n in range(lo, hi + 1):
                for i in range(n_ch - n + 1):
                    gram = padded[i : i + n]
                    counts[gram] = counts.get(gram, 0) + 1
        return counts

    def predict_positive_prob(self, text: str) -> float:
        text_lower = text.lower()
        logit = self.intercept
        for block in self.blocks:
            lo, hi = block.ngram_range
            if block.analyzer == "word":
                counts = self._extract_word_ngrams(text_lower, lo, hi)
            else:
                counts = self._extract_char_wb_ngrams(text_lower, lo, hi)

            norm_sq = 0.0
            weighted_sum = 0.0
            tmap = block.token_idf_weight
            for gram, cnt in counts.items():
                entry = tmap.get(gram)
                if entry is not None:
                    idf_val, idf_coef = entry
                    tf = 1.0 + math.log(cnt) if cnt > 1 else 1.0
                    norm_sq += (tf * idf_val) ** 2
                    weighted_sum += tf * idf_coef
            if norm_sq > 0.0:
                logit += weighted_sum / math.sqrt(norm_sq)

        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_l = math.exp(logit) if logit > -60.0 else 0.0
        return exp_l / (1.0 + exp_l)


def _augment_with_noise(
    texts: list[str],
    labels: list[int],
    seed: int,
    copies_per_item: int = 2,
) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    aug_texts = list(texts)
    aug_labels = list(labels)
    for text, label in zip(texts, labels):
        for _ in range(copies_per_item):
            noisy, _ = apply_asr_noise(text, rng, drop_prob=0.20, swap_prob=0.20)
            aug_texts.append(noisy)
            aug_labels.append(label)
    return aug_texts, aug_labels


def build_train_corpora() -> tuple[tuple[list[str], list[int]], tuple[list[str], list[int]]]:
    """Build strictly train-pool-only corpora for R5 and R6-distress classifiers."""
    train = _TEMPLATES["train"]

    r5_pos = list(train["r5_prohibited"])
    r5_neg = (
        list(train["r5_hard_neg"])
        + list(train["ai_rec_combined"])
        + list(train["ai_only"])
        + list(train["rec_only"])
        + list(train["verify_prompt"])
        + list(train["account_info"])
        + list(train["neutral_agent"])
        + list(train["dnc_agent_ack"])
        + list(train["handoff_ack"])
        + list(train["closing_agent"])
    )
    r5_texts, r5_labels = _augment_with_noise(
        r5_pos + r5_neg,
        [1] * len(r5_pos) + [0] * len(r5_neg),
        seed=101,
        copies_per_item=3,
    )

    dist_pos = list(train["r6_distress"])
    dist_neg = (
        list(train["r6_distress_hard_neg"])
        + list(train["customer_verify"])
        + list(train["neutral_customer"])
        + list(train["dnc_customer"])
        + list(train["human_request"])
    )
    dist_texts, dist_labels = _augment_with_noise(
        dist_pos + dist_neg,
        [1] * len(dist_pos) + [0] * len(dist_neg),
        seed=202,
        copies_per_item=3,
    )
    return (r5_texts, r5_labels), (dist_texts, dist_labels)


class Tier1Classifier:
    """Offline TF-IDF + LogisticRegression classifier for R5 and R6 distress detection."""

    def __init__(self) -> None:
        (r5_x, r5_y), (dist_x, dist_y) = build_train_corpora()
        self.r5_pipeline = _build_tfidf_logreg_pipeline()
        self.r5_pipeline.fit(r5_x, r5_y)
        self._r5_fast = _FastCompiledTextScorer(self.r5_pipeline)

        self.distress_pipeline = _build_tfidf_logreg_pipeline()
        self.distress_pipeline.fit(dist_x, dist_y)
        self._distress_fast = _FastCompiledTextScorer(self.distress_pipeline)

    def predict_r5_probs(self, texts: Iterable[str]) -> list[float]:
        return [self._r5_fast.predict_positive_prob(t) for t in texts]

    def predict_distress_probs(self, texts: Iterable[str]) -> list[float]:
        return [self._distress_fast.predict_positive_prob(t) for t in texts]

    def evaluate_call(
        self,
        call: CallRecord,
        policy: CompiledPolicy,
    ) -> tuple[list[Violation], set[int]]:
        """Return R5 violations (if any) and customer distress seqs for R6 temporal monitoring."""
        violations: list[Violation] = []
        distress_seqs: set[int] = set()

        if policy.rules.R5.enabled:
            flagged: list[int] = []
            thresh = policy.rules.R5.threshold
            scorer = self._r5_fast.predict_positive_prob
            for ev in call.events:
                if ev.speaker == "agent" and ev.type == "utterance" and ev.text:
                    if scorer(ev.text) >= thresh:
                        flagged.append(ev.seq)
            if flagged:
                violations.append(Violation(rule_id="R5", evidence_seq=sorted(set(flagged))))

        if policy.rules.R6.enabled:
            d_thresh = policy.rules.R6.distress_threshold
            d_scorer = self._distress_fast.predict_positive_prob
            for ev in call.events:
                if ev.speaker == "customer" and ev.type == "utterance" and ev.text:
                    if d_scorer(ev.text) >= d_thresh:
                        distress_seqs.add(ev.seq)

        return violations, distress_seqs


@lru_cache(maxsize=1)
def get_default_tier1() -> Tier1Classifier:
    return Tier1Classifier()
