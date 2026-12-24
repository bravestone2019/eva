"""Approximate sentence-level consistency checks using a pretrained NLI model."""

import re
from threading import Lock

import torch

from app.config import NLI_MODEL_NAME, NLI_SIGNAL_THRESHOLD


MAX_CLAIMS = 12
MAX_EVIDENCE = 8
MAX_EVIDENCE_PER_CLAIM = 3
MAX_HISTORY_MESSAGES = 6


class NLIEngine:
    """Compare reply claims with retrieved passages and recent conversation.

    Evidence is always the premise (first input); an EVA reply sentence is the
    hypothesis (second input). These are review signals, not factual proof.
    """

    def __init__(self):
        self._lock = Lock()
        self._tokenizer = None
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return
        with self._lock:
            if self._model is None:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
                model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
                self._tokenizer = tokenizer
                self._model = model.to("cpu").eval()

    @staticmethod
    def _sentences(text):
        # Code is not natural-language evidence and should not be scored as
        # prose. Keep the verifier focused on the surrounding explanation.
        text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        return [
            sentence.strip(" \t\r\n-*•")
            for sentence in sentences
            if len(sentence.strip(" \t\r\n-*•")) >= 12
        ][:MAX_CLAIMS]

    @staticmethod
    def _evidence(retrieved, history):
        entries = []
        for document in retrieved or []:
            text = str(document.get("text", "")).strip()
            if text:
                metadata = document.get("metadata") or {}
                entries.append({
                    "text": text,
                    "source": str(metadata.get("source", "retrieved document")),
                    "kind": "document",
                })

        prior = []
        for exchange in (history or [])[-MAX_HISTORY_MESSAGES:]:
            if not isinstance(exchange, dict):
                continue
            for role, label in (("user", "earlier user message"), ("assistant", "earlier EVA reply")):
                text = str(exchange.get(role, "")).strip()
                if text:
                    prior.append({"text": text, "source": label, "kind": "history"})

        # Keep recent context available while bounding CPU work. Retrieved
        # chunks come first because they are the grounding evidence for RAG.
        return (entries[:MAX_EVIDENCE] + prior[-MAX_HISTORY_MESSAGES:])[:MAX_EVIDENCE]

    @staticmethod
    def _select_evidence(claim, evidence):
        terms = set(re.findall(r"[a-z0-9]+", claim.lower()))
        if not terms:
            return evidence[:MAX_EVIDENCE_PER_CLAIM]

        ranked = []
        for index, item in enumerate(evidence):
            item_terms = set(re.findall(r"[a-z0-9]+", item["text"].lower()))
            overlap = len(terms & item_terms) / max(1, len(terms))
            # Favor useful lexical matches but keep a couple of top-ranked
            # retrieved chunks as fallback for paraphrases with little overlap.
            priority = overlap + (0.08 if item["kind"] == "document" and index < 3 else 0)
            ranked.append((priority, index, item))
        ranked.sort(key=lambda row: (-row[0], row[1]))
        selected = [item for _, _, item in ranked[:MAX_EVIDENCE_PER_CLAIM]]
        return selected

    def _predict_pairs(self, pairs):
        self._load_model()
        premises = [premise for premise, _ in pairs]
        hypotheses = [hypothesis for _, hypothesis in pairs]
        inputs = self._tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self._model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

        id_to_label = self._model.config.id2label
        labels = {
            str(label).lower(): int(index)
            for index, label in id_to_label.items()
        }
        return [
            {
                label: float(scores[index])
                for label, index in labels.items()
                if label in {"contradiction", "entailment", "neutral"}
                and index < len(scores)
            }
            for scores in probabilities
        ]

    def check(self, response, retrieved=None, history=None):
        """Return cautious NLI indicators for the generated response."""
        claims = self._sentences(response or "")
        evidence = self._evidence(retrieved, history)
        if not claims or not evidence:
            return {
                "status": "not_checked",
                "verdict": "not_checked",
                "message": "No suitable response sentences or evidence were available for an NLI check.",
                "claims_checked": 0,
                "supported_claims": 0,
                "support_ratio": None,
                "verdict_counts": {"entailment": 0, "contradiction": 0, "neutral": 0},
                "contradictions": [],
                "unsupported_claims": [],
            }

        try:
            pairs = []
            pair_map = []
            for claim_index, claim in enumerate(claims):
                for item in self._select_evidence(claim, evidence):
                    pairs.append((item["text"], claim))
                    pair_map.append((claim_index, item))
            predictions = self._predict_pairs(pairs)
        except Exception as error:
            # A model download or inference failure must not prevent EVA from
            # returning its normal answer.
            return {
                "status": "unavailable",
                "verdict": "unavailable",
                "message": f"NLI check could not run: {type(error).__name__}.",
                "claims_checked": 0,
                "supported_claims": 0,
                "support_ratio": None,
                "verdict_counts": {"entailment": 0, "contradiction": 0, "neutral": 0},
                "contradictions": [],
                "unsupported_claims": [],
            }

        by_claim = [[] for _ in claims]
        for (claim_index, item), scores in zip(pair_map, predictions):
            by_claim[claim_index].append({"evidence": item, "scores": scores})

        supported = 0
        contradictions = []
        unsupported_claims = []
        claim_details = []
        verdict_counts = {"entailment": 0, "contradiction": 0, "neutral": 0}
        for claim, comparisons in zip(claims, by_claim):
            best_entailment = max(
                (entry["scores"].get("entailment", 0.0) for entry in comparisons),
                default=0.0,
            )
            strongest_conflict = max(
                comparisons,
                key=lambda entry: entry["scores"].get("contradiction", 0.0),
                default=None,
            )
            best_contradiction = (
                strongest_conflict["scores"].get("contradiction", 0.0)
                if strongest_conflict else 0.0
            )
            if best_contradiction >= NLI_SIGNAL_THRESHOLD:
                claim_verdict = "contradiction"
                reason = f"The strongest contradiction score ({best_contradiction:.3f}) meets the {NLI_SIGNAL_THRESHOLD:.2f} threshold."
                verdict_counts["contradiction"] += 1
            elif best_entailment >= NLI_SIGNAL_THRESHOLD:
                claim_verdict = "entailment"
                reason = f"The strongest entailment score ({best_entailment:.3f}) meets the {NLI_SIGNAL_THRESHOLD:.2f} threshold and no comparison meets the contradiction threshold."
                verdict_counts["entailment"] += 1
                supported += 1
            else:
                claim_verdict = "neutral"
                reason = f"Neither entailment ({best_entailment:.3f}) nor contradiction ({best_contradiction:.3f}) meets the {NLI_SIGNAL_THRESHOLD:.2f} threshold."
                verdict_counts["neutral"] += 1
                unsupported_claims.append(claim)
            predictions_for_claim = [
                (score, label, entry["evidence"]["source"])
                for entry in comparisons
                for label, score in entry["scores"].items()
            ]
            best_prediction = max(predictions_for_claim, default=None, key=lambda item: item[0])
            model_prediction = ({
                "label": best_prediction[1],
                "score": round(best_prediction[0], 4),
                "source": best_prediction[2],
            } if best_prediction else None)
            claim_details.append({
                "claim": claim,
                "verdict": claim_verdict,
                "reason": reason,
                "model_prediction": model_prediction,
                "comparisons": [
                    {
                        "source": entry["evidence"]["source"],
                        "kind": entry["evidence"]["kind"],
                        "evidence": entry["evidence"]["text"][:1100],
                        "scores": {label: round(score, 4) for label, score in entry["scores"].items()},
                    }
                    for entry in comparisons
                ],
            })
            if (
                strongest_conflict
                and best_contradiction >= NLI_SIGNAL_THRESHOLD
            ):
                contradictions.append({
                    "claim": claim,
                    "source": strongest_conflict["evidence"]["source"],
                    "evidence_type": strongest_conflict["evidence"]["kind"],
                    "score": round(strongest_conflict["scores"]["contradiction"], 3),
                })

        verdict = (
            "contradiction" if verdict_counts["contradiction"]
            else "entailment" if verdict_counts["entailment"] == len(claims)
            else "neutral" if verdict_counts["neutral"] == len(claims)
            else "mixed"
        )
        return {
            "status": "potential_conflict" if contradictions else "checked",
            "verdict": verdict,
            "message": (
                "NLI found possible conflicts; review the cited evidence."
                if contradictions
                else "No high-confidence contradiction was flagged. This does not prove the reply is correct."
            ),
            "claims_checked": len(claims),
            "supported_claims": supported,
            "support_ratio": round(supported / len(claims), 3) if claims else None,
            "verdict_counts": verdict_counts,
            "threshold": NLI_SIGNAL_THRESHOLD,
            "model": NLI_MODEL_NAME,
            "contradictions": contradictions,
            "unsupported_claims": unsupported_claims,
            "claim_details": claim_details,
        }
