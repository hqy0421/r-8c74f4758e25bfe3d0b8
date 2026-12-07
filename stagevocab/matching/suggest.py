"""The local suggestion adapter uses measured resemblance as ranking evidence."""

from stagevocab.motion import METRICS, phases
from stagevocab.movement.onset import onset_analysis, order_penalty

WEIGHTS = {"right_height": 1.5, "left_height": 1.5, "spread": .8,
           "right_travel": 1.0, "left_travel": 1.0,
           "right_path": .6, "left_path": .6}
ADAPTER = "joint-distance-v2"
# Ordering contradiction must dominate ordinary metric noise so two clips that
# share a final pose but start with opposite hands never collapse into a tie.
ONSET_WEIGHT = 2.0


def compare(subject, exemplar):
    details = []
    distance = 0
    for weight, a, b in zip((1, 3, 2), subject, exemplar):
        for name in METRICS:
            actual, reference = a.values[name], b.values[name]
            contribution = abs(actual - reference) * weight * WEIGHTS[name]
            distance += contribution
            details.append({
                "metric": name, "label": METRICS[name], "phase": a.name,
                "source": [a.start, a.stop], "reference": [b.start, b.stop],
                "actual": round(actual, 4), "expected": round(reference, 4),
                "impact": round(contribution, 5),
            })
    details.sort(key=lambda row: -row["impact"])
    return round(distance, 5), details[:3]


def _onset_rows(analysis):
    # Project each wrist's original-frame onset into a button-ready record.
    return [{
        "side": row["side"], "label": row["label"], "frame": row["frame"],
        "at": row["at"], "evidence": row["evidence"], "reason": row["reason"],
    } for row in analysis["wrists"]]


class OfflineAdapter:
    name = ADAPTER

    def rank(self, clip, references):
        observed = phases(clip)
        subject_onset = onset_analysis(clip)
        ranked = []
        for word, model in references:
            distance, details = compare(observed, phases(model))
            exemplar_onset = onset_analysis(model)
            onset_cost = order_penalty(subject_onset, exemplar_onset) * ONSET_WEIGHT
            ranked.append({
                "word": word.record(),
                "distance": round(distance + onset_cost, 5),
                "evidence": details,
                "onset_order": subject_onset["order"],
                "onset_label": subject_onset["label"],
                "onset_reason": subject_onset["reason"],
                "onset_tolerance_ms": subject_onset["tolerance_ms"],
                "onset_frames": _onset_rows(subject_onset),
                "reference_onset": _onset_rows(exemplar_onset),
                "onset_penalty": round(onset_cost, 5),
            })
        return sorted(ranked, key=lambda row: (row["distance"], row["word"]["id"]))


class Suggestions:
    def __init__(self, library, adapter=None):
        self.library = library
        self.adapter = OfflineAdapter() if adapter is None else adapter

    @property
    def adapter_name(self):
        return getattr(self.adapter, "name", type(self.adapter).__name__)

    def for_clip(self, clip):
        references = [(word, self.library.exemplar(word.id))
                      for word in self.library.vocabulary().values()]
        return self.adapter.rank(clip, references)

    def onset(self, clip):
        return onset_analysis(clip)

    def contrast(self, word_id, rival_id):
        vocab = self.library.vocabulary()
        if word_id == rival_id:
            raise ValueError("请选择两个不同词义")
        _, evidence = compare(phases(self.library.exemplar(word_id)),
                              phases(self.library.exemplar(rival_id)))
        return {"word": vocab[word_id].record(), "rival": vocab[rival_id].record(),
                "evidence": evidence,
                "word_onset": onset_analysis(self.library.exemplar(word_id)),
                "rival_onset": onset_analysis(self.library.exemplar(rival_id))}
