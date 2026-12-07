"""Teacher decisions and their original suggestion evidence."""

import json

from stagevocab.movement.onset import onset_analysis


class ReviewDesk:
    def __init__(self, library, suggestions):
        self.library = library
        self.suggestions = suggestions

    def confirm(self, clip_id, word_id, rationale, onset=None):
        vocab = self.library.vocabulary()
        if not isinstance(word_id, str) or word_id not in vocab:
            raise ValueError("请选择词库中的一个词义")
        if not isinstance(rationale, str) or len(rationale.strip()) > 400:
            raise ValueError("确认说明最多 400 字")
        clip = self.library.get(clip_id)
        ranked = self.suggestions.for_clip(clip)
        evidence = {"adapter": self.suggestions.adapter_name, "rows": ranked}
        frames = self._confirmed_onset(clip, onset)
        with self.library.write() as db:
            cursor = db.execute(
                "INSERT INTO reviews (clip_id, word_id, rationale, suggestions, "
                "onset_left, onset_right) VALUES (?, ?, ?, ?, ?, ?)",
                (clip_id, word_id, rationale.strip(),
                 json.dumps(evidence, ensure_ascii=False),
                 frames["left"], frames["right"]),
            )
            review_id = cursor.lastrowid
        return self.get(review_id)

    def _confirmed_onset(self, clip, onset):
        """Merge teacher overrides onto detected frames and validate the range."""
        detected = onset_analysis(clip)
        chosen = {"left": None, "right": None}
        for wrist in detected["wrists"]:
            chosen[wrist["side"]] = wrist["frame"]
        if onset is not None:
            if not isinstance(onset, dict) or set(onset) - {"left", "right"}:
                raise ValueError("起动帧只能包含左腕或右腕的帧号。")
            for side in ("left", "right"):
                if side not in onset:
                    continue
                value = onset[side]
                if type(value) is not int or not 0 <= value < len(clip.frames):
                    raise ValueError("改定的起动帧须是源片内的整数帧号。")
                chosen[side] = value
        return chosen

    def get(self, review_id):
        with self.library.write() as db:
            row = db.execute("SELECT * FROM reviews WHERE id = ?", (review_id,)).fetchone()
        if row is None:
            raise KeyError("找不到确认记录")
        return self.describe(row)

    def list(self, clip_id=None, misses_only=False):
        sql, args = "SELECT * FROM reviews", ()
        if clip_id is not None:
            sql += " WHERE clip_id = ?"
            args = (clip_id,)
        with self.library.write() as db:
            rows = db.execute(sql + " ORDER BY id DESC", args).fetchall()
        records = [self.describe(row) for row in rows]
        return [row for row in records if row["outcome"] == "错例"] if misses_only else records

    def describe(self, row):
        data = dict(row)
        snapshot = json.loads(data.pop("suggestions"))
        ranked = snapshot["rows"]
        head = ranked[0]["word"] if ranked else None
        word = self.library.vocabulary()[data.pop("word_id")]
        onset_left = data.pop("onset_left", None)
        onset_right = data.pop("onset_right", None)
        data.update(
            word=word.record(), proposed=head, ranking=ranked, adapter=snapshot["adapter"],
            outcome="无建议" if head is None else "一致" if head["id"] == word.id else "错例",
            onset_frames={"left": onset_left, "right": onset_right},
        )
        return data
