"""Synthetic exemplars, vocabulary, and durable clip identity."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import sqlite3

from stagevocab.motion import parse_clip


@dataclass(frozen=True)
class Word:
    id: str
    label: str
    family: str
    meaning: str
    cue: str

    def record(self):
        return vars(self).copy()


WORDS = {
    word.id: word for word in (
        Word("seed", "留籽", "展腕", "把种子留给下次排练", "主动作小幅向外，腕位保持较低"),
        Word("wing", "开翼", "展腕", "邀请同伴把道具展开", "主动作抬右腕，向外展开"),
        Word("gather", "合光", "合拢", "把两处照明想象成一束", "两腕向中央靠近后保持"),
        Word("shelter", "收伞", "合拢", "把一件虚构道具收起", "双腕靠近后左腕下落"),
        Word("marker", "立标", "单腕", "标记这一轮的起点", "左腕上抬，右腕基本静止"),
        # 三个词收势姿势相同，唯一区别是双腕的实际起动顺序。
        Word("bloom", "齐绽", "启腕", "双腕同时向外绽开", "双腕同时起动，收势停在同一姿势"),
        Word("leftlead", "左引", "启腕", "左腕先领出，右腕跟上", "左腕先起动，收势与齐绽相同"),
        Word("rightlead", "右招", "启腕", "右腕先招出，左腕跟上", "右腕先起动，收势与齐绽相同"),
    )
}

# Wrist paths are specified at prep, stroke, and release keyframes. Coordinates
# use image axes. These are invented gestures and meanings.
KEYS = {
    "seed": ((40, 55, 60, 54), (40, 54, 63, 53), (39, 54, 73, 51), (41, 56, 63, 55)),
    "wing": ((40, 55, 60, 54), (40, 54, 64, 51), (38, 54, 80, 29), (41, 56, 63, 55)),
    "gather": ((30, 48, 70, 48), (34, 49, 66, 49), (46, 46, 54, 46), (46, 48, 54, 48)),
    "shelter": ((30, 48, 70, 48), (34, 49, 66, 49), (46, 55, 54, 46), (46, 68, 54, 47)),
    "marker": ((40, 55, 60, 54), (37, 50, 60, 54), (31, 29, 60, 55), (37, 44, 60, 55)),
}

# Onset-family words share the same prep/stroke/release pose; only the per-wrist
# lead delay differs, so they look identical in any still frame.
ONSET_WORDS = {
    "bloom": ((40, 56, 60, 56), (34, 44, 66, 44), (30, 34, 70, 34), (31, 37, 69, 37)),
    "leftlead": ((40, 56, 60, 56), (34, 44, 66, 44), (30, 34, 70, 34), (31, 37, 69, 37)),
    "rightlead": ((40, 56, 60, 56), (34, 44, 66, 44), (30, 34, 70, 34), (31, 37, 69, 37)),
}
# (left delay, right delay) in frames relative to the earliest mover.
ONSET_DELAY = {"bloom": (0, 0), "leftlead": (3, 0), "rightlead": (0, 3)}

DEMOS = {
    "opening": ("展腕短片", "适合比较主动作腕位。", "wing", 1.04, 0),
    "overlap": ("腕位误判短片", "情境是把种子留给下次排练。先查看模型首选，再由教师确认。", "wing", .95, 3),
    "closing": ("合拢短片", "观察两腕靠拢后的左腕。", "shelter", 1.12, -2),
    "single": ("单腕短片", "注意静止一侧。", "marker", 1.08, 1),
    "together": ("齐绽试片", "双腕应同时起动，收势与先后启动的词相同。", "bloom", 1.0, 0),
    "left-first": ("左引试片", "左腕先起动，右腕晚三帧跟上。", "leftlead", 1.0, 0),
    "right-first": ("右招试片", "右腕先起动，左腕晚三帧跟上。", "rightlead", 1.0, 0),
}


def _interp(keys, segment, local, slot):
    a, b = keys[segment][slot], keys[segment + 1][slot]
    return a + (b - a) * local


def _synthetic_onset(word, scale, offset):
    # Both wrists end on keys[3]; each wrist simply starts its own path later.
    keys = ONSET_WORDS[word]
    hold = 4  # pure preparation frames before the earliest wrist moves
    delay = {"left": hold + ONSET_DELAY[word][0], "right": hold + ONSET_DELAY[word][1]}
    last = 18
    frames = []
    for index in range(19):
        positions = {}
        for side, slot in (("left", (0, 1)), ("right", (2, 3))):
            start = delay[side]
            if index <= start:
                positions[side] = keys[0][slot[0]], keys[0][slot[1]]
                continue
            progress = (index - start) / (last - start)
            segment = min(int(progress * 3), 2)
            local = progress * 3 - segment
            positions[side] = tuple(
                _interp(keys, segment, local, axis) for axis in slot)
        (lx, ly), (rx, ry) = positions["left"], positions["right"]
        joints = {
            "left_shoulder": (40, 35), "right_shoulder": (60, 35), "hip": (50, 67),
            "left_elbow": ((lx + 40) / 2 - 3, (ly + 35) / 2 + 5),
            "right_elbow": ((rx + 60) / 2 + 3, (ry + 35) / 2 + 5),
            "left_wrist": (lx, ly), "right_wrist": (rx, ry),
        }
        frames.append({"at": index * 75, "joints": {
            key: (round(x * scale + offset, 5), round(y * scale, 5))
            for key, (x, y) in joints.items()}})
    return parse_clip({"frames": frames})


def synthetic(word, scale=1.0, offset=0):
    if word in ONSET_WORDS:
        return _synthetic_onset(word, scale, offset)
    keys = KEYS[word]
    frames = []
    for index in range(19):
        part = min(index // 6, 2)
        t = (index - part * 6) / 6
        lx, ly, rx, ry = (a + (b - a) * t for a, b in zip(keys[part], keys[part + 1]))
        joints = {
            "left_shoulder": (40, 35), "right_shoulder": (60, 35), "hip": (50, 67),
            "left_elbow": ((lx + 40) / 2 - 3, (ly + 35) / 2 + 5),
            "right_elbow": ((rx + 60) / 2 + 3, (ry + 35) / 2 + 5),
            "left_wrist": (lx, ly), "right_wrist": (rx, ry),
        }
        frames.append({"at": index * 75, "joints": {
            key: (round(x * scale + offset, 5), round(y * scale, 5))
            for key, (x, y) in joints.items()
        }})
    return parse_clip({"frames": frames})


class Library:
    def __init__(self, path):
        self.path = path
        with self.write() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS clips (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY, clip_id TEXT NOT NULL REFERENCES clips(id),
                    word_id TEXT NOT NULL, rationale TEXT NOT NULL, suggestions TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS exercises (
                    id INTEGER PRIMARY KEY, review_id INTEGER NOT NULL UNIQUE REFERENCES reviews(id),
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY, exercise_id INTEGER NOT NULL REFERENCES exercises(id),
                    choice TEXT NOT NULL, correct INTEGER NOT NULL
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(reviews)")}
            if "onset_left" not in columns:
                db.execute("ALTER TABLE reviews ADD COLUMN onset_left INTEGER")
            if "onset_right" not in columns:
                db.execute("ALTER TABLE reviews ADD COLUMN onset_right INTEGER")

    @contextmanager
    def write(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def put(self, clip):
        clip_id = clip.identity
        with self.write() as db:
            db.execute("INSERT OR IGNORE INTO clips VALUES (?, ?)", (clip_id, clip.encode()))
        return clip_id

    def get(self, clip_id):
        with self.write() as db:
            row = db.execute("SELECT payload FROM clips WHERE id = ?", (clip_id,)).fetchone()
        if row is None:
            raise KeyError("找不到源片")
        return parse_clip(json.loads(row["payload"]))

    def vocabulary(self):
        return WORDS

    def exemplar(self, word_id):
        if word_id not in WORDS:
            raise KeyError("找不到词条")
        return synthetic(word_id)

    def sample(self, name):
        if name not in DEMOS:
            raise KeyError("找不到试片")
        title, note, word, scale, offset = DEMOS[name]
        clip = synthetic(word, scale, offset)
        return {"id": self.put(clip), "title": title, "note": note}
