"""Read Buckeye recordings and labels. Shared by sampling.py and features.py.

Each recording (s0101a) has a .wav, a .words file and a .log file. In both label
files a line gives the time where a label ENDS; it starts where the previous one
ended. Label names follow Table 4 of the corpus manual. All times are in seconds.
"""
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

RECORDING = re.compile(r"(s\d{2})\d{2}[ab]")
TAG = re.compile(r"<\s*([A-Za-z]+)(?:[-_:=\s]+([^>]*?))?\s*>?$")
OVERLAP = re.compile(r"iver.?overlap.*?(start|end)", re.I)
THIRD_TALKER = re.compile(r"[{<]?\s*([BE]_THIRD_SPKR)", re.I)
# Freehand notes in a .log, such as "iver overlap" or "m+w overlap>"
VOICE_NOTE = re.compile(r"\biver\b|overlap|spkr", re.I)
# Tags that can wrap a word the speaker said, such as <LAUGH-yeah>
WORD_TAGS = {"LAUGH", "NOISE", "VOCNOISE", "EXT", "HES", "CUTOFF", "ERROR"}
KNOWN_TAGS = WORD_TAGS | {"SIL", "IVER", "EXCLUDE", "UNKNOWN", "MISALIGNED",
                          "B_TRANS", "E_TRANS", "B_THIRD_SPKR", "E_THIRD_SPKR"}
FILLERS = {"um", "uh"}


@dataclass(frozen=True)
class Label:
    start: float
    end: float
    text: str

    @property
    def tag(self):
        """SIL for <SIL>, LAUGH for <LAUGH-yeah>, None for an ordinary word."""
        third = THIRD_TALKER.match(self.text)
        if third:
            return third[1].upper()
        if self.text.startswith("{"):
            return self.text.split("}")[0].strip("{ ").upper()
        if self.text.startswith("<"):
            match = TAG.match(self.text.split(">")[0] + ">")
            return match[1].upper() if match else "UNREADABLE"
        return None

    @property
    def spoken(self):
        """The words the speaker said during this label, in lower case."""
        tag = self.tag
        if tag is None:
            return [self.text.lower()]
        if tag not in WORD_TAGS:
            return []
        content = TAG.match(self.text.split(">")[0] + ">")[2]
        if tag in {"CUTOFF", "ERROR"}:
            # <CUTOFF-thi=this>: one attempted word, whether or not it is spelled out
            return [f"{tag.lower()}:{content or ''}"]
        return [word for word in re.split(r"[_\s]+", (content or "").lower()) if word]

    def split(self):
        """One (word, start, end) per spoken word.

        <LAUGH-you_know> has one time span for two words, so they share it equally.
        """
        words = self.spoken
        step = (self.end - self.start) / max(len(words), 1)
        return [(word, self.start + i * step, self.start + (i + 1) * step)
                for i, word in enumerate(words)]


@dataclass(frozen=True)
class Recording:
    name: str  # s0101a
    wav: Path

    @property
    def speaker(self):
        return self.name[:3]

    def words(self):
        return read_labels(self.wav.with_suffix(".words"))

    def log(self):
        return read_labels(self.wav.with_suffix(".log"))


def read_labels(path):
    """Return the labels in a .words or .log file, in time order.

    A few corpus files have a time that is earlier than the one before it. The
    labels on both sides then have unknown bounds, so they become <MISALIGNED>.
    """
    lines = path.read_text(encoding="latin-1").splitlines()
    header = [i for i, line in enumerate(lines) if line.startswith("#")]
    if not header:
        raise ValueError(f"{path} has no '#' line ending its header")

    labels, previous, misaligned = [], 0.0, False
    for line in lines[header[0] + 1:]:
        parts = line.split(";")[0].split(None, 2)
        if len(parts) < 2:
            continue
        time, text = float(parts[0]), parts[2].strip() if len(parts) == 3 else ""
        if time < 0:
            continue
        if time < previous:
            last = labels.pop()
            labels.append(Label(last.start, last.end, "<MISALIGNED>"))
            misaligned = True
            continue
        labels.append(Label(previous, time, "<MISALIGNED>" if misaligned else text))
        previous, misaligned = time, False
    return labels


def unpack(raw_dir):
    """Extract any zips (s01.zip or s0101a.zip) into raw_dir/s01/, skipping files already there."""
    present = {path.name for path in raw_dir.rglob("s*.*")}
    for archive in sorted(raw_dir.rglob("*.zip")):
        with zipfile.ZipFile(archive) as outer:
            _extract(outer, raw_dir, present)


def _extract(archive, raw_dir, present):
    for member in archive.infolist():
        name = Path(member.filename).name
        match = RECORDING.match(name)
        if member.is_dir() or not match or name.startswith("."):
            continue
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(archive.read(member))) as inner:
                _extract(inner, raw_dir, present)
        elif Path(name).suffix in {".wav", ".words", ".phones", ".log", ".txt"}:
            target = raw_dir / match[1] / name
            if name not in present:
                target.parent.mkdir(exist_ok=True)
                partial = target.with_name(target.name + ".part")
                partial.write_bytes(archive.read(member))
                partial.replace(target)


def find_recordings(raw_dir):
    """Return {name: Recording} for every recording, sorted by name."""
    found = {}
    for wav in sorted(raw_dir.rglob("*.wav"), key=lambda path: (path.stem, str(path))):
        if not RECORDING.fullmatch(wav.stem):
            continue
        if wav.stem in found:
            raise ValueError(f"{wav.stem} is in {raw_dir} twice")
        for suffix in (".words", ".log"):
            if not wav.with_suffix(suffix).exists():
                raise FileNotFoundError(f"{wav.with_suffix(suffix)} is missing")
        found[wav.stem] = Recording(wav.stem, wav)
    return found


def paired_spans(points, end_of_recording):
    """Turn [(time, "start" or "end"), ...] into spans. Returns (spans, n_unpaired).

    An unpaired marker is given the longest span it could have: up to the next
    marker, or back to the previous one.
    """
    spans, unpaired, opened, previous = [], 0, None, 0.0
    for time, kind in points:
        if kind == "start":
            if opened is not None:
                spans.append((opened, time))
                unpaired += 1
            opened = time
        else:
            if opened is None:
                unpaired += 1
            spans.append((previous if opened is None else opened, time))
            opened = None
        previous = time
    if opened is not None:
        spans.append((opened, end_of_recording))
        unpaired += 1
    return spans, unpaired


def other_voices(words, log, end_of_recording):
    """Spans where anyone but the speaker talks. Returns (spans, n_unpaired).

    Interviewer turns are labels in .words. Speech that overlaps the speaker is
    marked by a pair of points in .log, and a third talker by a pair in either.
    """
    spans = [(label.start, label.end) for label in words if label.tag == "IVER"]
    overlap = [(label.end, OVERLAP.search(label.text)[1].lower())
               for label in log if OVERLAP.search(label.text)]
    # Short notes about other voices cover the span they end, like labels in .words.
    # Long comments only quote the transcript.
    spans += [(label.start, label.end) for label in log
              if VOICE_NOTE.search(label.text) and len(label.text) < 40
              and not OVERLAP.search(label.text) and not THIRD_TALKER.match(label.text)
              and "noise" not in label.text.lower()]
    unpaired = 0
    third = [[(label.end, "start" if label.tag == "B_THIRD_SPKR" else "end")
              for label in labels if label.tag in {"B_THIRD_SPKR", "E_THIRD_SPKR"}]
             for labels in (words, log)]
    for points in (overlap, *third):
        more, n = paired_spans(points, end_of_recording)
        spans += more
        unpaired += n
    return spans, unpaired


def untranscribed(words, end_of_recording):
    """Spans outside {B_TRANS} ... {E_TRANS}, where voices aren't labeled.

    s0503b and s1801a have no usable {B_TRANS}; their labels start at 0.
    """
    spans = []
    closed_at = 0.0 if any(label.tag == "B_TRANS" for label in words) else None
    for label in words:
        if label.tag == "B_TRANS" and closed_at is not None:
            spans.append((closed_at, label.end))
            closed_at = None
        elif label.tag == "E_TRANS" and closed_at is None:
            closed_at = label.start
    if closed_at is not None:
        spans.append((closed_at, end_of_recording))
    return spans
