"""clinical_text.py — mine the Shenzhen / Montgomery radiologist notes.

WHY THIS EXISTS
    Neither external set ships boxes, so the detector has never been tested outside
    TBX11K. But both ship free-text clinical readings, and they carry real
    supervision:

      Shenzhen  (167 TB notes) — LATERALITY and ZONE.  "PTB in the right upper
                field", "bilateral PTB", "left PTB". 60 distinct strings total, so
                the vocabulary is small enough to parse exhaustively rather than
                heuristically. Gives a weak-supervision LOCALISATION check.

      Montgomery (31 TB notes) — ACTIVITY.  "inactive TB scars LUL, unchanged for
                2Y" vs "LUL infiltrate, ? small areas of cavitation, IMP: active
                TB". This is an Active/Obsolete label from a DIFFERENT source, and
                `docs/data_research_report.md` says Montgomery has none ("Binary
                classification at image level only — no subtypes"). The report is
                wrong about this; the notes carry it.

⚠⚠⚠ THE CONVENTION THAT INVERTS EVERYTHING IF YOU GET IT WRONG
    A chest radiograph is displayed as if you are FACING the patient. So the
    patient's RIGHT lung appears on the VIEWER'S LEFT — at SMALLER x. A note saying
    "right upper field" means the box should sit in the LEFT half of the image.
    Get this backwards and a working detector scores as anti-correlated, which
    reads exactly like a failed experiment. `assert_laterality_convention()` pins
    it and is called at import by the eval script.

⚠ Montgomery's notes use clinical history ("completed treatment", "17Y ago"), not
  image evidence alone, so a perfect image-only classifier may legitimately
  disagree with some. And n=26 usable — enough to separate "works" from "chance",
  nothing finer. HAND-CHECK all 31; the regex is a starting point, not an oracle.
"""
from __future__ import annotations

import re

# Patient's right == image's left. See the block comment above.
PATIENT_RIGHT_IS_IMAGE_LEFT = True

LEFT, RIGHT, BILATERAL = "left", "right", "bilateral"
UPPER, MIDDLE, LOWER = "upper", "middle", "lower"

_BILATERAL = re.compile(r'\bbilateral\b', re.I)
_LEFT = re.compile(r'\bleft\b|\bLUL\b|\bLLL\b', re.I)
_RIGHT = re.compile(r'\bright\b|\brt\b|\bRUL\b|\bRLL\b|\bRML\b', re.I)
_UPPER = re.compile(r'\bupper\b|\bapical\b|\bapices\b|\bLUL\b|\bRUL\b', re.I)
_MIDDLE = re.compile(r'\bmiddle\b|\bRML\b|\blingula\b', re.I)
_LOWER = re.compile(r'\blower\b|\bLLL\b|\bRLL\b|\bbase\b', re.I)

# "inactive" contains "active" — the (?<!in) is load-bearing. Costs an hour if lost.
_ACTIVE = re.compile(r'(?<!in)\bactive\b|\bcavitat|\bcavitary\b|\binfiltrat|'
                     r'\bmiliary\b|\beffusion\b|\bpneumonia\b', re.I)
_INACTIVE = re.compile(r'\binactive\b|\bscar|\bhealed\b|\bcalcific|\bgranuloma|'
                       r'\bsequela|\bfibrosis\b|\bfibrotic\b|\bold\b', re.I)

_DEMOGRAPHIC = re.compile(r"^\s*(male|female|patient's\s+(sex|age))\b.*$", re.I)


def body(text: str) -> str:
    """The note minus the age/sex lines."""
    return " ".join(l.strip() for l in text.splitlines()
                    if l.strip() and not _DEMOGRAPHIC.match(l)).strip()


def laterality(text: str) -> str | None:
    """`bilateral` | `left` | `right` | None (absent or self-contradictory).

    ⚠ Returns the PATIENT's side, not the image side — convert with
    expected_image_half(). A note naming both sides without saying "bilateral"
    (e.g. "left secondary PTB, right pleural effusion", where the second clause is
    a different finding) returns None rather than guessing which one the box is.
    """
    t = body(text)
    if _BILATERAL.search(t):
        return BILATERAL
    l, r = bool(_LEFT.search(t)), bool(_RIGHT.search(t))
    if l and r:
        return None
    return LEFT if l else RIGHT if r else None


def zone(text: str) -> str | None:
    """`upper` | `middle` | `lower` | None. None if the note names more than one."""
    t = body(text)
    hits = [z for z, rx in ((UPPER, _UPPER), (MIDDLE, _MIDDLE), (LOWER, _LOWER))
            if rx.search(t)]
    return hits[0] if len(hits) == 1 else None


def activity(text: str) -> str | None:
    """`active` | `inactive` | None (absent, or both cues present)."""
    t = body(text)
    a, i = bool(_ACTIVE.search(t)), bool(_INACTIVE.search(t))
    return "active" if a and not i else "inactive" if i and not a else None


def expected_image_half(side: str) -> str | None:
    """Patient side -> which half of the IMAGE the finding should occupy.

    This one-line mapping is the entire radiological-convention risk in this
    module. It is asserted, not commented.
    """
    if side == BILATERAL:
        return None                       # both halves; not a discriminative test
    if side == LEFT:
        return "right" if PATIENT_RIGHT_IS_IMAGE_LEFT else "left"
    if side == RIGHT:
        return "left" if PATIENT_RIGHT_IS_IMAGE_LEFT else "right"
    return None


def box_image_half(box, width: int, margin_frac: float = 0.05) -> str | None:
    """Which half of the image a box's centre falls in, or None if it straddles.

    The mediastinum is central, so a box centred on the midline is not evidence for
    either side. `margin_frac` of the width around the midline is excluded rather
    than forced into a coin flip.
    """
    cx = (box[0] + box[2]) / 2.0
    mid, margin = width / 2.0, margin_frac * width
    if abs(cx - mid) < margin:
        return None
    return "left" if cx < mid else "right"


def assert_laterality_convention() -> None:
    """HALT unless patient-right maps to image-left. Guards a sign flip that would
    turn a working detector into an apparently anti-correlated one."""
    assert expected_image_half(RIGHT) == "left", "patient RIGHT must be image LEFT"
    assert expected_image_half(LEFT) == "right", "patient LEFT must be image RIGHT"
    assert box_image_half((10, 100, 60, 150), 512) == "left"
    assert box_image_half((450, 100, 500, 150), 512) == "right"
    assert box_image_half((246, 100, 266, 150), 512) is None, "midline must abstain"
