"""Expected verdicts on the provided data (build spec section 7.1)."""

from __future__ import annotations

# (case sub-dir, photo, must be ABSENT, must be PRESENT, must not be ABSENT, ABSENT-or-UNCERTAIN allowed)
ACCEPTANCE = [
    ("", "BG_00.png", set(), {22, 23, 24, 25, 26, 32}, None, set()),
    ("", "BG_00_TestImage.png", {24, 10}, {22, 23, 25, 26, 32}, None, set()),
    ("", "BG_00_TestImage2.png", set(), {24, 10}, None, set()),
    ("", "BG_00_TestImage3.png", {25}, {22, 23, 24, 26, 32}, None, {7}),
    ("TestCase2", "BG_00.png", {30, 31}, {28, 29, 15, 19}, None, set()),
]
NOT_VISIBLE = {"": 18, "TestCase2": 24}


def check(sub: str, absent: set[int], present: set[int], ambiguous: set[int], status: dict[int, str]) -> list[str]:
    """Return a list of violations (empty when the photo passes)."""
    errs: list[str] = []
    for s in absent:
        if status[s] != "ABSENT":
            errs.append(f"{s} should be ABSENT, got {status[s]}")
    for s in present:
        if status[s] != "PRESENT":
            errs.append(f"{s} should be PRESENT, got {status[s]}")
    for s, st in status.items():
        if st == "ABSENT" and s not in absent and s not in ambiguous:
            errs.append(f"{s} is ABSENT but should not be")
    nv = sum(st == "NOT_VISIBLE_IN_VIEW" for st in status.values())
    if nv != NOT_VISIBLE[sub]:
        errs.append(f"NOT_VISIBLE count {nv} != {NOT_VISIBLE[sub]}")
    return errs
