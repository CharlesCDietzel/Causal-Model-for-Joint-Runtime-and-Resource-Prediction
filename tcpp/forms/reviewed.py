"""Human reviews of regime forms, which selection honors (ARCHITECTURE.md, selection step 6).

Selection asks for a human review when its top form drops a term of the reference form.
A review here names the form to keep for a node. If that form is still admissible on the
data, it goes on top of the unit; if not, selection's own result stands and the unit's
reason says the review needs repeating. Selection's top form is recorded either way.
"""

from __future__ import annotations

from dataclasses import dataclass

from tcpp.forms import library as lib


@dataclass(frozen=True)
class Review:
    text: str  # the expression kept, as `RegimeExpression.text`
    date: str
    reason: str


REVIEWED = {
    lib.GC: Review(
        "c0 + c2*log(heap)", "2026-12-08",
        "On compute_zen5_grado (lease 41f8b5d1) selection picked a constant: GC was 1-10% of "
        "task time at every heap and rho. K-Means still spent 9-10% at 2 GiB executors "
        "against 5-8% at larger ones, which the heap term keeps at no cost elsewhere."),
    lib.SPILL: Review(
        "c0 + log(relu(1 - 1/rho))", "2026-12-08",
        "The reference form, selected at frequency 0.77; it vanishes as rho -> 1+."),
}
