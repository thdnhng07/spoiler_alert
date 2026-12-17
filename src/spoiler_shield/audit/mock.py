"""P8: invented items for trying the annotation page before any real data exists.

Everything here is made up: the book, its description, its summary and the review sentences.
None of it comes from the Goodreads corpus, so it is safe to keep in git. The same book is used
for the worked examples in audit/guideline.md.
"""
from __future__ import annotations

import pandas as pd

from .items import make_item_id

BOOK_TITLE = "The Salt Orchard (invented example book)"
DESCRIPTION = (
    "When Ines Calder inherits her grandmother's failing orchard on a windswept island, she "
    "plans to sell it by the end of the summer. But the trees are dying from salt in the soil, "
    "the islanders want her gone, and a locked ledger hints that her grandmother never told "
    "the truth about the night the lighthouse went dark."
)
PLOT_SUMMARY = (
    "Ines arrives on the island and meets Tomas, the lighthouse keeper, and Mr Ferrer, her "
    "grandmother's lawyer, who urges her to sell. She finds that salt water is being pumped "
    "into the orchard on purpose. With Tomas's help she opens the ledger and learns that in "
    "1974 her grandmother switched off the lighthouse to stop a smuggling boat; the boat sank "
    "and Tomas's father, one of the crew, drowned. Ferrer led the smugglers and has been "
    "poisoning the orchard to force a sale and bury the past. Ferrer sets the barn on fire; "
    "Ines saves the ledger but Tomas is badly burned. Ferrer is arrested. Ines stays, replants "
    "the orchard with salt-tolerant trees, and the novel ends with the lighthouse lit again."
)

# (left2, left1, target, right1, right2): invented review snippets.
_CONTEXTS = [
    ("", "", "The writing is gorgeous, especially the descriptions of the sea.",
     "I read it in two sittings.", ""),
    ("I loved the slow start.", "The mystery builds nicely.",
     "Ferrer is the one poisoning the trees, which I guessed by chapter five.",
     "Still a satisfying reveal.", ""),
    ("", "Everyone suspects the islanders of sabotaging the orchard.",
     "They are wrong, and the real culprit is much closer to Ines.", "", ""),
    ("No spoilers here, promise.", "I won't say who sets the barn on fire.",
     "But it is the person who seemed most helpful at the start.", "Brutal.", ""),
    ("", "", "Ines inherits an orchard on an island and plans to sell it.",
     "Of course nothing goes to plan.", "The pacing is slow but steady."),
    ("Three and a half stars, rounded up.", "", "Spoilers below, you have been warned!",
     "The ledger chapter broke me.", ""),
    ("The fire scene is intense.", "", "I sobbed when Tomas got hurt.", "", ""),
    ("", "Small tip for readers.", "Keep an eye on the lawyer.", "", ""),
    ("", "", "The ending, with the lighthouse lit again, made me so happy.", "", ""),
    ("", "", "Also, the ledger matters more than you think.", "", ""),
    ("", "", "Thrre stars , teh middle draged", "", ""),
    ("", "Book club pick for March.", "We argued about it for two hours.", "", ""),
]


def mock_items() -> pd.DataFrame:
    """A small blind item table (same columns as real items) built from invented text."""
    rows = []
    for k, (l2, l1, target, r1, r2) in enumerate(_CONTEXTS):
        rows.append({"item_id": make_item_id(f"mock-{k}", salt="mock"),
                     "book_title": BOOK_TITLE, "description": DESCRIPTION,
                     "plot_summary": PLOT_SUMMARY, "left2": l2, "left1": l1, "target": target,
                     "right1": r1, "right2": r2})
    return pd.DataFrame(rows)
