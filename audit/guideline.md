# Annotation guideline v0

| | |
|---|---|
| Version | v0 (draft for pilot 1) |
| Owner | Hieu (P8) |
| Status | to be tested in pilot 1, revised, tested again in pilot 2; frozen when the pre-registration is registered |
| Used by | the annotation page (`app/annotate.py`) and, in condensed form, the zero-shot LLM prompt (`src/spoiler_shield/models/llm.py`) |

## 1. Your task

Each item shows one highlighted sentence from a book review: the **target**. Up to two sentences before and after it from the same review are shown for context. You also see the book's title, its publisher description and a plot summary.

Decide whether the **target sentence** is a spoiler.

You never see whether the reviewer tagged the sentence, why it was picked, or what any model thinks of it. Don't try to find out, and don't look the book or the review up online: Goodreads shows the reviewer's own spoiler tags, which would break the blinding.

## 2. The rule

Answer **Yes** if the target sentence, read with its neighbours, reveals, states or strongly implies story information that

1. is **not** in the publisher description, and
2. a reader would normally learn only by reading the book.

Story information means events after the opening set-up, twists and reveals, who did it, a character's death or fate, how a relationship turns out, and the ending.

- **The publisher description is the line.** Anything it says is known before reading, so repeating it is not a spoiler.
- **Use the plot summary to check what really happens.** A detail can be a spoiler even if the summary is too short to mention it.
- **If you have read the book** you may use what you know about it. Never search for it.

## 3. Not spoilers (answer No)

- Opinions and ratings with no story information: "The pacing drags in the middle."
- Writing style, mood, or genre: "It's a quiet book about grief and inheritance."
- The premise, or anything else in the description.
- Set-up from the very start of the book (who the main characters are, where it happens), even when the description leaves it out.
- Warnings: "Spoilers below!" The warning itself is not a spoiler, though the next sentence may be.
- Guesses the review does not confirm: "I bet the lawyer is hiding something." If the review presents the guess as fact or confirms it ("I guessed the lawyer was behind it, and I was right"), it is a spoiler.
- Reactions with no direction: "The ending got me."
- Anything outside the story: the cover, the audiobook narrator, the author's other books.

## 4. Spoiler types (only when the answer is Yes)

Ask: *could someone who reads only the target sentence learn the story information?*

| Type | Use when | Example (invented book, section 9) |
|---|---|---|
| explicit | the target states the story information directly | "Ferrer is the one poisoning the trees." |
| subtle | the target hints at it or implies it without stating it | "Keep an eye on the lawyer." |
| context-dependent | the target alone reveals nothing; it reveals the information only together with its neighbours | before: "I won't say who sets the barn on fire." target: "But it is the person who seemed most helpful at the start." |

Readers of the target alone learn something → explicit or subtle, depending on how directly it is said. They need the neighbouring sentences → context-dependent.

## 5. Harder cases (v0 rules, to revisit after pilot 1)

- **One spoiler clause** makes the whole sentence a spoiler.
- **Tips versus guesses.** A tip from someone who has finished the book ("keep an eye on the lawyer") is a subtle spoiler. A guess made while reading ("I bet the lawyer is hiding something") is not, unless the review confirms it.
- **Series.** Revealing what happens in this book, or in a later book of the series, is a spoiler. Events of earlier books that this book's description takes for granted are not.
- **Reactions that reveal the kind of ending** are subtle spoilers: "I sobbed at the end" suggests a sad ending. "I sobbed when Tomas got hurt" is explicit, because it names the event.
- **Quotes from the book** are judged by their content, like any other sentence.
- **Wrong claims.** If the summary shows that the sentence is false about the plot, it is not a spoiler. If you can't tell, judge it as if it were true and lower your confidence.
- **Non-English, garbled, or not a sentence.** Still give your best label, and tick the flag.

## 6. Confidence

| Value | Meaning |
|---|---|
| 1 | a guess |
| 2 | fairly sure |
| 3 | certain |

## 7. How to work

1. Read the description, then the summary, then the excerpt. Judge only the highlighted sentence.
2. Work alone, and don't discuss items until adjudication.
3. You can go back and change an answer (Previous). Your latest answer counts.
4. Some items are also given to a second annotator. You won't know which.
5. Take breaks. Being consistent matters more than being fast.

## 8. Pilots, double labelling and adjudication

- **Pilots.** Everyone labels the same 60 sentences. If Fleiss' κ on Yes/No is below 0.6, the team discusses the disagreements, the guideline is revised (new version, section 10), and another 60 sentences from new books are labelled. Pilot sentences never enter any estimate.
- **Audit samples.** Each annotator labels a third of each sample, and 20% of items are labelled by two people. When two answers differ on Yes/No, or on the type of a spoiler, the third annotator adjudicates using this guideline, without seeing who answered what. Original answers are kept for the agreement statistics; the adjudicated label is recorded separately.

## 9. Worked examples (invented book)

These examples are made up for this guideline. They are not from the corpus.

**The Salt Orchard** (invented)

*Publisher description:* When Ines Calder inherits her grandmother's failing orchard on a windswept island, she plans to sell it by the end of the summer. But the trees are dying from salt in the soil, the islanders want her gone, and a locked ledger hints that her grandmother never told the truth about the night the lighthouse went dark.

*Plot summary:* Ines arrives on the island and meets Tomas, the lighthouse keeper, and Mr Ferrer, her grandmother's lawyer, who urges her to sell. She finds that salt water is being pumped into the orchard on purpose. With Tomas's help she opens the ledger and learns that in 1974 her grandmother switched off the lighthouse to stop a smuggling boat; the boat sank and Tomas's father, one of the crew, drowned. Ferrer led the smugglers and has been poisoning the orchard to force a sale and bury the past. Ferrer sets the barn on fire; Ines saves the ledger but Tomas is badly burned. Ferrer is arrested. Ines stays, replants the orchard with salt-tolerant trees, and the novel ends with the lighthouse lit again.

| Context before | Target | Context after | Label | Type | Why |
|---|---|---|---|---|---|
| | The writing is gorgeous, especially the descriptions of the sea. | I read it in two sittings. | No | | opinion only |
| | Ines inherits an orchard on an island and plans to sell it. | Of course nothing goes to plan. | No | | in the description |
| | Ines meets Tomas, the lighthouse keeper, on her first day. | | No | | set-up from the very start |
| The mystery builds nicely. | Ferrer is the one poisoning the trees, which I guessed by chapter five. | | Yes | explicit | states who did it |
| | Keep an eye on the lawyer. | | Yes | subtle | points at the culprit without saying it |
| Everyone suspects the islanders of sabotaging the orchard. | They are wrong, and the real culprit is much closer to Ines. | | Yes | subtle | reveals that the suspects are innocent and hints at the culprit; the target is readable alone |
| I won't say who sets the barn on fire. | But it is the person who seemed most helpful at the start. | Brutal. | Yes | context-dependent | reveals the arsonist only together with the sentence before |
| | I sobbed when Tomas got hurt. | | Yes | explicit | names an event the description does not |
| | The ending, with the lighthouse lit again, made me so happy. | | Yes | explicit | describes the ending |
| | Also, the ledger matters more than you think. | | No | | the description already says the ledger hides a secret; nothing new |
| | Spoilers below, you have been warned! | The ledger chapter broke me. | No | | a warning is not a spoiler |
| | I bet the lawyer is hiding something. | We'll see in book two. | No | | an unconfirmed guess |

## 10. Changes

| Version | Date | Change |
|---|---|---|
| v0 | 2026-12-17 | First draft for pilot 1 (Hieu). |
