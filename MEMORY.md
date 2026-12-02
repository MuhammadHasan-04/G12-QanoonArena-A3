# MEMORY.md — Group G12, memory type M2 (structured fact memory)

Code: `agent/memory/m2_facts.py` (read and write nodes), switched off with `--memory M0`.
Examples below are printed from the trace spans by `python -m agent.memory_demo`.

## 1. What our memory stores
A table of typed facts per conversation. Each fact is a record:
`{type, value, turn, importance, score, active}` (+ `doc_id` for sections).

| Type | Example value | Importance |
| --- | --- | --- |
| section | `PPC-160` (checked against the corpus) | 1.00 |
| case | `Tahira Bano v. Muhammad Bilal`, `Civil Revision 44/2009` | 0.95 |
| issue | `My bike was stolen from inside my house` | 0.90 |
| act | `Contract Act` | 0.80 |
| date | `2025-03-05` | 0.75 |
| place | `inside my house`, `Hyderabad` | 0.70 |
| money | `Rs 200,000` | 0.65 |
| party | `neighbour`, `business partner` | 0.60 |

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written to memory? | Facts found by rules (regular expressions and word lists) in the **user's** message: sections, Acts, cases, the sentence describing the legal issue, dates, places, money, parties. |
| When is it written? | After every answer (`memory_write` node), but only if the message contains a fact. Filler ("Please keep your answer short") writes nothing. |
| What is never written? | Retrieved documents, the bot's answer, its citations, its guesses, and sentences that are only questions. `write()` ignores the `answer` and `state` arguments. |
| How is a new item scored before it is kept? | `score = importance(type) × confidence` (e.g. a section found in the corpus has confidence 1.0, a section with no Act 0.6). Kept only if score ≥ 0.30. A repeated fact is refreshed, not duplicated. At most 40 active facts; the weakest is dropped first. |
| What happens when the user corrects an earlier fact? | If the message has a correction word (sorry, actually, I meant, not, instead of …), values after "not / instead of" are marked wrong. Old facts with those values, and old facts of the same single-value type (date, place, money), are switched off (`superseded`). An issue sentence naming the wrong person/place/amount is rewritten with the new value. The new value is stored; the wrong one is never stored. |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back for a new message? | Active facts only (superseded facts are never shown), at most 12 (`QA_M2_TOPK`). |
| How is it ordered or ranked? | Lecture 10 score: `0.4·relevance + 0.2·recency + 0.4·importance`. Relevance = word overlap with the new message; it is raised to 0.8 for sections, issues, cases and Acts when the message points back ("at the start", "this section", "mentioned" …). Recency = 0.85^(turns ago). |
| What is dropped first when it does not fit `memory_budget_tokens`? | Lines are added best-first until the 768-token budget is full; the lowest-scored facts are left out. |
| What do we add to `retrieval_hint`, and why? | When the message points back or names no section: the sections the user named ("PPC 160 Pakistan Penal Code"), content words of issue/case/place facts, and legal words for everyday words (took → theft, house → dwelling house, car → bailment). Without this the search only sees "which section applies to my matter?" and cannot find the right document. City names are left out because they match many judgments. |

## 4. State versus memory
Retrieved documents, the prompt, the raw model output and the citation-check flags live only in the graph state and the trace for that turn; they are not facts the user gave, so keeping them would fill the budget and could repeat the bot's own mistakes (E4).

## 5. Three example conversations

### Example 1: memory working normally
| Turn | User | memory_write |
| --- | --- | --- |
| 1 | I need help with a matter about pawnee's right of retainer. It happened on 25 February 2025. | stored issue `pawnee's right of retainer` (0.90), date `2025-02-25` (0.75) |
| 2 | I have already talked to my family about it. | nothing (filler) |
| 3 | The other person involved is my business partner. | stored party `business partner` (0.54) |
| 4 | Based on what I told you at the start, which section of the Contract Act, 1872 applies to my matter? | stored act `Contract Act` |

memory_read at turn 4: `issue: pawnee's right of retainer (turn 1)`, `date: 2025-02-25 (turn 1)`, `party: business partner (turn 3)`.
Search query + hint: `… applies to my matter? pawnee right retainer` → retrieved `CA-173, CA-175, CA-217, CA-174, CA-176`.
Final answer cites **CA-173** (Pawnee's right of retainer), the correct section. With M0, turn 1 is outside the 2-turn window and the search has no topic words.

### Example 2: the user corrects an earlier fact
| Turn | User | memory_write |
| --- | --- | --- |
| 1 | My cousin took my gold bangles from inside my house in Hyderabad on 3 March 2025. | stored issue `My cousin took my gold bangles from inside my house in Hyderabad`, date `2025-03-03`, place `inside my house`, place `Hyderabad`, party `cousin` |
| 2 | I have photos of the bangles and the jeweller's receipt. | nothing |
| 3 | Sorry, it was 5 March, not 3 March. And it was my brother, not my cousin. | **superseded** date `2025-03-03` and party `cousin`; **corrected** issue → `My brother took my gold bangles …`; stored date `2025-03-05`, party `brother` |
| 4 | Which section of the Pakistan Penal Code applies, and what is the punishment? | stored act `Pakistan Penal Code` |

memory_read at turn 4: `issue: My brother took my gold bangles from inside my house in Hyderabad`, `date: 2025-03-05 (turn 3)`, `party: brother (turn 3)`, `place: inside my house`, `place: Hyderabad`. The wrong date and person are not shown.
Search hint adds `theft dwelling house` → retrieved `PPC-380` first; final answer cites **PPC-380** (theft in dwelling house).

### Example 3: a case where our memory still fails, and why
| Turn | User | memory_write |
| --- | --- | --- |
| 1 | My uncle let me use his car for my taxi business last month. | stored only party `uncle` |
| 2 | On 10 January 2025 the car was damaged in an accident while I was driving it. | stored issue `the car was damaged in an accident while I was driving it`, date `2025-01-10` |
| 3 | Now he says he never gave it to me and wants Rs 500,000. | stored money `Rs 500,000` |
| 4 | Was what happened between us a bailment, and am I responsible for the damage? | nothing |

memory_read at turn 4: issue (turn 2), date, money, party `uncle`. Retrieved `CA-148, CA-153, CA-164, CA-158, CA-151`; the answer cites CA-148 (definition of bailment).
**Why it fails:** the key fact of turn 1, that the uncle *handed over* the car for a purpose, is not stored as an issue, because the sentence has none of our legal words ("let me use" is not in the list). The model only sees "uncle" and cannot tell a bailment happened. Turn 3 contradicts turn 1 ("he never gave it to me"), but it has no correction word, so both versions are possible and neither is flagged. A rule-based extractor misses facts written in everyday words; an LLM extractor would catch these but costs extra tokens on every turn.
