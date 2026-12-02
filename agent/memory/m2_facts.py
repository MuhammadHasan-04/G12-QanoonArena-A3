"""M2: Structured fact memory (Group G12).

The bot keeps a small table of typed case facts that the USER gave, for example:

    {"type": "section", "value": "PPC-380",          "turn": 1, "score": 0.95}
    {"type": "place",   "value": "inside my house",   "turn": 1, "score": 0.70}
    {"type": "party",   "value": "neighbour",         "turn": 2, "score": 0.60}

write()  runs AFTER the bot answers (memory_write node). It reads only the user's message,
         extracts candidate facts with rules, scores them, drops weak ones, and handles
         corrections ("sorry, it was 5 March, not 3 March").
read()   runs BEFORE the bot answers (memory_read node). It ranks the active facts with
         score = relevance + recency + importance, fills the token budget with the best
         ones, and gives the retriever a hint (sections, issue, place) when the new
         message points back to earlier turns.

Extraction is rule-based (regular expressions and word lists): it costs no extra model
calls, so it adds no tokens or latency, and the same input always gives the same memory.
Never stored: retrieved documents, the bot's answer or citations, filler messages.

Knobs for the Step 5 memory-size experiment (environment variables):
    QA_M2_TOPK       most facts read back per message  (default 12)
    QA_M2_MAX_FACTS  most active facts kept per session (default 40)
"""
from __future__ import annotations

import math
import os
import re

from .base import Memory, MemoryRead

# ----------------------------------------------------------------------------- settings
# Importance of each fact type (0 to 1): how much it usually matters for a legal answer.
IMPORTANCE = {
    "section": 1.00,   # a section the user named, e.g. PPC-160
    "case":    0.95,   # a court case the user named
    "issue":   0.90,   # what happened / what the matter is about
    "act":     0.80,   # an Act the user named
    "date":    0.75,
    "place":   0.70,
    "money":   0.65,
    "party":   0.60,   # who is involved (neighbour, landlord, ...)
}
KEEP_THRESHOLD = 0.30          # candidates scoring below this are not stored
W_RELEVANCE, W_RECENCY, W_IMPORTANCE = 0.40, 0.20, 0.40   # Lecture 10 scoring weights
RECENCY_DECAY = 0.85           # recency = 0.85 ** (turns since the fact was stored)
SINGLE_VALUE = {"date", "place", "money"}   # a correction replaces the old value of these

# Act names the user may type -> corpus prefix
ACTS = [
    (r"pakistan penal code|penal code|\bppc\b", "PPC"),
    (r"code of civil procedure|civil procedure code|civil procedure|\bcpc\b", "CPC"),
    (r"specific relief act|specific relief|\bsra\b", "SRA"),
    (r"transfer of property act|transfer of property|\btpa\b", "TPA"),
    (r"limitation act|\blimitation\b", "LA"),
    (r"contract act|\bcontract act\b", "CA"),
    (r"arms act", "AA"),
]
ACT_NAMES = {"PPC": "Pakistan Penal Code", "CPC": "Code of Civil Procedure", "SRA": "Specific Relief Act",
             "TPA": "Transfer of Property Act", "LA": "Limitation Act", "CA": "Contract Act", "AA": "Arms Act"}

MONTHS = ("january february march april may june july august september october november december").split()
MONTH_RE = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"

PARTIES = ["business partner", "property dealer", "real estate agent", "commission agent"] + (
           "brother-in-law sister-in-law father-in-law mother-in-law son-in-law daughter-in-law "
           "neighbour neighbor brother sister cousin uncle aunt father mother son daughter "
           "husband wife friend landlord tenant employer employee boss manager contractor supplier dealer "
           "agent principal seller buyer purchaser vendor lender borrower partner client customer "
           "nephew niece relative relatives guard driver servant worker workers bank").split()
PARTIES.sort(key=len, reverse=True)       # match "business partner" before "partner"
PLACES = ("house home shop office plot land flat apartment room factory mill godown warehouse "
          "car bike motorbike street market village farm building store").split()
CITIES = ("karachi lahore islamabad rawalpindi hyderabad faisalabad peshawar quetta multan sukkur "
          "gujranwala sialkot larkana thatta sujawal").split()
CITY_NAMES = {c.title() for c in CITIES}

# Words that make a sentence a legal "issue" worth remembering.
LEGAL_TERMS = set((
    "stole stolen steal theft thief robbed robbery snatched took taken murder killed qatl hurt injured injury "
    "assault beat fight attacked threat threatened intimidation cheque bounced dishonoured fraud cheated cheating "
    "forged forgery contract agreement breach broke promise promised deliver delivered delivery lease rent rented "
    "tenant evict evicted eviction mortgage mortgaged loan debt owe owes dues sale sold sell bought buy purchase "
    "property plot land house possession trespass encroach weapon gun pistol rifle licence license arms agent "
    "commission lien goods bail suit court limitation time-barred injunction performance compensation damages "
    "advance paid payment refund salary wages dismissed fired gift gifted transfer transferred inherit inheritance "
    "will partition boundary jurisdiction marriage divorce khula custody accident damage damaged fire burnt "
    "kidnapped abducted missing defamation insult trust bailment pledge pawn surety guarantee indemnity "
    "lawyer advocate fir police complaint judgment decree appeal revision").split())

# Everyday words -> the legal words the Acts use. Added to the retrieval hint (not to the
# memory text) so the search finds the section even when the user never used its words.
LEGAL_TAGS = {
    "stole": "theft", "stolen": "theft", "steal": "theft", "took": "theft", "taken": "theft",
    "snatched": "theft robbery", "thief": "theft", "robbed": "robbery",
    "house": "dwelling house", "home": "dwelling house", "flat": "dwelling house",
    "killed": "qatl", "murder": "qatl-i-amd", "injured": "hurt", "beat": "hurt", "fight": "affray hurt",
    "cheque": "dishonestly issues cheque", "bounced": "dishonoured cheque", "cheated": "cheating",
    "fraud": "cheating dishonestly", "forged": "forgery", "threatened": "criminal intimidation",
    "rent": "lease", "rented": "lease", "tenant": "lease lessee", "landlord": "lessor",
    "evict": "eviction", "evicted": "eviction", "mortgaged": "mortgage", "advance": "earnest",
    "deliver": "performance of contract", "delivered": "performance", "broke": "breach",
    "promise": "contract", "agreement": "contract", "late": "time essence of contract",
    "gun": "arms", "pistol": "arms", "rifle": "arms", "licence": "licence", "license": "licence",
    "borrowed": "bailment", "lent": "bailment loan", "car": "bailment goods",
}
FILLER_PATTERNS = re.compile(
    r"^(please|thank|thanks|ok|okay|keep your answer|i also need the exact citation|this is for|"
    r"my supervisor asked|i have already talked|i still have some messages|a few people)", re.I)

CORRECTION_CUE = re.compile(
    r"\b(sorry|actually|correction|i meant|i mean|my mistake|mistake|i was wrong|not correct|"
    r"instead of|rather than|it was not|wasn't|was not)\b", re.I)
BACKREF_CUE = re.compile(
    r"\b(at the start|start|initial|initially|earlier|above|mentioned|first message|i told you|"
    r"i said|this section|that section|the section|this law|that law|the law|my matter|my case|"
    r"this case|that case|the agreement|this matter)\b", re.I)

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were "
            "which with what who whom whose shall any such may under i my me we our you your he she they "
            "his her their him them do did does can could would should will been being am not no yes".split())


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1}


_CORPUS = None


def _corpus():
    """Load the corpus once (used only to check that a section id really exists)."""
    global _CORPUS
    if _CORPUS is None:
        from harness.common import Corpus
        _CORPUS = Corpus()
    return _CORPUS


# ----------------------------------------------------------------------------- memory
class FactMemory(Memory):
    code = "M2"
    backend = None      # set by the agent; not used (extraction is rule-based)
    seed = 13

    def __init__(self, top_k: int | None = None, max_facts: int | None = None):
        self.top_k = top_k or int(os.environ.get("QA_M2_TOPK", 12))
        self.max_facts = max_facts or int(os.environ.get("QA_M2_MAX_FACTS", 40))
        self.facts: dict[str, list[dict]] = {}     # session_id -> list of fact records
        self.turn_now: dict[str, int] = {}         # session_id -> latest turn number seen

    # ---------------------------------------------------------------- reset
    def reset(self, session_id):
        self.facts[session_id] = []
        self.turn_now[session_id] = 0

    # ---------------------------------------------------------------- read
    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        active = [f for f in self.facts.get(session_id, []) if f["active"]]
        if not active:
            return MemoryRead()
        now = self.turn_now.get(session_id, 0) + 1          # the turn being answered
        q_tokens = _tokens(query)
        backref = bool(BACKREF_CUE.search(query))

        ranked = []
        for f in active:
            ranked.append((self._read_score(f, q_tokens, now, backref), f))
        ranked.sort(key=lambda x: (-x[0], x[1]["turn"]))
        ranked = ranked[: self.top_k]

        header = "Facts the user gave earlier (type: value, turn):"
        used = count_tokens(header) + 1
        lines, chosen = [], []
        for score, f in ranked:                              # best first, stop when budget is full
            line = f"- {f['type']}: {f['value']} (turn {f['turn']})"
            t = count_tokens(line) + 1
            if used + t > budget_tokens:
                break
            lines.append(line)
            chosen.append((score, f))
            used += t
        if not lines:
            return MemoryRead()

        doc_ids = [f["doc_id"] for _, f in chosen if f.get("doc_id")]
        items = [{"type": f["type"], "value": f["value"], "turn": f["turn"], "score": round(s, 3)}
                 for s, f in chosen]
        hint = self._retrieval_hint([f for _, f in chosen], query, backref)
        return MemoryRead(text=header + "\n" + "\n".join(lines), doc_ids=doc_ids, items=items,
                          retrieval_hint=hint)

    def _read_score(self, f: dict, q_tokens: set[str], now: int, backref: bool) -> float:
        """Lecture 10 memory score: w1*relevance + w2*recency + w3*importance."""
        f_tokens = _tokens(f["value"])
        overlap = len(f_tokens & q_tokens) / math.sqrt(max(1, len(f_tokens)))
        relevance = min(1.0, overlap)
        if backref and f["type"] in ("section", "issue", "case", "act"):
            relevance = max(relevance, 0.8)                   # "this section", "at the start" ...
        recency = RECENCY_DECAY ** max(0, now - f["turn"])
        return W_RELEVANCE * relevance + W_RECENCY * recency + W_IMPORTANCE * f["importance"]

    def _retrieval_hint(self, facts: list[dict], query: str, backref: bool) -> str:
        """Extra search words, only when the message needs earlier context.

        Built from: the sections the user named (as "PPC 380 Pakistan Penal Code"), the
        content words of the issue / case / place facts (each word once, skipping words
        already in the question), and the legal words from LEGAL_TAGS, written twice so
        they weigh more than the everyday words in the search.
        """
        query_has_section = bool(_find_sections(query, None))
        if not backref and query_has_section:
            return ""
        sections, words, tags = [], [], []
        seen = _tokens(query)
        for f in facts:
            if f["type"] == "section" and f.get("doc_id"):
                prefix, num = f["doc_id"].split("-", 1)
                sections.append(f"{prefix} {num} {ACT_NAMES.get(prefix, '')}")
            elif f["type"] == "place" and f["value"] in CITY_NAMES:
                continue                                   # city names match many judgments: skip
            elif f["type"] in ("issue", "case", "place", "act"):
                for w in _TOKEN.findall(f["value"].lower()):
                    if w not in _STOP and len(w) > 1 and w not in seen and w.title() not in CITY_NAMES:
                        seen.add(w)
                        words.append(w)
                    tag = LEGAL_TAGS.get(w)
                    if tag and tag not in tags:
                        tags.append(tag)
        return " ".join(sections + words + tags + tags)[:600]

    # ---------------------------------------------------------------- write
    def write(self, session_id, turn, user_msg, answer, state):
        """Store facts from the USER message only. `answer` and `state` are deliberately
        ignored: bot output and retrieved documents are never written to memory."""
        table = self.facts.setdefault(session_id, [])
        self.turn_now[session_id] = turn
        candidates = extract_facts(user_msg, turn, table)
        is_correction = bool(CORRECTION_CUE.search(user_msg))
        negated = _negated_values(user_msg) if is_correction else set()

        written = []
        # 1) Corrections: switch off old facts that the user now says are wrong.
        if is_correction:
            new_types = {c["type"] for c in candidates if not _is_negated(c["value"], negated)}
            for old in table:
                if not old["active"] or old["type"] == "issue":
                    continue
                wrong_value = _is_negated(old["value"], negated)
                replaced = old["type"] in new_types and (old["type"] in SINGLE_VALUE or wrong_value)
                if wrong_value or replaced:
                    old["active"] = False
                    old["superseded_turn"] = turn
                    written.append({"action": "superseded", "type": old["type"], "value": old["value"],
                                    "turn": old["turn"], "by_turn": turn})

            # An issue sentence that names the wrong party/place is rewritten with the new value.
            for old in table:
                if old["active"] and old["type"] == "issue":
                    for c in candidates:
                        if c["type"] in ("party", "place", "money") and not _is_negated(c["value"], negated):
                            for n in negated:
                                if len(n) > 3 and not n.startswith("-") and n in old["value"].lower():
                                    old["value"] = re.sub(re.escape(n), c["value"], old["value"], flags=re.I)
                                    written.append({"action": "corrected", "type": "issue",
                                                    "value": old["value"], "turn": old["turn"], "by_turn": turn})

        # 2) Score and keep the new facts.
        for c in candidates:
            if _is_negated(c["value"], negated):
                continue                                    # "... not 3 March": do not store 3 March
            if c["score"] < KEEP_THRESHOLD:
                continue
            dup = next((o for o in table if o["active"] and o["type"] == c["type"]
                        and o["value"].lower() == c["value"].lower()), None)
            if dup:                                         # same fact again: refresh, don't duplicate
                dup["turn"] = turn
                dup["score"] = max(dup["score"], c["score"])
                continue
            c["active"] = True
            c["correction"] = is_correction
            table.append(c)
            written.append({"action": "stored", "type": c["type"], "value": c["value"],
                            "turn": turn, "score": round(c["score"], 3)})

        # 3) Keep the table small: drop the weakest active facts beyond max_facts.
        active = [f for f in table if f["active"]]
        if len(active) > self.max_facts:
            for f in sorted(active, key=lambda f: (f["score"], f["turn"]))[: len(active) - self.max_facts]:
                f["active"] = False
                written.append({"action": "dropped", "type": f["type"], "value": f["value"], "turn": f["turn"]})
        return written


# ----------------------------------------------------------------------------- extraction
def _act_in(text: str) -> str | None:
    low = text.lower()
    for pattern, prefix in ACTS:
        if re.search(pattern, low):
            return prefix
    return None


def _find_sections(text: str, table: list[dict] | None) -> list[tuple[str, str]]:
    """Return (doc_id or '', shown value) for every section the text names."""
    found = []
    corpus = _corpus()
    # a) "PPC-160", "ppc 160", "TPA 53A", "489-F PPC" style
    for m in re.finditer(r"\b(PPC|CPC|SRA|TPA|LA|CA|AA)[\s\-.]*(\d{1,3}(?:-?[A-Za-z]{1,2})?)\b", text, re.I):
        doc_id = f"{m.group(1).upper()}-{m.group(2).upper().replace('-', '')}"
        if corpus.exists(doc_id):
            found.append((doc_id, doc_id))
    # b) "section 380 of the Pakistan Penal Code", "s. 54 Contract Act", "section 489-F"
    act_here = _act_in(text)
    act_before = None
    if table:
        acts = [f for f in table if f["type"] == "act" and f["active"]]
        act_before = acts[-1]["value_code"] if acts else None
    for m in re.finditer(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3}(?:-?[A-Za-z]{1,2})?)\b", text, re.I):
        num = m.group(1).upper().replace("-", "")
        after = text[m.end(): m.end() + 60]
        act = _act_in(after) or act_here or act_before
        if act and corpus.exists(f"{act}-{num}"):
            found.append((f"{act}-{num}", f"{act}-{num}"))
            continue
        options = [p for p in ACT_NAMES if corpus.exists(f"{p}-{num}")]
        if len(options) == 1:                               # only one Act has this section
            found.append((f"{options[0]}-{num}", f"{options[0]}-{num}"))
        else:
            found.append(("", f"section {num} (Act not stated)"))
    seen, out = set(), []
    for doc_id, value in found:
        if value not in seen:
            seen.add(value)
            out.append((doc_id, value))
    return out


def _find_dates(text: str, table: list[dict]) -> list[str]:
    out = []
    low = text.lower()
    year_before = None
    for f in reversed(table):
        if f["type"] == "date" and f["active"] and re.match(r"\d{4}", f["value"]):
            year_before = f["value"][:4]
            break

    def iso(d, mon, y):
        mi = next(i for i, name in enumerate(MONTHS, 1) if name.startswith(mon[:3]))
        return f"{y}-{mi:02d}-{int(d):02d}" if y else f"{mi:02d}-{int(d):02d} (year not stated)"

    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?\s+{MONTH_RE},?\s*(\d{{4}})?", low):
        out.append(iso(m.group(1), m.group(2), m.group(3) or year_before))
    for m in re.finditer(rf"\b{MONTH_RE}\s+(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?,?\s*(\d{{4}})?", low):
        out.append(iso(m.group(2), m.group(1), m.group(3) or year_before))
    for m in re.finditer(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b", low):
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if 1 <= mo <= 12 and 1 <= d <= 31:
            out.append(f"{y}-{mo:02d}-{d:02d}")
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", low):
        out.append(m.group(0))
    if not out:                                             # a bare year: "in 2019"
        for m in re.finditer(r"\b(?:in|since|from|of)\s+((?:19|20)\d{2})\b", low):
            out.append(m.group(1))
    return list(dict.fromkeys(out))


def _find_money(text: str) -> list[str]:
    pat = (r"(?:rs\.?|rupees|pkr|aed|usd|\$)\s*[\d,]+(?:\.\d+)?(?:\s*(?:lakh|lac|lakhs|crore|million|thousand))?"
           r"|[\d,]+(?:\.\d+)?\s*(?:lakh|lac|lakhs|crore|million|thousand)?\s*(?:rupees|rs\b|pkr|aed|usd|dollars)"
           r"|\b\d+(?:\.\d+)?\s*(?:lakh|lac|lakhs|crore)s?\b")
    return list(dict.fromkeys(m.group(0).strip() for m in re.finditer(pat, text, re.I)))


def _find_parties(text: str) -> list[str]:
    low = text.lower()
    out = []
    for p in PARTIES:
        m = re.search(rf"\b(?:my|our|the|a|his|her)\s+((?:former|ex-|elder|younger|old|new)\s+)?{re.escape(p)}s?\b", low)
        if m and not any(p in o for o in out):
            out.append(((m.group(1) or "") + p).strip())
    return out


def _find_places(text: str) -> list[str]:
    low = text.lower()
    out = []
    for m in re.finditer(rf"\b(inside|in|from|at|outside|near|of)\s+(?:my|our|the|his|her|a)\s+"
                         rf"((?:\w+\s+)?(?:{'|'.join(PLACES)}))\b", low):
        out.append(m.group(0) if m.group(1) in ("inside", "outside") else m.group(2))
    for c in CITIES:
        if re.search(rf"\b{c}\b", low):
            out.append(c.title())
    return list(dict.fromkeys(out))


def _find_cases(text: str) -> list[str]:
    out = []
    name = r"((?:[A-Z][\w.@&':]*)(?:\s+(?:[A-Z][\w.@&':]*|of|and|&|@))*)"
    for m in re.finditer(name + r"\s+(?:v\.|vs\.?|versus)\s+" + name, text):
        first = re.sub(r"^(?:In|The|About|Case|Regarding)\s+", "", m.group(1).strip())
        out.append(f"{first} v. {m.group(2).strip()}")
    for m in re.finditer(r"\bbetween\s+" + name.replace("|and|", "|") + r"\s+and\s+" + name, text):
        out.append(f"{m.group(1).strip()} v. {m.group(2).strip()}")
    for m in re.finditer(r"\b((?:civil revision|criminal appeal|cr\.?\s?appeal|first appeal|suit|c\.?p\.?|"
                         r"revision application|crl\.? acq\.? a\.?|j\.?m\.?)\s*(?:no\.?)?\s*\d+\s*/\s*\d{4})", text, re.I):
        out.append(m.group(1))
    return list(dict.fromkeys(out))


def _issue_sentences(text: str) -> list[tuple[str, float]]:
    """Sentences that describe the legal matter, with a 0-1 strength."""
    out = []
    m = re.search(r"\b(?:matter|issue|problem|question|case note|dispute)\s+(?:about|regarding|on|of|with|related to)\s+"
                  r"([^.?!]{3,140})", text, re.I)
    if m:
        out.append((m.group(1).strip(), 1.0))
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = sent.strip()
        if not s or s.endswith("?") or FILLER_PATTERNS.search(s):
            continue
        words = _TOKEN.findall(s.lower())
        hits = sum(1 for w in words if w in LEGAL_TERMS)
        if hits == 0:
            continue
        s = _strip_dates(" ".join(s.split()[:30])).rstrip(" .,")
        if any(s.lower() in o.lower() or o.lower() in s.lower() for o, _ in out):
            continue
        out.append((s, min(1.0, 0.5 + 0.2 * hits)))
    return out[:3]


def _strip_dates(s: str) -> str:
    """Dates are stored as their own facts, so remove them from issue text (keeps corrections simple)."""
    s = re.sub(rf"\b(?:on\s+)?\d{{1,2}}(?:st|nd|rd|th)?(?:\s+of)?\s+{MONTH_RE},?\s*(?:\d{{4}})?", "", s, flags=re.I)
    s = re.sub(rf"\b(?:on\s+)?{MONTH_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s*(?:\d{{4}})?", "", s, flags=re.I)
    s = re.sub(r"\b(?:on\s+)?\d{1,2}[./-]\d{1,2}[./-]\d{4}\b", "", s)
    return " ".join(s.split())


def normalise(text: str) -> str:
    """'Rs. 200' -> 'Rs 200' and 's. 54' -> 'section 54', so full stops do not split sentences."""
    text = re.sub(r"\b(?:Rs|rs|RS)\.\s*", "Rs ", text)
    text = re.sub(r"\bs\.\s*(?=\d)", "section ", text)
    return text


def extract_facts(user_msg: str, turn: int, table: list[dict]) -> list[dict]:
    """Turn one user message into scored candidate facts (nothing is stored here)."""
    user_msg = normalise(user_msg)
    cands: list[dict] = []

    def add(ftype, value, confidence, **extra):
        importance = IMPORTANCE[ftype]
        cands.append({"type": ftype, "value": value, "turn": turn, "importance": importance,
                      "score": round(importance * confidence, 3), **extra})

    for doc_id, value in _find_sections(user_msg, table):
        add("section", value, 1.0 if doc_id else 0.6, doc_id=doc_id or None)
    act = _act_in(user_msg)
    if act:
        add("act", ACT_NAMES[act], 1.0, value_code=act)
    for c in _find_cases(user_msg):
        add("case", c, 0.9)
    for s, strength in _issue_sentences(user_msg):
        add("issue", s, strength)
    for d in _find_dates(user_msg, table):
        add("date", d, 1.0 if re.match(r"\d{4}-\d{2}-\d{2}$", d) else 0.7)
    for p in _find_places(user_msg):
        add("place", p, 0.9)
    for mny in _find_money(user_msg):
        add("money", mny, 1.0)
    for p in _find_parties(user_msg):
        add("party", p, 0.9)
    return cands


def _negated_values(text: str) -> set[str]:
    """Values the user marks as wrong: "5 March, not 3 March" -> {"03-03 ..."}."""
    low = normalise(text).lower()
    neg = set()
    for m in re.finditer(r"\b(?:not|instead of|rather than|wasn't|was not)\s+(?:on\s+|in\s+|my\s+|the\s+|a\s+)?((?:[^,.;!?]|[.,](?=\d)){2,60})", low):
        chunk = m.group(1)
        for d in _find_dates(chunk, []):
            neg.add(d.lower())
        for p in _find_parties(chunk if re.match(r"(my|our|the|a)\s", chunk) else "my " + chunk):
            neg.add(p.lower())
        for pl in _find_places(chunk if re.match(r"(in|from|at|inside)\s", chunk) else "in my " + chunk):
            neg.add(pl.lower())
        for mny in _find_money(chunk):
            neg.add(mny.lower())
        for _, v in _find_sections(chunk, None):
            neg.add(v.lower())
    # A date in the "not ..." part may lack the year; match on day and month too.
    extra = set()
    for n in neg:
        mm = re.match(r"(\d{2})-(\d{2}) \(year not stated\)", n)
        if mm:
            extra.add(f"-{mm.group(1)}-{mm.group(2)}")
    return neg | extra


def _is_negated(value: str, negated: set[str]) -> bool:
    """True when the user said this value is wrong (exact match, or same day-month for dates)."""
    v = normalise(value).lower()
    if v in negated:
        return True
    return any(n.startswith("-") and v.endswith(n) for n in negated) or \
        any(len(n) > 3 and not n.startswith("-") and n in v for n in negated)
