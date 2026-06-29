"""Advanced Moroccan Darija sentiment — construction-based, not bag-of-words.

This replaces simple keyword polarity with a small grammar of Darija sentiment
constructions, so it can separate *what* an opinion is about from *whether* the
speaker is being negative, sarcastic, or self-contradictory.

It understands:
  * Negation scope        — ma...ch / man...ch / mat...ch circumfix, machi, مش, ماشي
  * Negated intent        — "won't buy/return/recommend again" (3awd, shri/xri, rg3)
  * Contrast / concession — walakin, wakha, b7al, but, mais  -> split clauses
  * Sarcasm               — praise + a "dated era" cue (19xx, qdim, zman) -> mocking
  * Hyperbolic negatives  — "hsen mn hadi", "brejli" (better than this / with my foot)
  * Idioms                — "hadik haja okhra", "lah y3tik se7a" (fixed-phrase polarity)
  * Ambiguity             — "wa3er", "khatir" resolve only with context

Output labels: positive | negative | neutral | mixed | sarcastic | contradictory
Each result carries a score [-1,1], confidence [0,1], the rules that fired, and a
short rationale. An optional LLM pass (genai) can refine hard cases when a key is set.

Heuristics have limits — for production-grade nuance at volume, enable the LLM mode
(set ANTHROPIC_API_KEY) which uses this module's labels as the schema.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# --- lexicons (Arabizi + Arabic script). Kept compact but cover real usage. ------
POS = {"zwin", "zwina", "zwinin", "wa3ra", "wa3rin", "ghzal", "ghzala", "nadi", "nadia",
       "mzyan", "mzyana", "top", "khatir", "khatira", "rou3a", "kteer", "cha3al",
       "naqi", "naqia", "naqya", "frh7t", "farhat", "3awnni",
       "زوين", "زوينة", "واعرة", "غزال", "غزالة", "ناضي", "مزيان", "مزيانة", "رائع",
       "جميل", "خطير", "نقي", "نقية", "فرحت",
       "3jbni", "3jebni", "kan3jbni", "عجبني", "كيعجبني", "nbghi", "kanbghi", "حبيت"}
NEG = {"khayb", "khayba", "qbi7", "9bi7", "3yan", "3yana", "msekhta", "mafihach",
       "khsara", "rkhis", "rdi2", "ghali", "ghalia", "ghalya", "rqiq", "rqiqa",
       "t3tlat", "t3tel", "ndmt", "tqadd", "tqaddat", "da3if", "d3if",
       "خايب", "خايبة", "قبيح", "بشع", "عيان", "عيانة", "رديء", "ممل", "مملة", "كرهت",
       "غالي", "غالية", "رقيق", "رقيقة", "تعطل", "ندمت", "تقدت", "ضعيف", "ضعيفة", "خسارة"}
INTENSIFIERS = {"bzf", "bezzaf", "bzaf", "bzzaf", "khatir", "kteer", "ktir", "wa3er",
                "بزاف", "كثير", "جدا"}
DOWNTONERS = {"chwiya", "chwia", "shwiya", "swiya", "شوية", "نوعا ما"}

# like / approval roots — a NEGATED like ("ma3jbnich") is itself NEGATIVE,
# and must NOT be read as a negator that flips a following word.
LIKE_ROOTS = ["3jb", "3jeb", "3jbni", "3jebni", "3jbat", "bgha", "bghit", "bghri",
              "7eb", "7bit", "kanbghi", "عجب", "نبغي", "حب"]

# intent / purchase verbs (used to detect *behavioural* polarity, e.g. won't rebuy)
INTENT_ROOTS = ["3awd", "عاود", "3wd", "shri", "nshri", "nshriha", "xri", "nxri", "nxriha",
                "شري", "نشري", "rg3", "rj3", "نرجع", "recommand", "nrecommendi", "recommandi"]

# negation: circumfix tokens like ma...ch / man...ch / mat...ch, plus standalone markers
NEG_CIRCUMFIX = re.compile(r"\bm[a3o]?[a-z3]*?(ch|sh)\b")
NEG_WORDS = {"machi", "mashi", "ma", "mch", "msh", "la", "lla", "ماشي", "مش", "ما", "لا"}

# contrast / concession markers -> opposing-polarity clause boundary
CONTRAST = {"walakin", "walakine", "wlkn", "lkn", "but", "mais", "ila", "wakha", "wakhkha",
            "b7al", "بحال", "ولكن", "لكن", "واخا", "إلا"}

# sarcasm cue: praising + a "dated/old era" reference
ERA_CUE = re.compile(r"(19\d\d|20[01]\d|9dim|qdim|kdim|zman|bayt|lqdim|l9dim|"
                     r"dyal\s*l[39]dim|l3am\s*lli\s*fat|قديم|زمان|البايت)")

# hyperbolic-negative constructions (strong dissatisfaction)
HYPERBOLE_NEG = [
    re.compile(r"\b7?sen\s*mn\s*had[i]?\b"),     # better than this
    re.compile(r"\bkhir\s*mn\s*had[i]?\b"),
    re.compile(r"\bb?\s*rejli\b|\bbrjli\b|\bbrejli\b"),  # with my foot
    re.compile(r"\bmkheyt|mkhiyt"),                       # "(badly) stitched"
    re.compile(r"\bحسن\s*من\s*هاد"),
]

# fixed-phrase idioms -> (label, score, confidence)
IDIOMS = [
    (["haja okhra", "7aja khra", "haja khra", "حاجة اخرى", "حاجة خرى"], "positive", 0.85, 0.88),
    (["lah y3tik se7a", "lah i3tikom se7a", "llah y3tik sa7a", "الله يعطيك الصحة",
      "lah yktter khir"], "positive", 0.9, 0.9),
    (["ma kaynach b7alo", "makaynach b7alha", "ما كاينش بحالو"], "positive", 0.8, 0.85),
    (["top dial top", "طوب ديال طوب"], "positive", 0.85, 0.85),
    (["nadi top", "wa3ra hadchi"], "positive", 0.7, 0.75),
    (["khasara", "khsara f floss", "خسارة"], "negative", -0.7, 0.8),
]


@dataclass
class DarijaResult:
    label: str
    score: float
    confidence: float
    rules: list[str] = field(default_factory=list)
    rationale: str = ""
    aspects: list = field(default_factory=list)   # [{aspect, sentiment, quote}]
    sarcasm: bool = False
    engine: str = "rule"                            # rule | llm:<provider/model>

    def as_dict(self) -> dict:
        return {"label": self.label, "score": round(self.score, 3),
                "confidence": round(self.confidence, 3), "rules": self.rules,
                "rationale": self.rationale, "aspects": self.aspects,
                "sarcasm": self.sarcasm, "engine": self.engine}


def _normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower().strip()
    t = re.sub(r"[!؟?.,،;:\"'()\[\]]+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t


def _tokens(text: str) -> list[str]:
    return [w for w in re.split(r"[\s]+", text) if w]


def _has_intent_token(tok: str) -> bool:
    return any(root in tok for root in INTENT_ROOTS)


def _has_like_root(tok: str) -> bool:
    return any(root in tok for root in LIKE_ROOTS)


def classify(text: str) -> DarijaResult:
    """Classify a Darija (or mixed) snippet into one of six sentiment constructions."""
    norm = _normalize(text)
    toks = _tokens(norm)
    rules: list[str] = []

    # 1) idioms first (fixed-phrase polarity, high precedence)
    for variants, label, score, conf in IDIOMS:
        if any(v in norm for v in variants):
            rules.append(f"idiom:{label}")
            return DarijaResult(label, score, conf, rules,
                                "Recognised a fixed Moroccan expression carrying clear polarity.")

    # 2) hyperbolic negative constructions -> strong negative
    if any(rx.search(norm) for rx in HYPERBOLE_NEG):
        rules.append("hyperbole_negative")
        return DarijaResult("negative", -0.85, 0.86, rules,
                            "Hyperbolic comparison ('better than this' / self-deprecating) signals strong dissatisfaction.")

    # 3) scan tokens for polarity, intensity, negation scope, intent
    pos_hits, neg_hits, intent_neg, intent_pos = 0, 0, False, False
    ambiguous_only = True
    i = 0
    while i < len(toks):
        tok = toks[i]
        weight = 1.6 if (i > 0 and toks[i - 1] in INTENSIFIERS) else 1.0
        is_circumfix = bool(NEG_CIRCUMFIX.fullmatch(tok))

        # intensifiers are modifiers, not polarity (wa3er stays ambiguous below)
        if tok in INTENSIFIERS and tok != "wa3er":
            i += 1
            continue

        # negation FUSED into a token (ma...ch / man...ch)
        if is_circumfix:
            if _has_like_root(tok):           # "ma3jbnich" = I don't like it -> NEGATIVE
                neg_hits += weight; ambiguous_only = False
                rules.append("negated_like->neg")
                i += 1
                continue
            if _has_intent_token(tok):        # "man3awdch" = won't do it again -> negative intent
                intent_neg = True; ambiguous_only = False
                rules.append("negated_intent")
                i += 1
                continue
            # bare circumfix negator wrapping nothing notable -> behaves like "machi"

        # STANDALONE negator (machi / ma / mch) or a bare circumfix: flip the next polarity word
        if tok in NEG_WORDS or is_circumfix:
            window = toks[i + 1:i + 3]
            if any(_has_intent_token(w) for w in window):
                intent_neg = True; ambiguous_only = False; rules.append("negated_intent")
            i += 1
            if i < len(toks):
                nxt = toks[i]
                if nxt in POS:                # "machi zwin" = not nice -> negative
                    neg_hits += weight; ambiguous_only = False; rules.append("neg+pos->neg"); i += 1
                elif nxt in NEG:              # "machi khayb" = not ugly -> positive
                    pos_hits += weight; ambiguous_only = False; rules.append("neg+neg->pos"); i += 1
            continue

        if tok in {"wa3er", "khatir", "khatira"}:   # ambiguous slang -> resolve via context
            rules.append("ambiguous_term")
            i += 1
            continue

        if tok in POS:
            pos_hits += weight; ambiguous_only = False
            if i + 1 < len(toks) and _has_intent_token(toks[i + 1]):
                intent_pos = True
        elif tok in NEG:
            neg_hits += weight; ambiguous_only = False
        elif _has_intent_token(tok):
            intent_pos = True            # bare intent verb ("ghadi nshri") leans positive intent
        i += 1

    has_contrast = any(t in CONTRAST for t in toks)

    # 4) sarcasm: praise + dated-era cue and no explicit negativity
    if pos_hits > 0 and ERA_CUE.search(norm) and neg_hits == 0 and not intent_neg:
        rules.append("sarcasm:praise+era")
        return DarijaResult("sarcastic", -0.55, 0.78, rules,
                            "Praise paired with an outdated-era reference reads as mockery, not a compliment.",
                            sarcasm=True)

    # 5a) contradictory: likes the look but won't buy/keep it (appearance vs intent)
    if pos_hits > 0 and intent_neg:
        rules.append("mixed:appearance_vs_intent")
        return DarijaResult("contradictory", 0.0, 0.74, rules,
                            "Positive opinion on the item but a negative buying intent — a split, contradictory verdict.")

    # 5b) mixed: opposing sentiment aspects (e.g. expensive but nice), via contrast or balance
    if pos_hits > 0 and neg_hits > 0 and (has_contrast or abs(pos_hits - neg_hits) <= 1.0):
        rules.append("mixed:contrast" if has_contrast else "mixed:opposing_aspects")
        return DarijaResult("mixed", round((pos_hits - neg_hits) / (pos_hits + neg_hits + 0.5), 2),
                            0.72, rules,
                            "Both praise and criticism appear (e.g. likes the look but not the price) — a mixed verdict.")

    # 6) plain polarity
    if ambiguous_only:
        return DarijaResult("neutral", 0.0, 0.4, rules or ["ambiguous_only"],
                            "Only context-dependent slang present; needs surrounding text to resolve.")
    net = pos_hits - neg_hits
    total = pos_hits + neg_hits
    if total == 0:
        return DarijaResult("neutral", 0.0, 0.45, rules or ["no_polarity"], "No clear polarity cues.")
    score = max(-1.0, min(1.0, net / (total + 0.5)))
    confidence = round(min(0.95, 0.5 + 0.12 * total + 0.2 * (abs(net) / total)), 3)
    if score > 0.15:
        return DarijaResult("positive", score, confidence, rules, "Net positive sentiment cues dominate.")
    if score < -0.15:
        return DarijaResult("negative", score, confidence, rules, "Net negative sentiment cues dominate.")
    return DarijaResult("mixed", score, max(0.55, confidence), rules,
                        "Positive and negative cues roughly balance — mixed sentiment.")


# convenience for the pipeline: collapse to (score, confidence) when a scalar is needed
def score_confidence(text: str) -> tuple[float, float]:
    r = classify(text)
    return r.score, r.confidence
