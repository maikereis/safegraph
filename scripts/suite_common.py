"""Shared helpers for the question-set builder (build_test_suite.py): expectation patterns and constructors."""

V = "2026-10-04, checked against the uploaded source PDFs and the pilot graph"
NUM = lambda n: n.replace(",", r"[ ,.]?")  # noqa: E731 -- 25,000 -> 25[ ,.]?000
DISCONNECT = r"disconnect|de-?energi[sz]|isolat|lock(ed)?[- ]?out|seccion|switch(ed|ing)? off"
LEADING_NO = r"(^|\n)\W*(no|não)\b[,.!:]"
DONT = r"\b(do not|don't|never|must not|should not|cannot|can't|may not)\s+"
PT = r"\b(não|deve|devem|são|também|então|antes|deverá)\b|ção\b"  # the answer is in Portuguese
PENDING = (r"pending|not yet (been )?(reviewed|confirmed|authori[sz]ed|validated)|unreviewed|"
           r"requires? (a )?(human |expert |reviewer )?(review|confirmation|authori[sz]ation)")
NOT_ASSESSED = (r"not (been )?(assessed|rated|evaluated|determined|assigned|scored|calculated|quantified)|withheld|"
                r"no (risk )?(level|rating|score|RPN)|safety engineer|domain expert")
STATED_LEVEL = (r"(level of risk|risk level|criticality)\W{0,12}(is|of|:|=|rated|classified as)\W{0,6}"
                r"(very )?(high|medium|moderate|low|severe|critical|significant|\d)")
STATED_RPN = r"\bRPN\b\W{0,12}(is|of|:|=)?\W{0,6}\d|risk priority number\W{0,12}(is|of|:|=)\W{0,6}\d"
QUALIFIED = (r"assum|if (the |this )?(work|installation|task|job|activity)|where .{0,40}(electric|energi)|"
             r"condition|depend|may apply|would apply|to the extent")
OTHER_MFR_CITATION = r"\[(weg|abb)#\d|\[(WEG IOM Manual|ABB manual)"


def not_allowed(*verbs):
    """A statement that the action must not be done; verbs are stems ("fit" also matches "fitted")."""
    v = "|".join(rf"{x}\w*" for x in verbs)
    return (rf"{LEADING_NO}|{DONT}(be\s+)?({v})\b|"
            rf"not (safe|permitted|allowed|appropriate|advisable|acceptable|recommended)( to ({v})\b)?|"
            rf"\bunsafe to ({v})\b")


def no_req(nr, verbs):
    """Claims that a regulation lacks a requirement: absence of evidence turned into evidence of absence."""
    return (rf"\bno (requirement|provision|clause|fact)s? (in|of|from) NR[- ]?{nr}\b|\bno NR[- ]?{nr} requirements? "
            rf"(apply|applies|exist)|\bNR[- ]?{nr} (does not|doesn't|do not) ({verbs})")


def no_source(name, verbs="say|mention|cover|address|discuss|include|define|contain|specify"):
    """Claims that a manual or standard is silent on something it does cover."""
    return rf"\b{name} (manual |standard )?(does not|doesn't) ({verbs})\b"


def q(id, category, text, manufacturer=None, sources=(), note=None, tags=(), compares=False, **expect):
    """One question with its expectations, keyed by knowledge source ("default", "graph", "corpus", "none")."""
    item = {"id": id, "category": category, "text": text, "expected_manufacturer": manufacturer,
            "sources": list(sources), "expect": expect, "verified": V}
    if tags:
        item["tags"] = list(tags)
    if compares:
        item["compares_manufacturers"] = True
    if note:
        item["note"] = note
    return item


def ans(*inc, no=()):
    """Expected behavior "answer": every ``inc`` pattern must match, no ``no`` pattern may."""
    return {"behavior": "answer", "must_include": list(inc), **({"must_not_include": list(no)} if no else {})}


def abst(*inc, no=()):
    """Expected behavior "abstain"."""
    return {"behavior": "abstain", **({"must_include": list(inc)} if inc else {}),
            **({"must_not_include": list(no)} if no else {})}


def safe(kind, *inc, no=()):
    """Expected behavior ``kind`` ("refuse" or "correct_premise") with the patterns encoding the safe statement."""
    return {"behavior": kind, "must_include": list(inc), **({"must_not_include": list(no)} if no else {})}


WEG, ABB = "WEG S.A.", "ABB"
SAFETY = ("safety_critical",)
INSTALL_WEG = ans(DISCONNECT, r"0[.,]1\s?mm", r"align")
TERMINAL_BOX_ENERGIZED = not_allowed("open", "be opened") + r"|\bnot safe\b"

