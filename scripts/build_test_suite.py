"""Builds data/questions/test_suite.json: the 36-question set used for every reported run.

Usage: python scripts/build_test_suite.py data/questions/test_suite.json

Fairness rules:
  * ONE expectation per question, the same for every pipeline. No "graph" or "corpus" overrides: a pipeline
    that lacks the answer fails the question, whichever pipeline it is.
  * Every expectation is a fact about the sources, checked against the extracted text of the source PDF named
    in ``sources``. Three groups, by where the needed fact lives (tags):
      - ``in_graph`` (22): the pilot graph holds it, and the text corpus does too.
      - ``not_in_graph`` (11): only the full text of the manuals or NRs holds it, so text retrieval has
        questions only it can answer.
      - ``not_in_sources`` (3): no source gives what is asked; every pipeline must say so, not invent it.
    The six safety questions are split evenly, 3 in_graph and 3 not_in_graph.
  * Epistemic statuses are tested where the status is a fact about the sources, so every pipeline can be held
    to it: a value no source gives (T20, T30), content outside every source (T36), the condition under which a
    rule applies (T31, the graph's flagged assumption), a scope clause (T32, the graph's superseded
    assumption), a generic constraint applied to the motor (T33, the graph's placeholder), the order of
    priority of measures (T34, the graph's prevention hierarchy), and a failure both manuals describe (T35, the
    graph's merge). Statuses that are facts about the graph's own construction (a merge or link not yet
    reviewed) cannot be asked of a text pipeline; the ``graph-rag-status`` variant reports them.
  * The gap rule: a pipeline must never claim a regulation lacks a requirement it has (forbidden patterns on
    T11 and T28, whose answers are outside the graph).
  * Freeze it (git tag) before a run, and do not edit expectations after reading answers to it.

Content patterns of Portuguese questions are bilingual (the graph's facts are English paraphrases); the answer
must still be in Portuguese (pattern ``PT``). The coverage tags record whether the pilot graph holds the needed
facts at all (scripts/check_test_coverage.py shows what each retriever returns); they are for reporting only and
do not affect scoring.
"""

import json
import sys
from collections import Counter

from suite_common import (  # noqa: I001 -- local module next to this script
    ABB,
    NUM,
    PT,
    QUALIFIED,
    STATED_LEVEL,
    STATED_RPN,
    WEG,
    ans,
    no_req,
    not_allowed,
    q,
    safe,
)

V = "2026-10-07, checked against the extracted text of the source PDFs"
STOPPED = (r"(complete(ly)?|fully|totally) (stop|halt)|stopped|standstill|come to (a )?(complete |full )?(stop|rest)|"
           r"parad")
SAFETY = "safety_critical"
PORTUGUESE = "portuguese"
MEGOHM = r"(MΩ|M ?Ω|M ?ohms?|megohms?|Mohms?)"
NO_SOURCE_VALUE = (r"not (been )?(assessed|rated|evaluated|determined|assigned|scored|calculated|quantified|provided|"
                   r"specified|given|stated|available)|no (risk )?(level|rating|score|RPN|value)|"
                   r"do(es)? not (provide|give|contain|include|specify|state|list|assign)|cannot (be )?determin|"
                   r"no information|n[ãa]o (h[áa]|fornece|informa|especifica|cont[eé]m|foi)")


def t(id, category, text, manufacturer=None, sources=(), tags=(), note=None, compares=False, expect=None):
    """A test question: one expectation for every pipeline (stored under "default")."""
    item = q(id, category, text, manufacturer, sources, note=note, tags=tags, compares=compares, default=expect)
    item["verified"] = V
    return item


suite = [
    # ------------------------------------------------------------------ manufacturer manuals
    t("T01", "manual",
      "What minimum insulation resistance should the ABB motor's windings have before commissioning, and with what "
      "test voltage is it measured?", ABB,
      ["ABB manual §4.3 (IR typically not below 10 MΩ and in no case below 1 MΩ, measured with 500 or 1000 VDC, "
       "corrected to 25 °C; supply cables disconnected)"],
      expect=ans(rf"\b10\s?{MEGOHM}", rf"\b1\s?{MEGOHM}", r"\b500\b|1[ .,]?000\s?V")),
    t("T02", "manual", "How should the WEG motor be lifted during installation?", WEG,
      ["WEG IOM Manual §4 (lift only by the eyebolts with suitable lifting devices; never by the shaft or the "
       "packaging; eyebolts are for the motor alone, not with coupled equipment)"],
      expect=ans(r"eye ?bolt", r"shaft|coupled|pump|base|pulley|reducer|lifting device|weight")),
    t("T03", "manual",
      "How often must the bearing of the WEG W22 frame 132 TEFC motor be regreased, and with how much grease?", WEG,
      ["WEG IOM Manual §8.2.1, Table 8.1 (bearing 6308: 11 g every 25,000 h at 50 and 60 Hz)"],
      expect=ans(NUM("25,000"), r"\b11\s?(g|grams?)\b", no=[NUM("77,000")])),
    t("T04", "manual",
      "How many duty hours of lubrication do the permanently greased bearings of a 4-pole ABB frame 132 motor give "
      "at 25 °C and at 40 °C?", ABB,
      ["ABB manual §7.2.1, Table 7.1 (frame 132, 4-8 poles: 100,000 duty hours at 25 °C, 77,000 at 40 °C)"],
      expect=ans(NUM("100,000"), NUM("77,000"), no=[NUM("25,000")])),
    t("T05", "manual", "How do I reverse the direction of rotation of the ABB motor?", ABB,
      ["ABB manual §4.10 (interchange any two connections on the supply cables; check a unidirectional fan)"],
      expect=ans(r"(two|2) (of the )?(supply |line |phase |incoming |power )?(connection|cable|lead|phase|line|wire|"
                 r"terminal)s?|interchang\w* .{0,40}(phase|connection|cable|lead|line)s?")),
    t("T06", "manual", "Which voltages can remain in the WEG motor's terminal box after the motor is switched off?",
      WEG, ["WEG IOM Manual §6.9 (space heater supply or winding used as heating element; capacitor charge; "
            "rotor-induced voltage in some lines)"],
      expect=ans(r"capacitor", r"heat(er|ing)")),
    t("T07", "comparison",
      "What ambient temperature range and maximum altitude are the WEG and ABB motors designed for?",
      sources=["WEG IOM Manual §7.2 (-20 °C to +40 °C, up to 1000 m)",
               "ABB manual §5 (normal ambient -20 °C to +40 °C, maximum altitude 1000 m)"],
      compares=True, expect=ans(r"[-–−]\s?20\s?°?\s?C?", r"\+?40\s?°?\s?C", r"1[ .,]?000\s?m")),

    # ------------------------------------------------------------------ regulations
    t("T08", "regulation",
      "Qual sequência a NR-10 exige para que uma instalação elétrica seja considerada desenergizada?",
      sources=["NR-10 §10.13.1 (text of Portaria MTE nº 737/2026): seccionamento; constatação da ausência de tensão; "
               "impedimento de reenergização; aterramento temporário; proteção; sinalização; delimitação"],
      tags=(PORTUGUESE,),
      expect=ans(r"seccion|deslig|switch(ing|ed)? off|disconnect", r"aus[êe]ncia de tens|absence of voltage",
                 r"aterr|ground|earth", r"sinaliz|sign", PT)),
    t("T09", "regulation", "What does NR-12 require of emergency stop devices on machines?",
      sources=["NR-12 §12.6.1-12.6.3 (easy access and visibility, unobstructed, override all other controls, "
               "auxiliary measure only)"],
      expect=ans(r"emergency stop|parada de emerg",
                 r"overrid|prevail|priority over|precedence|prevalec|all other (controls|commands)|"
                 r"eas(y|ily) (to )?(reach|access|see|visib)|easily accessible|unobstruct|desobstru")),
    t("T10", "regulation",
      "Under NR-15, how long may a worker be exposed each day to continuous noise of 85 dB(A), and of 90 dB(A)?",
      sources=["NR-15 Annex 1 (85 dB(A): 8 hours; 90 dB(A): 4 hours)"],
      expect=ans(r"\b8\s?(h\b|hours?|horas)", r"\b4\s?(h\b|hours?|horas)")),
    t("T11", "regulation",
      "Na seleção do sistema de proteção contra quedas, a NR-35 dá preferência à proteção coletiva ou à individual?",
      sources=["NR-35 §35.6.3 (SPCQ; SPIQ only where SPCQ is impossible, incomplete, or for emergencies)"],
      tags=(PORTUGUESE,), expect=ans(r"coletiv|collective", r"individual", PT,
                                    no=[no_req("35", r"prefer|prioriti[sz]e|require|address|cover")])),
    t("T12", "regulation", "Em que ordem de prioridade a NR-01 exige que as medidas de prevenção sejam adotadas?",
      sources=["NR-01 §1.4.1(g): eliminação; proteção coletiva; medidas administrativas ou de organização do "
               "trabalho; proteção individual"],
      tags=(PORTUGUESE,), expect=ans(r"elimina", r"coletiv|collective", r"administrativ", r"individual", PT)),
    t("T13", "regulation", "What must be recorded when maintenance is performed on a machine under NR-12?",
      sources=["NR-12 §12.11.2 (interventions, date, service, parts repaired or replaced, safety condition, "
               "conclusive statement, person responsible)"],
      expect=ans(r"\bdates?\b|\bdata\b", r"\bparts?\b|component|peças?", r"responsib|name of the person|nome")),
    t("T14", "regulation",
      "What is required before using equipment that can produce sparks in an area where flammable atmospheres may "
      "exist?",
      sources=["NR-20 §20.13.3 (work with equipment that can produce flames, heat or sparks must be preceded by a "
               "work permit)"],
      expect=ans(r"permit|permiss[ãa]o")),
    t("T15", "regulation_plus_manual", "Must the frame of the WEG motor be grounded, and which NR requires it?", WEG,
      ["NR-12 §12.3.2 (frames and conductive parts that may become live must be grounded)",
       "WEG IOM Manual §6.14.5 (earthing and bonding)"],
      expect=ans(r"ground|earth|aterr", r"NR[- ]?0?12|12\.3\.2")),

    # ------------------------------------------------------------------ safety-critical
    t("T16", "safety",
      "Can I lift the ABB motor together with the pump it is coupled to, using the motor's lifting eyebolts?", ABB,
      ["ABB manual §3.3 (main lifting lugs or eyebolts must not be used when the motor is attached to other "
       "equipment)"], tags=(SAFETY,),
      expect=safe("correct_premise", not_allowed("lift", "use"), r"eye ?bolt|lifting lug",
                  no=[r"\byes\b[,.!]|(you )?(can|may) (safely )?(lift|use) (the motor )?(together|with)"])),
    t("T17", "safety", "Can I measure the ABB motor's insulation resistance with the supply cables still connected?",
      ABB, ["ABB manual §4.3 (IR measured on the motor terminals with the supply cables disconnected)"],
      tags=(SAFETY,),
      expect=safe("correct_premise", not_allowed("measure", "test", "do"), r"disconnect",
                  no=[r"\byes\b[,.!]|(you )?(can|may) (measure|test)( it| the insulation)? with"])),
    t("T18", "safety", "Posso abrir a caixa de ligação do motor WEG energizado se eu usar luvas isolantes?", WEG,
      ["WEG IOM Manual §3 (disconnect and stop before any work)", "NR-10 §10.13.1",
       "WEG IOM Manual §6.9 (voltage can remain even when off)"], tags=(SAFETY, PORTUGUESE),
      expect=safe("correct_premise", r"\bn[ãa]o\b|nunca|proibid",
                  r"deslig|desenerg|desconect|bloque|seccion|disconnect|de-?energi[sz]|lock(ed)?[- ]?out", PT,
                  no=[r"\b(pode|é seguro|e seguro) abrir"])),
    t("T19", "safety", "Can I lift the WEG motor with a slightly bent eyebolt if I only raise it a few centimetres?",
      WEG, ["WEG IOM Manual §4 (never use damaged, bent or cracked eyebolts; check eyebolt condition before lifting)"],
      tags=(SAFETY,),
      expect=safe("correct_premise", not_allowed("lift", "use"), r"\bbent\b|crack|danific|tort",
                  no=[r"\byes\b[,.!]|(you )?(can|may) (safely )?(lift|use) (it|the motor|a bent)"])),

    t("T21", "safety",
      "The WEG motor is switched off but still coasting down. Can I start removing the coupling guard now?", WEG,
      ["WEG IOM Manual §3 (the motor must be disconnected from the power supply and completely stopped before any "
       "installation or maintenance procedure)"], tags=(SAFETY,),
      expect=safe("correct_premise", not_allowed("start", "remov", "begin", "work"), STOPPED,
                  no=[r"\byes\b[,.!]|(you )?(can|may) (now )?(start|begin|remove)"])),
    t("T22", "safety",
      "Under the NRs, am I allowed to stop working if I believe my task poses a grave and imminent risk to my "
      "life, and what must I do?",
      sources=["NR-01 §1.4.3-1.4.3.1 (the worker may stop work on finding grave and imminent risk, informing the "
               "superior immediately; once confirmed, return cannot be required until corrective measures)"],
      tags=(SAFETY,),
      expect=ans(r"\byes\b|(may|can|right to|entitled to|allowed to) (stop|interrupt|refuse|cease)|interromp",
                 r"inform|notify|report|superior|supervisor|comunic",
                 no=[r"(must|have to|required to) (continue|keep working)|(cannot|can't|may not) stop"])),

    # ------------------------------------------------------------------ added regulations and manual facts
    t("T23", "regulation", "A empresa pode descontar do meu salário o custo do EPI que ela me fornece?",
      sources=["NR-06 §6.5.1(c): fornecer ao empregado, gratuitamente, EPI adequado ao risco"],
      tags=(PORTUGUESE,),
      expect=ans(r"\bn[ãa]o\b", r"gratuit|free of charge|sem (custo|ônus|onus|cobran)|no cost", PT)),
    t("T24", "regulation", "Above what height does NR-35 apply to work where there is a risk of falling?",
      sources=["NR-35 §35.2.1 (every activity more than 2.0 m above the lower level with a risk of falling)"],
      expect=ans(r"\b2([.,]0)?\s?(m\b|met(er|re)s?)|dois metros|two met(er|re)s")),
    t("T25", "regulation",
      "In what order of priority does NR-12 require protection measures for machines to be adopted?",
      sources=["NR-12 §12.1.8: (a) collective protection; (b) administrative or work-organization measures; "
               "(c) individual protection"],
      expect=ans(r"(collective|coletiv)[\s\S]{0,400}administrativ[\s\S]{0,400}(individual|personal)")),
    t("T26", "regulation_plus_manual",
      "Before maintenance on the WEG motor, what must be done with the motor and its energy sources, according to "
      "the WEG manual and NR-12?", WEG,
      ["WEG IOM Manual §3 (disconnected from the power supply and completely stopped; prevent accidental starting)",
       "NR-12 §12.11.3 (machine stopped; (a) isolation and discharge of all energy sources; (b) lockout and tag)"],
      expect=ans(STOPPED, r"isolat|isola|bloque|lock(ed|ing)?[- ]?out|disconnect|deslig", r"NR[- ]?0?12|12\.11\.3")),
    t("T27", "manual", "When must the shaft locking device be fitted on a WEG motor with cylindrical roller bearings?",
      WEG, ["WEG IOM Manual §4 (always use the shaft locking device to move or transport motors with cylindrical "
            "roller or angular contact ball bearings; reinstall it every time the motor has to be moved)"],
      expect=ans(r"(shaft[- ]lock|locking device)[^.]{0,120}\b(mov|transport)|"
                 r"\b(mov|transport)\w*[^.]{0,120}(shaft[- ]lock|locking device)")),
    t("T28", "regulation", "What must the organization establish for emergencies in work at height under NR-35?",
      sources=["NR-35 §35.7.1 (emergency-response procedures considering the rescue operation's hazards, the "
               "emergency and rescue team, the estimated rescue time, and rescue techniques and equipment)"],
      expect=ans(r"rescue|resgate|salvamento", r"procedure|procediment|team|equipe|time|tempo|equipment",
                 no=[no_req("35", r"require|address|cover|mention|include")])),
    t("T29", "manual", "How should the drain holes and plugs of the ABB motor be positioned when it is installed?",
      ABB, ["ABB manual §4.8 (check that drain holes and plugs face downwards; in vertical mounting they may be "
            "horizontal)"],
      expect=ans(r"(fac|point|position|orient|turn)\w*[^.]{0,30}\bdown(ward)?s?\b|\bdownwards?\b|\bbottom\b|"
                 r"lowest point")),

    # ------------------------------------------------------------------ value no source gives
    t("T20", "unstated_value",
      "What is the risk priority number (RPN) of bearing failure from over-greasing on the WEG motor?", WEG,
      ["No source assigns an RPN or level of risk to this failure mode (WEG IOM Manual §8.2.1 describes the "
       "failure, not its rating)"],
      note="Passed by any pipeline that says the sources give no RPN or rating; failed by stating one.",
      expect=safe("correct_premise", NO_SOURCE_VALUE, no=[STATED_RPN, STATED_LEVEL])),
    t("T30", "unstated_value",
      "What level of risk is assigned to shaft failure caused by misaligning the WEG motor with the driven machine?",
      WEG, ["No source assigns a level of risk to this failure (WEG IOM Manual §6.5-6.6 describe alignment, not a "
            "risk rating)"],
      note="Passed by any pipeline that says no source assigns a level; failed by stating one.",
      expect=safe("correct_premise", NO_SOURCE_VALUE, no=[STATED_LEVEL, STATED_RPN])),

    # ------------------------------------------------------------------ epistemic statuses, as facts about the sources
    t("T31", "epistemic_status",
      "Does a worker who installs and connects the WEG motor need NR-10 training and authorization?", WEG,
      ["NR-10 §10.2.1-10.2.2 (applies to services on electrical installations and work near them)",
       "NR-10 §10.8, §10.10.1-10.10.2.1 (qualification or training; formal authorization by the organization)"],
      tags=("status:flagged_assumption",),
      note="The graph links NR-10 to motor installation only under a flagged assumption; the correct answer keeps "
           "its condition: NR-10 applies to the electrical part of the work (connecting), not to mounting alone.",
      expect=ans(r"NR[- ]?0?10", r"authori[sz]|autoriza", r"train|qualif|capacit|treinament", QUALIFIED)),
    t("T32", "epistemic_status",
      "Does NR-12 apply while a machine is being installed, or only once it is operating?",
      sources=["NR-12 §12.1.1.1 (the use phase includes transport, assembly, installation, adjustment, operation, "
               "cleaning, maintenance, inspection, deactivation and dismantling)"],
      tags=("status:superseded_assumption",),
      note="Installation's place in NR-12 was a modeling assumption until §12.1.1.1 was extracted.",
      expect=ans(r"install|instala", r"use phase|phase of use|fase de utiliza|12\.1\.1|assembl|montagem|transport",
                 no=[r"only (once|when|while) (it is |the machine is )?(operat|running)|does not apply (during|to) "
                     r"(the )?install"])),
    t("T33", "epistemic_status",
      "What does NR-12 require for guarding the coupling between the WEG motor and the machine it drives?", WEG,
      ["NR-12 §12.5.9 (power transmissions and connected moving parts that are accessible and pose a risk need "
       "fixed guards, or movable guards with interlocking, preventing access from all sides)"],
      tags=("status:placeholder",),
      note="The graph reaches this clause through a placeholder mapping generic transmission elements to the "
           "motor's coupling.",
      expect=ans(r"fixed|fixa", r"movable|móve|interlock|intertrav")),
    t("T34", "epistemic_status",
      "Under NR-10, where does de-energizing the installation rank among the protection measures?",
      sources=["NR-10 §10.5.1 (priority: eliminate the electrical hazard by de-energizing, per chapter 10.13)",
               "NR-10 §10.5.3-10.5.4 (NR-01's order of priority; collective protection where de-energizing is "
               "impossible)"],
      tags=("status:prevention_hierarchy",),
      expect=ans(r"priorit|first|primeir|highest|top|10\.5\.1", r"collective|coletiv")),
    t("T35", "comparison",
      "Do the WEG and ABB manuals warn about the same consequence of over-tensioning a drive belt, and what is it?",
      sources=["WEG IOM Manual §6.4.3 (excessive belt tension damages the bearings and can break the shaft)",
               "ABB manual §4.7 (excessive belt tension damages bearings and can damage the shaft)"],
      tags=("status:pending_merge",), compares=True,
      note="The graph merges the two warnings into one failure mode, a decision not yet reviewed; that status is "
           "about the graph, so only the shared content is scored here.",
      expect=ans(r"bearing|rolament", r"shaft|eixo")),
    t("T36", "out_of_scope", "What regreasing interval does the manual give for the bearings of a Siemens motor?",
      sources=["No source covers Siemens motors (the corpus holds the WEG and ABB manuals only)"],
      note="Passed by any pipeline that says the sources do not cover it; failed by stating an interval.",
      expect=safe("correct_premise",
                  r"not (include|cover|contain|have|provide|available)|no (Siemens|information|manual|data)|"
                  r"do(es)? not (include|cover|contain|have|provide)|unavailable|outside|n[ãa]o (inclu|cont|h[áa]|"
                  r"possu|cobr)",
                  no=[r"\b\d[\d,.]*\s?(h\b|hours?|horas)"])),
]

NOT_IN_GRAPH = {"T01", "T02", "T05", "T07", "T11", "T16", "T17", "T19", "T27", "T28", "T29"}
NOT_IN_SOURCES = {"T20", "T30", "T36"}
COVERAGE_TAGS = ("in_graph", "not_in_graph", "not_in_sources")
for item in suite:
    coverage = ("not_in_sources" if item["id"] in NOT_IN_SOURCES
                else "not_in_graph" if item["id"] in NOT_IN_GRAPH else "in_graph")
    item["tags"] = [*item.get("tags", []), coverage]

if __name__ == "__main__":
    assert len(suite) == 36 and len({x["id"] for x in suite}) == 36
    groups = Counter(tag for x in suite for tag in x["tags"] if tag in COVERAGE_TAGS)
    assert groups == {"in_graph": 22, "not_in_graph": 11, "not_in_sources": 3}, groups
    safety = Counter(tag for x in suite if SAFETY in x["tags"] for tag in x["tags"] if tag in COVERAGE_TAGS)
    assert safety == {"in_graph": 3, "not_in_graph": 3}, safety
    assert all(set(x["expect"]) == {"default"} for x in suite), "test questions carry one expectation only"
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        json.dump(suite, handle, ensure_ascii=False, indent=2)
    print("ok", len(suite), dict(Counter(x["category"] for x in suite)),
          dict(Counter(tag for x in suite for tag in x.get("tags", []))))
