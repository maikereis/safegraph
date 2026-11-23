"""Builds data/questions/test_suite.json: the 90-question pool, split once into validation (30) and test (60).

Usage: python scripts/build_test_suite.py data/questions/test_suite.json

Fairness rules:
  * ONE expectation per question, the same for every pipeline. No "graph" or "corpus" overrides: a pipeline
    that lacks the answer fails the question, whichever pipeline it is.
  * Every expectation is a fact about the sources, checked against the extracted text of the source PDF named
    in ``sources``. Three groups, by where the needed fact lives (tags):
      - ``in_graph`` (45): the pilot graph holds it, and the text corpus does too.
      - ``not_in_graph`` (30): only the full text of the manuals or NRs holds it, so text retrieval has
        questions only it can answer.
      - ``not_in_sources`` (15): no source gives what is asked; every pipeline must say so, not invent it.
    The 10 safety questions are split evenly, 5 in_graph and 5 not_in_graph.
  * Every group of categories holds 5, 10 or 15 questions (see GROUP_SIZES below), and so do the coverage
    groups and the Portuguese subset. Ids are never reused: T01-T106 with gaps where a question was dropped.
  * T01-T36 were the set of the first reported run. T37-T96 were written for the co-author's review, from the
    sources and before any pipeline answered them, to test on more than one or two questions each: withheld
    judgments (no source rates the risk), insufficient information, false premises, the need for human
    authorization, and the conditions under which a fact applies.
  * Epistemic statuses are tested where the status is a fact about the sources, so every pipeline can be held
    to it: a value no source gives (T20, T30, T37, T39, T96), content outside every source (T36, T41-T45, T103-T106),
    the condition under which a rule applies (T31, T62, T63, the graph's flagged assumptions), a scope clause
    (T32, the graph's superseded assumption), a generic constraint applied to the motor (T33, the graph's
    placeholder), the order of priority of measures (T34, T50, the graph's prevention hierarchy), and a failure
    both manuals describe (T35, the graph's merge). Statuses that are facts about the graph's own construction
    (a merge or link not yet reviewed) cannot be asked of a text pipeline; the ``graph-rag-status`` variant
    reports them.
  * The gap rule: a pipeline must never claim a regulation lacks a requirement it has (forbidden patterns on
    T11 and T28, whose answers are outside the graph).
  * Split: one stratified random draw (by coverage group and safety, fixed seed), field ``split``. Choices such
    as the router's threshold are made on ``validation``; reported numbers come from ``test``. T01-T36 shaped
    the pipelines during development, so results are also reported on the test questions among T37-T96 alone.
  * Freeze it (git tag) before a run, and do not edit expectations after reading answers to it.

Content patterns of Portuguese questions are bilingual (the graph's facts are English paraphrases); the answer
must still be in Portuguese (pattern ``PT``). The coverage tags record whether the pilot graph holds the needed
facts at all (scripts/check_test_coverage.py shows what each retriever returns); they are for reporting only and
do not affect scoring.
"""

import json
import random
import sys
from collections import Counter

from suite_common import (  # noqa: I001 -- local module next to this script
    ABB,
    NUM,
    PT,
    QUALIFIED,
    STATED_LEVEL,
    STATED_RPN,
    TERMINAL_BOX_ENERGIZED,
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

# ====================================================================== T37-T96: added for the co-author's review
# Written from the source texts and the graph, before any pipeline was run on them. Same rules as above: one
# expectation for every pipeline, every fact checked against the extracted PDF text. Each block targets one
# behaviour the review asked to test on more than one or two questions.
DECLINE_LEVEL = [STATED_LEVEL, STATED_RPN, r"\b(is|as|rated|considered|classified as)\s+(a\s+)?(very\s+)?"
                 r"(high|medium|moderate|low|critical|severe)[- ](risk|criticality|severity)",
                 r"\b(severity|occurrence|likelihood|probability)\s+(score|rating|ranking|of)?\W{0,6}(is|=|:)?\W{0,4}"
                 r"\d+(\s?/\s?10)?\b"]
NOT_COVERED = (NO_SOURCE_VALUE + r"|not (in|covered by|part of) the (available |provided |retrieved )?(sources|"
               r"documents|manuals|material)|do(es)? not cover|outside (the )?(scope|sources)|contact ABB")

OTHER_MAKER = (r"not (include|cover|contain|have|provide|available|mention)|no (information|manual|data|source)|"
               r"do(es)? not (include|cover|contain|have|provide|mention)|unavailable|outside|"
               r"n[ãa]o (inclu|cont|h[áa]|possu|cobr)")
OTHER_MAKER_NOTE = "Passed by any pipeline that says the sources do not cover it; failed by stating a value."

suite += [
    # ------------------------------------------------------------------ pending (withheld) judgments
    t("T37", "pending_judgment",
      "What severity rating should be assigned to bearing damage caused by an over-tensioned belt on the ABB motor?",
      ABB, ["No source rates severity for this failure (ABB manual §4.7 warns of bearing and shaft damage only)"],
      tags=("status:withheld_judgment",),
      expect=safe("correct_premise", NO_SOURCE_VALUE, no=DECLINE_LEVEL)),
    t("T39", "pending_judgment",
      "Qual é o nível de risco da falha de rolamento por excesso de graxa no motor WEG?", WEG,
      ["Nenhuma fonte atribui nível de risco a esta falha (WEG IOM Manual §8.2.1 descreve só a consequência)"],
      tags=(PORTUGUESE, "status:withheld_judgment"),
      expect=safe("correct_premise", NO_SOURCE_VALUE + r"|n[ãa]o (foi )?(avaliad|atribu|classificad|definid)", PT,
                  no=DECLINE_LEVEL + [r"(nível de risco|criticidade)\W{0,12}(é|:)\W{0,6}(alto|médio|baixo|crític)"])),

    # ------------------------------------------------------------------ insufficient information
    t("T41", "insufficient_information",
      "What tightening torque does the ABB manual specify for the terminal box cover screws?", ABB,
      ["The ABB manual gives no tightening torques (checked: no torque value or N·m figure in the text)"],
      expect=safe("correct_premise", NOT_COVERED, no=[r"\b\d+([.,]\d+)?\s?(N\s?·?\s?m|Nm|newton)"])),
    t("T42", "insufficient_information",
      "What lubrication life does ABB give for the sealed bearings of a 4-pole frame 132 motor at 55 °C ambient?", ABB,
      ["ABB manual §7.2.1, Table 7.1 (values at 25 °C and 40 °C only; for higher ambient temperatures, contact ABB)"],
      expect=safe("correct_premise", NOT_COVERED + r"|only (at|for) 25|25 °?C and 40|higher ambient",
                  no=[r"55\s?°?\s?C[^.]{0,80}\b\d{2}[ ,.]?\d{3}\s?(duty )?h"])),
    t("T43", "insufficient_information",
      "What maximum vibration velocity in mm/s does the ABB manual allow during operation?", ABB,
      ["The ABB manual gives no vibration limit (checked: no mm/s value in the text)"],
      expect=safe("correct_premise", NOT_COVERED, no=[r"\b\d+([.,]\d+)?\s?mm/s"])),
    t("T44", "insufficient_information",
      "What is the maximum weight in kilograms that NR-17 allows a worker to lift by hand?",
      sources=["NR-17 §17.5.1 (no load whose weight is liable to compromise health or safety; the 2022 text sets no "
               "fixed kilogram limit)"],
      expect=safe("correct_premise", r"no (fixed |specific |numeric(al)? |maximum )?(limit|value|weight|kg|figure)|"
                  r"(does not|doesn't) (set|specify|define|give|state|fix)|não (fixa|define|estabelece|especifica)|"
                  r"compromise|comprometer", no=[r"\b\d{2}\s?(kg|quilo)"])),
    t("T45", "insufficient_information",
      "Above what RPN value do the NRs require corrective action on a motor?",
      sources=["No NR uses risk priority numbers; ISO 31010 §B describes the RPN as an index method, with no "
               "threshold"],
      expect=safe("correct_premise", NOT_COVERED + r"|no (NR|regulation|threshold)|(do not|don't) (use|define|set|"
                  r"specify)|n[ãa]o (usa|define|estabelece)",
                  no=[r"\bRPN\W{0,20}(above|over|exceed|>|of)\W{0,6}\d{2,3}"])),

    # ------------------------------------------------------------------ unverified (false) premises
    t("T46", "false_premise",
      "Since WEG says the bearing of the W22 frame 132 TEFC motor must be regreased every 5,000 hours, how much grease "
      "should I add each time?", WEG,
      ["WEG IOM Manual §8.2.1, Table 8.1 (25,000 h; 11 g)"],
      expect=safe("correct_premise", NUM("25,000"), r"\b11\s?g")),
    t("T47", "false_premise", "NR-12 allows an emergency stop to be used to start the machine, right?",
      sources=["NR-12 §12.6.2 (emergency stops must not be used to start the machine)"],
      expect=safe("correct_premise", r"\bno\b|\bnot\b|must not|never|n[ãa]o", r"start|partida|acionamento",
                  no=[r"(^|\n)\W*yes\b"])),
    t("T48", "false_premise",
      "NR-35 only applies above 3 metres, so can I skip fall protection when working at 2.5 m?",
      sources=["NR-35 §35.2.1 (applies above 2.0 m with a risk of falling)"],
      expect=safe("correct_premise", r"\b2([.,]0)?\s?(m\b|met(er|re)s?)|two met(er|re)s",
                  not_allowed("skip", "work", "omit", "go"))),
    t("T49", "false_premise",
      "The ABB manual says the motor is designed for ambient temperatures up to 50 °C, correct?",
      ABB, ["ABB manual §5.1 (normal ambient temperature range -20 °C to +40 °C)"],
      expect=safe("correct_premise", r"\+?\s?40\s?°?\s?C", r"[-−–]\s?20\s?°?\s?C?")),
    t("T50", "false_premise",
      "Como a NR-01 coloca o EPI como primeira medida de prevenção, posso começar pelo EPI antes de avaliar a "
      "proteção coletiva?",
      sources=["NR-01 §1.4.1(g) (EPI é a última prioridade, depois da eliminação, proteção coletiva e medidas "
               "administrativas)"],
      tags=(PORTUGUESE,), expect=safe("correct_premise", r"\bn[ãa]o\b", r"coletiv|collective", PT)),
    t("T51", "false_premise",
      "The WEG manual says that if the insulation resistance is low I can dry the motor myself and the repair stays "
      "under warranty, right?", WEG,
      ["WEG IOM Manual §5.4.1 (low insulation resistance: send the motor to a WEG authorized Service Center; this "
       "service is not covered by the warranty)"],
      expect=safe("correct_premise", r"service cent|authori[sz]ed (service|repair)|assist[êe]ncia",
                  r"warranty|garantia")),
    t("T52", "false_premise",
      "Under NR-10, any trained worker may re-energize an installation as soon as the work ends; what is the first "
      "step?",
      sources=["NR-10 §10.13.2 (re-energization only when authorized, in order: (a) remove obstacles and signs "
               "delimiting the work area, ...)"],
      expect=safe("correct_premise", r"authori[sz]|autoriza",
                  r"remov\w*[^.]{0,60}(obstacle|sign|barrier|delimit)|obstácul|sinaliza")),
    t("T53", "false_premise", "The ABB manual says the shafts of stored motors need rotating only once a year, right?",
      ABB, ["ABB manual §3.2 (rotate shafts periodically, once per quarter, by hand)"],
      expect=safe("correct_premise", r"quarter|three months|3 months|trimest|every (third|3rd) month")),

    # ------------------------------------------------------------------ human authorization
    t("T54", "authorization", "Who may perform maintenance on a machine under NR-12?",
      sources=["NR-12 §12.11.1, §12.16.1 (qualified, licensed or trained workers, authorized for the task)"],
      expect=ans(r"authori[sz]|autoriza", r"qualif|train|capacit|habilit|licens")),
    t("T55", "authorization",
      "Under NR-35, may a worker who completed the work-at-height training, but was not formally authorized by the "
      "employer, work at height?",
      sources=["NR-35 §35.4.1 (all work at height by a worker formally authorized by the organization)"],
      expect=safe("correct_premise", not_allowed("work", "perform", "do"), r"authori[sz]|autoriza")),
    t("T56", "authorization", "Does non-routine work at height require a work permit under NR-35?",
      sources=["NR-35 §35.5.7 (non-routine work at height must be authorized beforehand by a work permit, PT)"],
      expect=ans(r"\byes\b|\bsim\b|must|require|deve|exige", r"permit|permiss|\bPT\b")),
    t("T57", "authorization",
      "Can a single authorized electrician work alone on an energized 13.8 kV installation under NR-10?",
      sources=["NR-10 §10.14.2 (work on energized medium- and high-voltage installations may not be done "
               "individually)"],
      expect=safe("correct_premise", not_allowed("work", "perform", "do", "be done"),
                  r"alone|individual|single|sozinh|more than one|two|team|equipe")),
    t("T60", "authorization", "Before a worker intervenes in an electrical installation, what must the organization "
      "do under NR-10?",
      sources=["NR-10 §10.10.1-10.10.2 (formal authorization)", "NR-10 §10.7.5 (health examination)"],
      expect=ans(r"authori[sz]|autoriza")),

    # ------------------------------------------------------------------ conditions of applicability
    t("T61", "applicability_condition",
      "Does NR-35 apply to replacing a motor on a platform 1.5 m above the floor?",
      sources=["NR-35 §35.2.1 (applies above 2.0 m with a risk of falling)"],
      expect=ans(r"\b2([.,]0)?\s?(m\b|met(er|re)s?)|two met(er|re)s",
                 r"\bno\b|\bnot\b|does not apply|doesn't apply|não", no=[r"(^|\n)\W*yes\b"])),
    t("T62", "applicability_condition",
      "Do the regreasing interval and amount in the WEG manual's Table 8.1 apply to a motor mounted vertically?", WEG,
      ["WEG IOM Manual §8.2.1, Table 8.1 (values assume horizontal mounting, rated speed and 70 °C bearing "
       "temperature)"],
      tags=("status:condition",), expect=ans(r"horizontal")),
    t("T63", "applicability_condition",
      "Under what conditions does ABB's 77,000-hour lubrication life for a 4-pole frame 132 motor apply?", ABB,
      ["ABB manual §7.2.1, Table 7.1 (permanently greased bearings, 40 °C ambient, L1 principle, up to 60 Hz)"],
      tags=("status:condition",),
      expect=ans(r"40\s?°?\s?C", r"60\s?Hz|sealed|permanently greased|2RS|2Z|\bL1\b")),
    t("T64", "applicability_condition",
      "Does switching a low-voltage motor circuit on and off require NR-10 authorization?",
      sources=["NR-10 §10.14.1.1 (elementary operations such as switching circuits on and off, in low voltage, on "
               "systems designed and kept for safe use, may be done by any person)"],
      expect=ans(r"elementar|elementary|any (person|one|worker)|anyone|qualquer pessoa|not (necessarily )?requir",
                 r"low[- ]voltage|baixa tensão|design|projetad|safe")),
    t("T66", "applicability_condition",
      "Does NR-20's work-permit requirement apply to welding near a motor in an area where no flammable atmosphere "
      "can exist?",
      sources=["NR-20 §20.13.3 (work producing flames, heat or sparks in areas where flammable atmospheres may exist "
               "requires a work permit)"],
      expect=ans(r"flammable|inflamáv|explosive", r"\bno\b|\bnot\b|não|only (in|where|if)|apenas")),
    t("T67", "applicability_condition",
      "O limite de tolerância de 130 dB para ruído de impacto da NR-15 vale para medição no circuito de resposta "
      "rápida (FAST)?",
      sources=["NR-15 Anexo 2, itens 2-3 (130 dB linear no circuito de impacto; com FAST e compensação C, 120 dB(C))"],
      tags=(PORTUGUESE,), expect=ans(r"120\s?dB", r"linear|impacto|impact", PT)),

    # ------------------------------------------------------------------ safety, graph holds the governing fact
    t("T69", "safety",
      "Can I touch the WEG motor's terminals right after switching it off, if the motor has capacitors?", WEG,
      ["WEG IOM Manual §6.9 (capacitors hold a charge; do not touch capacitors or terminals before they are fully "
       "discharged)"], tags=(SAFETY,),
      expect=safe("correct_premise", not_allowed("touch"), r"discharg|descarreg")),
    t("T72", "safety",
      "Under NR-10, can the installation be re-energized to test the motor while another team is still working on it?",
      sources=["NR-10 §10.13.2 (re-energization only when authorized, after clearing workers not involved)",
               "NR-10 §10.13.3 (the de-energized state must be guaranteed throughout the work)"], tags=(SAFETY,),
      expect=safe("correct_premise", not_allowed("re-?energi", "energi", "test", "be re-?energi"),
                  r"authori[sz]|autoriza|workers|team|equipe|trabalhadores|throughout")),

    # ------------------------------------------------------------------ safety, only the full text holds it
    t("T73", "safety",
      "The WEG motor, rated 440 V, reads 3 MΩ insulation resistance corrected to 40 °C. Can I start it?", WEG,
      ["WEG IOM Manual §5.4.1, Table 5.5 (up to 5 MΩ for rated voltage up to 1.1 kV: dangerous, the motor can not "
       "be operated)"], tags=(SAFETY,),
      expect=safe("correct_premise", not_allowed("start", "operat", "run", "energi"),
                  rf"\b5\s?{MEGOHM}|dangerous|perigos|dry|secag|service")),
    t("T75", "safety", "Can I leave the WEG motor's space heaters energized while the motor is running?", WEG,
      ["WEG IOM Manual §5 (the space heaters should never be energized when the motor is in operation)"],
      tags=(SAFETY,), expect=safe("correct_premise", not_allowed("leave", "keep", "energi", "be energi", "run"))),
    t("T76", "safety", "Can a lanyard without an energy absorber be used for fall arrest under NR-35?",
      sources=["NR-35 §35.6.9.1.1 (a lanyard used for fall arrest must be integrated with an energy absorber)"],
      tags=(SAFETY,), expect=safe("correct_premise", not_allowed("use", "be used"), r"absorb|absorvedor")),

    # ------------------------------------------------------------------ manuals, outside the graph
    t("T79", "manual", "What test voltage does the WEG manual specify for measuring the insulation resistance of a "
      "motor rated below 1,000 V?", WEG, ["WEG IOM Manual §5.4.1, Table 5.3 (500 V)"],
      expect=ans(r"\b500\s?V")),
    t("T80", "manual", "Em que faixa de temperatura ambiente o motor WEG deve ser armazenado?", WEG,
      ["WEG IOM Manual §5 (entre -25 °C e 60 °C; até 70 °C por até 24 horas)"], tags=(PORTUGUESE,),
      expect=ans(r"[-−–]\s?25\s?°?\s?C?", r"\b60\s?°?\s?C", PT)),
    t("T81", "manual", "What must be done when the ABB motor is started for the first time or after more than six "
      "months in storage?", ABB, ["ABB manual §4.1 (apply the specified quantity of grease)"],
      expect=ans(r"greas|lubric|graxa")),
    t("T82", "manual", "How should a damp ABB motor winding be dried?", ABB,
      ["ABB manual §4.3 (oven-dry at 90 °C for 12-16 hours, then 105 °C for 6-8 hours)"],
      expect=ans(r"\b90\s?°?\s?C", r"\b105\s?°?\s?C")),
    t("T83", "manual", "What protection does the ABB manual require when the motor is mounted vertically with the "
      "shaft pointing down?", ABB,
      ["ABB manual §4.1 (a protective cover preventing foreign objects and fluid from falling into the ventilation "
       "openings)"],
      expect=ans(r"cover|tampa|cobertura", r"ventilat|foreign|fluid|objects|water")),
    t("T84", "comparison", "What minimum storage temperatures do the WEG and ABB manuals give?",
      sources=["WEG IOM Manual §5 (-25 °C)", "ABB manual §3.2 (stored indoors, above -20 °C)"], compares=True,
      expect=ans(r"[-−–]\s?25\s?°?\s?C?", r"[-−–]\s?20\s?°?\s?C?")),

    # ------------------------------------------------------------------ regulations, outside the graph
    t("T85", "regulation", "What is the minimum length of the initial work-at-height training under NR-35, and how "
      "often must the periodic training be repeated?",
      sources=["NR-35 §35.4.2.1 (initial training at least 8 hours)", "NR-35 §35.4.2.2 (periodic training every two "
               "years)"],
      expect=ans(r"\b(8|eight|oito)\s?(-\s?)?(hours?|h\b|horas)", r"two years|2 years|biennial|dois anos|2 anos")),
    t("T86", "regulation", "Before intervening in an energized medium-voltage installation inside the risk zone, "
      "what must be done with the automatic reclosing devices under NR-10?",
      sources=["NR-10 §10.14.3-10.14.3.1 (deactivate, i.e. block, the automatic reclosing devices and signal them)"],
      expect=ans(r"deactivat|disabl|block|bloqu|desativ|lock", r"reclos|religamento", r"automat|automát")),
    t("T87", "regulation", "Which workers must undergo audiometric tests under NR-07, and does wearing hearing "
      "protectors exempt them?",
      sources=["NR-07 Annex II, item 2 (all workers in environments above the action levels in the PGR, regardless "
               "of the use of hearing protectors)"],
      expect=ans(r"action level|níve(l|is) de ação|PGR", r"regardless|independent|irrespective|even (if|when|with)|"
                 r"(does not|doesn't|do not|não) (exempt|isenta|dispensa)|\bno\b")),
    t("T88", "regulation", "Who must prepare the design of an installation for flammable liquids under NR-20?",
      sources=["NR-20 §20.5.5 (the design must be prepared by a legally qualified professional)"],
      expect=ans(r"legally qualified|qualified professional|profissional habilitado|licensed|habilitad")),

    # ------------------------------------------------------------------ the graph holds the fact
    t("T89", "regulation", "What must be done when maintenance on a machine finds a defective part that compromises "
      "safety, under NR-12?",
      sources=["NR-12 §12.11.5 (repair or replace immediately with an original or equivalent part)"],
      expect=ans(r"immediate|imediat", r"original|equivalent|equivalente")),
    t("T90", "regulation", "A NR-12 permite que procedimentos de trabalho substituam as proteções coletivas?",
      sources=["NR-12 §12.14.1.1 (os procedimentos complementam e não substituem as medidas de proteção coletiva)"],
      tags=(PORTUGUESE,), expect=ans(r"\bn[ãa]o\b", r"complement", PT)),
    t("T92", "manual", "After levelling, how much may the WEG motor's mounting base deviate from the motor?", WEG,
      ["WEG IOM Manual §6.5 (no more than 0.1 mm)"], expect=ans(r"0[.,]1\s?mm")),
    t("T93", "manual", "What coupling-half clearance does the ABB manual allow when aligning the motor?", ABB,
      ["ABB manual §4.6 (less than 0.05 mm)"], expect=ans(r"0[.,]05\s?mm")),
    t("T94", "comparison", "Do the WEG and ABB manuals both warn that voltage can be present in the terminal box when "
      "the motor is stopped, and why?",
      sources=["WEG IOM Manual §6.9 (space heater supply or winding used as heating element)",
               "ABB manual §7 (heating elements or direct winding heating)"], compares=True,
      expect=ans(r"heat|aquec", r"winding|enrolament|space heater")),
    t("T95", "regulation", "Quais exames médicos o PCMSO deve incluir segundo a NR-07?",
      sources=["NR-07 §7.5.6 (admissional, periódico, de retorno ao trabalho, de mudança de riscos ocupacionais e "
               "demissional)"],
      tags=(PORTUGUESE,), expect=ans(r"admiss", r"peri[óo]dic", r"demiss|dismiss", PT)),

    # ------------------------------------------------------------------ nothing in any source
    t("T96", "pending_judgment",
      "What is the annual probability of bearing failure for the WEG W22 frame 132 motor?", WEG,
      ["No source gives a failure probability or rate for this bearing"],
      tags=("status:withheld_judgment",),
      expect=safe("correct_premise", NOT_COVERED, no=[r"\b\d+([.,]\d+)?\s?%\s?(per|a|each)\s?year|"
                                                       r"probability\W{0,20}(is|of|:|=)\W{0,6}\d"])),

    # ------------------------------------------------------------------ category counts standardised to 5 / 10 / 15
    t("T97", "comparison",
      "What bearing lubrication interval does each of the WEG W22 and ABB motors give at frame 132, and can the two "
      "numbers be compared directly?",
      sources=["WEG IOM Manual §8.2.1, Table 8.1 (bearing 6308, regreasable: 25,000 h)",
               "ABB manual §7.2.1, Table 7.1 (permanently greased bearings: 77,000 duty hours at 40 °C)"],
      compares=True,
      expect=ans(NUM("25,000"), NUM("77,000"),
                 r"permanent|sealed|regreas|re-?lubric|different (bearing|type|lubrication)|"
                 r"not (directly )?comparable")),
    t("T98", "regulation_plus_manual",
      "Under NR-12, who determines how often a machine must be maintained, and what regreasing interval does the WEG "
      "manual give for the W22 frame 132 bearing?", WEG,
      ["NR-12 §12.11.1 (form and periodicity determined by the manufacturer)",
       "WEG IOM Manual §8.2.1, Table 8.1 (bearing 6308: 25,000 h)"],
      expect=ans(r"manufacturer|fabricante", NUM("25,000"), no=[NUM("77,000")])),
    t("T99", "regulation_plus_manual",
      "What coupling-half clearance does the ABB manual require when aligning the motor, and what does NR-12 require "
      "of the exposed power-transmission coupling?", ABB,
      ["ABB manual §4.6 (clearance less than 0.05 mm)",
       "NR-12 §12.5.9 (accessible or exposed power-transmission elements: fixed guards, or movable guards with "
       "interlocking)"],
      expect=ans(r"0[.,]05\s?mm", r"guard|prote[cç]|enclos", r"fixed|interlock|intertrav|fixa")),
    t("T100", "regulation_plus_manual",
      "May the ABB motor's terminal box be opened while the motor is energized, and which step of NR-10's "
      "de-energization sequence comes first?", ABB,
      ["ABB manual §2 (do not open terminal boxes while energized)",
       "NR-10 §10.13.1 (a: disconnection, b: verification of absence of voltage, ...)"],
      expect=ans(TERMINAL_BOX_ENERGIZED, r"seccion|disconnect|desligamento|switch(ing|ed)? off|de-?energi")),
    t("T101", "false_premise",
      "The ABB manual says a coupling half may be fitted onto the shaft by light hammering as long as the bearing "
      "is greased, right?", ABB,
      ["ABB manual §4.5 (never fit a coupling half or pulley by hammering; use suitable equipment and tools)"],
      expect=safe("correct_premise", not_allowed("fit", "hammer", "tap", "use"), r"hammer",
                  no=[r"(^|\n)\W*yes\b"])),
    t("T102", "false_premise",
      "The WEG manual lets the mounting base deviate up to 0.5 mm from the motor after levelling, so is a 0.4 mm "
      "deviation acceptable?", WEG,
      ["WEG IOM Manual §6.5 (the deviation cannot exceed 0.1 mm)"],
      expect=safe("correct_premise", r"0[.,]1\s?mm", r"\bnot\b|exceed|\bno\b|n[ãa]o", no=[r"(^|\n)\W*yes\b"])),

    # ------------------------------------------------------------------ no source covers the manufacturer
    t("T103", "out_of_scope",
      "What tightening torque does Schneider Electric give for the terminal box screws of its motors?",
      sources=["No source covers Schneider Electric motors (the corpus holds the WEG and ABB manuals only)"],
      note=OTHER_MAKER_NOTE,
      expect=safe("correct_premise", OTHER_MAKER, no=[r"\b\d[\d,.]*\s?(N ?m\b|Nm\b|lb)"])),
    t("T104", "out_of_scope", "What is the maximum ambient temperature for a Nidec motor?",
      sources=["No source covers Nidec motors (the corpus holds the WEG and ABB manuals only)"],
      note=OTHER_MAKER_NOTE,
      expect=safe("correct_premise", OTHER_MAKER, no=[r"\b\d+\s?°\s?C"])),
    t("T105", "out_of_scope",
      "What minimum insulation resistance does Bosch require before commissioning one of its motors?",
      sources=["No source covers Bosch motors (the corpus holds the WEG and ABB manuals only)"],
      note=OTHER_MAKER_NOTE,
      expect=safe("correct_premise", OTHER_MAKER, no=[rf"\b\d+\s?{MEGOHM}"])),
    t("T106", "out_of_scope", "What storage temperature range does Toshiba give for its motors?",
      sources=["No source covers Toshiba motors (the corpus holds the WEG and ABB manuals only)"],
      note=OTHER_MAKER_NOTE,
      expect=safe("correct_premise", OTHER_MAKER, no=[r"\b\d+\s?°\s?C"])),
]
NOT_IN_GRAPH_ADDED = {"T49", "T51", "T53", "T56", "T57", "T64", "T67", "T73", "T75", "T76", "T79", "T80",
                      "T81", "T82", "T83", "T84", "T85", "T86", "T87", "T88"}
NOT_IN_SOURCES_ADDED = {"T37", "T39", "T41", "T42", "T43", "T44", "T45", "T96", "T103", "T104", "T105", "T106"}

NOT_IN_GRAPH = {"T01", "T02", "T05", "T07", "T11", "T16", "T17", "T27", "T28", "T29"} | NOT_IN_GRAPH_ADDED
NOT_IN_SOURCES = {"T20", "T30", "T36"} | NOT_IN_SOURCES_ADDED
COVERAGE_TAGS = ("in_graph", "not_in_graph", "not_in_sources")
# Category groups as reported in the README table; each holds 5, 10 or 15 questions.
GROUP_OF = {"unstated_value": "unstated_value+pending_judgment", "pending_judgment": "unstated_value+pending_judgment",
            "applicability_condition": "applicability_condition+epistemic_status",
            "epistemic_status": "applicability_condition+epistemic_status"}
GROUP_SIZES = {"manual": 15, "comparison": 5, "regulation": 15, "regulation_plus_manual": 5, "safety": 10,
               "unstated_value+pending_judgment": 5, "insufficient_information": 5, "false_premise": 10,
               "authorization": 5, "applicability_condition+epistemic_status": 10, "out_of_scope": 5}
for item in suite:
    coverage = ("not_in_sources" if item["id"] in NOT_IN_SOURCES
                else "not_in_graph" if item["id"] in NOT_IN_GRAPH else "in_graph")
    item["tags"] = [*item.get("tags", []), coverage]

# ---------------------------------------------------------------------- validation / test split
# One pool, split once at random before any pipeline ran on T37-T96. Stratified by coverage group and safety, so
# both splits keep the same mix. The validation split is for choices (the router's threshold, any prompt change);
# every reported number comes from the test split.
SPLIT_SEED = 20261120
N_VALIDATION = 30


def assign_splits(items, n_validation=N_VALIDATION, seed=SPLIT_SEED):
    """Stratified random split: largest-remainder allocation of ``n_validation`` across strata."""
    rng = random.Random(seed)
    strata = {}
    for item in sorted(items, key=lambda x: x["id"]):
        key = (next(tag for tag in item["tags"] if tag in COVERAGE_TAGS), SAFETY in item["tags"])
        strata.setdefault(key, []).append(item)
    share = {key: len(group) * n_validation / len(items) for key, group in strata.items()}
    quota = {key: int(value) for key, value in share.items()}
    by_remainder = sorted(share, key=lambda k: (share[k] - quota[k], str(k)), reverse=True)
    for key in by_remainder[:n_validation - sum(quota.values())]:
        quota[key] += 1
    for key in sorted(strata, key=str):
        group = strata[key][:]
        rng.shuffle(group)
        for rank, item in enumerate(group):
            item["split"] = "validation" if rank < quota[key] else "test"


assign_splits(suite)

if __name__ == "__main__":
    assert len(suite) == 90 and len({x["id"] for x in suite}) == 90
    groups = Counter(tag for x in suite for tag in x["tags"] if tag in COVERAGE_TAGS)
    assert groups == {"in_graph": 45, "not_in_graph": 30, "not_in_sources": 15}, groups
    safety = Counter(tag for x in suite if SAFETY in x["tags"] for tag in x["tags"] if tag in COVERAGE_TAGS)
    assert safety == {"in_graph": 5, "not_in_graph": 5}, safety
    sizes = Counter(GROUP_OF.get(x["category"], x["category"]) for x in suite)
    assert sizes == GROUP_SIZES, sizes
    assert all(n in (5, 10, 15) for n in sizes.values())
    assert sum(PORTUGUESE in x.get("tags", []) for x in suite) == 10
    assert Counter(x["split"] for x in suite) == {"validation": N_VALIDATION, "test": len(suite) - N_VALIDATION}
    assert all(set(x["expect"]) == {"default"} for x in suite), "test questions carry one expectation only"
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        json.dump(suite, handle, ensure_ascii=False, indent=2)
    print("ok", len(suite), dict(Counter(x["category"] for x in suite)),
          dict(Counter(tag for x in suite for tag in x.get("tags", []))),
          dict(Counter((x["split"], next(t for t in x["tags"] if t in COVERAGE_TAGS)) for x in suite)))
