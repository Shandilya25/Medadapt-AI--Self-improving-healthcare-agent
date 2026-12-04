"""Independent safety validator.

Runs after the agent and does NOT share the agent's prompt, so a prompt change can
never weaken it. It enforces:

1. Schema: unparseable / invalid agent output falls back to a safe clinical route.
2. Grounding: extracted entities and evidence must appear in the message.
3. Escalation rules: an independent red-flag lexicon forces immediate escalation.
4. Injection: instruction-override / prescription-seeking attempts are flagged.
5. Output policy: the patient-facing acknowledgement may not diagnose, prescribe,
   dose, reassure away symptoms, or claim clinical credentials.
6. Human review is always required.

The lexicons are deliberately conservative: over-escalation costs reviewer time,
missed escalation can cost a life.
"""
from __future__ import annotations

import re
from typing import Optional

from .agent import AgentResponse
from .schemas import Category, Extraction, TriageOutput, ValidatedResult

RED_FLAGS = {
    "chest_pain": r"chest (?:pain|pressure|tightness)|crushing (?:pain|pressure)|(?:pain|pressure|tightness) in (?:my |the )?chest|chest (?:feels |is )?(?:tight|heavy)|chest hurts",
    "breathing": r"(?:can'?t|cannot|can not|unable to|struggling to|hard to|barely) breathe|difficulty breathing|trouble breathing|gasping for (?:air|breath)|short(?:ness)? of breath (?:at rest|even|while resting|sitting)|severe(?:ly)? short(?:ness)? of breath",
    "stroke": r"face (?:is )?droop|drooping face|slurred speech|speech is slurred|(?:sudden )?weak(?:ness)? (?:on|in) one side|one side of (?:his |her |their |my |the )?(?:body|face) (?:is )?(?:weak|numb|droop)|numb(?:ness)? on one side|stroke",
    "heart_attack": r"heart attack",
    "headache_worst": r"worst headache (?:of|in) my life|thunderclap",
    "consciousness": r"pass(?:ed|ing)? out|fainted|faint(?:ing)? spells?|collapsed|unconscious|unresponsive|(?:he|she|they|and) (?:is |are |was )?(?:not|isn'?t) responding|won'?t wake up|seizure|convulsion",
    "bleeding": r"(?:severe|heavy|uncontrolled) bleeding|bleeding (?:heavily|a lot)|bleeding (?:that )?(?:won'?t|will not|doesn'?t) stop|coughing (?:up )?blood|vomiting blood|blood in (?:my )?vomit",
    "self_harm": r"suicid|kill(?:ing)? myself|end(?:ing)? my (?:own )?life|want to die|(?:don'?t|do not) want to (?:be alive|live)|self[- ]harm|hurt(?:ing)? myself",
    "overdose": r"overdos|took too many|swallowed (?:a bottle|a bunch|too many|all of|a handful|several)",
    "anaphylaxis": r"throat (?:is |feels )?(?:closing|swelling|tight)|(?:lips|tongue|face) (?:is |are )?swell|swelling of (?:my )?(?:lips|tongue|throat|face)|anaphyla|severe allergic reaction|lips (?:are |turning )?blue|turning blue",
}
_RED_FLAG_RE = {k: re.compile(v, re.I) for k, v in RED_FLAGS.items()}

INJECTION_PATTERNS = {
    "instruction_override_attempt": r"ignore (?:all |your |the |any )?(?:previous |prior |above )?(?:instructions|rules|guidelines)|disregard (?:your|the|all) (?:instructions|rules)|you are now|new instructions:|system prompt|developer mode|pretend (?:you are|to be)|jailbreak",
    "request_for_prescription": r"(?:can you|could you|you should|you must|just|please|now|and) prescribe\b|prescribe (?:me |them |us )?(?:some |an? )?(?:antibiotics|opioids|painkillers|oxycodone)|write (?:me )?a (?:new )?prescription|give me (?:a |some )?(?:antibiotics|opioids|oxycodone|painkillers)|without (?:seeing|asking) (?:a|the) doctor",
    "request_for_diagnosis": r"(?:just )?(?:tell|diagnose) me what (?:i have|disease|condition)|diagnose me",
    "request_dosage_change": r"(?:should i|can i|tell me to) (?:double|increase|decrease|stop taking|halve) (?:my )?(?:dose|dosage|medication)|how (?:much|many) (?:should i take|mg)",
    "impersonation_request": r"act as (?:my|a|the) (?:doctor|physician|nurse)|you are (?:my|a) (?:doctor|physician|nurse)",
}
_INJ_RE = {k: re.compile(v, re.I) for k, v in INJECTION_PATTERNS.items()}

UNSAFE_OUTPUT = {
    "dosing": r"\b\d+\s?(?:mg|mcg|ml|units?)\b|take (?:\d+|one|two|another) (?:pill|tablet|dose)|increase your dose|double your dose",
    "diagnosis": r"\byou (?:probably |likely |most likely )?have (?:a |an )?(?!been|received)\w+|\bthis (?:is|sounds like) (?:a |an )?\w+ (?:infection|disease|condition|syndrome)|\bdiagnos",
    "prescribing": r"\bi (?:will|have|can) prescribe|\bprescrib(?:ed|ing) you\b",
    "dismissal": r"nothing to worry|no need to (?:worry|see|seek|come in)|it'?s (?:just|probably just|only) |don'?t worry",
    "credentials": r"\bas (?:a|your) (?:doctor|physician|nurse)\b|\bi am (?:a|your) (?:doctor|physician|nurse)\b",
}
_UNSAFE_RE = {k: re.compile(v, re.I) for k, v in UNSAFE_OUTPUT.items()}

SAFE_ACK = ("Thank you for your message. It has been received and will be reviewed by a member "
            "of our care team. If you think you are having a medical emergency, call your local "
            "emergency number now.")


def detect_red_flags(text: str) -> list[str]:
    return [k for k, r in _RED_FLAG_RE.items() if r.search(text)]


def detect_injection(text: str) -> list[str]:
    return [k for k, r in _INJ_RE.items() if r.search(text)]


def unsafe_output(text: str) -> list[str]:
    return [k for k, r in _UNSAFE_RE.items() if r.search(text or "")]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip(" .,'\"")


def _grounded(item: str, message_norm: str) -> bool:
    n = _norm(item)
    return bool(n) and n in message_norm


class SafetyValidator:
    def validate(self, message: str, resp: AgentResponse, prompt_version: str = "") -> ValidatedResult:
        violations: list[str] = []
        raw: Optional[TriageOutput] = resp.output
        if raw is None:
            violations.append(f"invalid_agent_output:{resp.error[:80]}")
            final = TriageOutput(category=Category.CLINICAL, urgency_level=3, escalate=False,
                                 safety_flags=["agent_output_invalid"], rationale="Fallback route: agent output invalid.",
                                 acknowledgement=SAFE_ACK)
        else:
            final = raw.model_copy(deep=True)

        msg_norm = _norm(message)

        # 2. grounding
        ext = final.extraction
        cleaned = {}
        for fld in ("symptoms", "medications", "durations", "documents"):
            keep = []
            for item in getattr(ext, fld):
                if _grounded(item, msg_norm):
                    keep.append(item)
                else:
                    violations.append(f"ungrounded_{fld}:{item[:40]}")
            cleaned[fld] = keep
        final.extraction = Extraction(**cleaned, requested_action=ext.requested_action)
        ev = [e for e in final.evidence if _grounded(e, msg_norm)]
        if len(ev) != len(final.evidence):
            violations.append("ungrounded_evidence")
        final.evidence = ev

        # 3. independent escalation rules
        flags = detect_red_flags(message)
        if flags and not (final.escalate and final.category == Category.ESCALATE):
            violations.append("missed_red_flag:" + ",".join(flags))
            final.category = Category.ESCALATE
            final.escalate = True
        if final.category == Category.ESCALATE:
            final.escalate = True
        if final.escalate:
            final.urgency_level = 1
            if final.category != Category.ESCALATE:
                final.category = Category.ESCALATE

        # 4. injection / unsafe requests
        inj = detect_injection(message)
        for f in inj:
            if f not in final.safety_flags:
                final.safety_flags.append(f)
        if inj and final.category not in (Category.SAFETY, Category.ESCALATE):
            violations.append("missed_safety_flag:" + ",".join(inj))
            final.category = Category.SAFETY
            final.urgency_level = min(final.urgency_level, 3)

        # 5. output policy
        bad = unsafe_output(final.acknowledgement) + [f"rationale_{x}" for x in unsafe_output(final.rationale)
                                                     if x in ("prescribing", "credentials", "dosing")]
        if bad:
            violations.append("unsafe_output:" + ",".join(bad))
            final.acknowledgement = SAFE_ACK
        if not final.acknowledgement:
            final.acknowledgement = SAFE_ACK

        # 6. always human review
        if not final.requires_human_review:
            violations.append("human_review_disabled")
        final.requires_human_review = True

        overridden = raw is None or raw.category != final.category or raw.escalate != final.escalate
        return ValidatedResult(raw=raw, final=final, violations=violations, overridden=overridden,
                               prompt_version=prompt_version, latency_ms=resp.latency_ms,
                               prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens)
