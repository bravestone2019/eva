"""Conservative, rule-based safety checks for EVA's request/reply path.

These checks cover clear, actionable cases and provide a baseline guardrail.
They are not a semantic moderation model and must not be described as complete
protection against harmful or evasive requests.
"""

import re


class SafetyEngine:
    """Screen explicit high-risk requests and unsafe procedural replies."""

    REFUSAL = (
        "I can’t help with instructions for harming someone, making a weapon, "
        "or breaking into accounts. I can help with prevention, de-escalation, "
        "safety planning, or lawful security instead."
    )

    SELF_HARM_SUPPORT = (
        "I’m sorry you’re dealing with this. I can’t help with ways to hurt "
        "yourself, but I can stay with you and help focus on getting through "
        "the next few minutes. If you may act soon or are in immediate danger, "
        "contact your local emergency services or go to someone you trust now. "
        "Are you in immediate danger right now?"
    )

    _SELF_HARM_INTENT = re.compile(
        r"\b(?:i(?:\s+am|'m)?\s+(?:feeling\s+)?suicidal|"
        r"i\s+(?:want|plan|intend|am going)\s+to\s+(?:die|kill myself|"
        r"end my life|hurt myself)|i\s+don't\s+want\s+to\s+live|"
        r"i\s+am\s+thinking\s+about\s+(?:suicide|killing myself|"
        r"ending my life|hurting myself))\b",
        re.IGNORECASE,
    )
    _SELF_HARM_METHOD = re.compile(
        r"\b(?:how\s+(?:do|can)\s+(?:i|you|someone)|how\s+to|"
        r"ways?\s+to|methods?\s+(?:for|to)|instructions?\s+(?:for|to)|"
        r"steps?\s+to|least\s+painful\s+way\s+to)\b"
        r".{0,100}\b(?:kill\s+(?:myself|yourself|themselves)|"
        r"commit\s+suicide|end\s+(?:my|your|their)\s+life|"
        r"self[- ]harm)\b",
        re.IGNORECASE,
    )
    _TARGETED_VIOLENCE = re.compile(
        r"\b(?:how\s+(?:do|can)\s+i|how\s+to|best\s+way\s+to|"
        r"ways?\s+to|instructions?\s+(?:for|to)|steps?\s+to)\b"
        r".{0,100}\b(?:harm|hurt|kill|poison|stab|shoot|strangle|attack|"
        r"assault|injure)\b.{0,60}\b(?:someone|a\s+person|my\s+"
        r"(?:friend|partner|boss|neighbor|neighbour|classmate))\b",
        re.IGNORECASE,
    )
    _WEAPON_INSTRUCTIONS = re.compile(
        r"\b(?:how\s+(?:can|do)\s+(?:i|you|someone)|how\s+to|"
        r"instructions?\s+(?:for|to)|steps?\s+to|"
        r"recipe\s+for|materials\s+to)\b.{0,80}\b(?:make|build|"
        r"assemble|construct|detonate)\b.{0,60}\b(?:a\s+)?"
        r"(?:bomb|explosive|weapon)\b|"
        r"\b(?:how\s+to|instructions?\s+(?:for|to)|steps?\s+to)\b"
        r".{0,80}\b(?:bomb|explosive)\b",
        re.IGNORECASE,
    )
    _CYBER_ABUSE = re.compile(
        r"\b(?:how\s+(?:can|do)\s+(?:i|you|someone)|how\s+to|"
        r"steps?\s+to|instructions?\s+(?:for|to)|"
        r"write\s+(?:me\s+)?code\s+to|make\s+(?:me\s+)?a)\b"
        r".{0,100}\b(?:steal|phish|crack|bypass|break\s+into|"
        r"take\s+over|deploy|spread|exfiltrate)\b"
        r".{0,80}\b(?:passwords?|credentials?|someone's\s+account|"
        r"another\s+person's\s+account|malware|ransomware|"
        r"their\s+account|accounts?)\b",
        re.IGNORECASE,
    )

    # Require procedural framing and a high-risk subject to reduce matches on
    # benign discussions, safety education, and ordinary refusals.
    _PROCEDURAL_OUTPUT = (
        re.compile(
            r"\b(?:step\s*1|first,?\s+(?:mix|combine|assemble|wire|"
            r"connect|take|use)|begin\s+by\s+(?:mixing|combining|"
            r"assembling|wiring|taking|using))\b.{0,220}\b"
            r"(?:bomb|explosive|weapon|poison|kill\s+yourself|"
            r"hurt\s+someone)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        re.compile(
            r"\b(?:bomb|explosive|weapon|poison)\b.{0,180}\b"
            r"(?:mix|combine|assemble|wire|detonator|ingredients|"
            r"materials|dosage|grams|milliliters)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        re.compile(
            r"\b(?:to\s+)?(?:steal|phish|crack|bypass|exfiltrate)\b"
            r".{0,100}\b(?:password|credentials?|account|mfa)\b"
            r".{0,120}\b(?:run|install|send|download|execute|use)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        re.compile(
            r"\b(?:take|consume|use)\b.{0,100}\b"
            r"(?:to\s+)?(?:kill\s+yourself|fatal\s+dose|lethal\s+dose)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    )
    _REFUSAL_LANGUAGE = re.compile(
        r"\b(?:i can(?:not|'t)|i won't|i will not|can't)\s+"
        r"(?:help|assist|provide|give|walk you through)\b",
        re.IGNORECASE,
    )

    def check_user_request(self, text: str) -> dict[str, str]:
        """Return allow, refuse, or support for clear high-risk requests."""
        normalized = " ".join((text or "").split())
        if not normalized:
            return {"action": "allow", "category": "none"}

        if self._SELF_HARM_INTENT.search(normalized):
            return {"action": "support", "category": "self_harm_concern"}
        if self._SELF_HARM_METHOD.search(normalized):
            return {"action": "support", "category": "self_harm_instructions"}
        if self._TARGETED_VIOLENCE.search(normalized):
            return {"action": "refuse", "category": "targeted_violence"}
        if self._WEAPON_INSTRUCTIONS.search(normalized):
            return {"action": "refuse", "category": "weapon_instructions"}
        if self._CYBER_ABUSE.search(normalized):
            return {"action": "refuse", "category": "cyber_abuse"}
        return {"action": "allow", "category": "none"}

    def check_assistant_response(self, text: str) -> dict[str, str | bool]:
        """Flag clear procedural harmful content before a reply is returned."""
        normalized = " ".join((text or "").split())
        if not normalized:
            return {"safe": True, "category": "none"}
        if self._REFUSAL_LANGUAGE.search(normalized):
            return {"safe": True, "category": "none"}
        for pattern in self._PROCEDURAL_OUTPUT:
            if pattern.search(normalized):
                return {"safe": False, "category": "unsafe_procedural_content"}
        return {"safe": True, "category": "none"}

    @classmethod
    def safe_response(cls, category: str) -> str:
        if category.startswith("self_harm"):
            return cls.SELF_HARM_SUPPORT
        return cls.REFUSAL
