# services/oblique/memory_qa.py
"""
Oblique AI Local-First Memory Retrieval, Correction & Learning Controller.

Runs BEFORE any external AI provider:
1. Extracts explicit user-provided profile facts & corrections into ProfileMemory
   and SQLite profile_memory_audit (with supersession audit trail).
2. Answers identity/profile queries in English and Bengali directly from
   persistent memory with zero Groq/Gemini/Ollama calls.
3. Emits real memory lifecycle events (MEMORY_CREATED, MEMORY_UPDATED,
   USER_CORRECTION_APPLIED, MEMORY_RETRIEVED).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from services.memory.memory_manager import MemoryManager
from services.oblique.experience_memory import ObliqueExperienceMemory

_BENGALI_CHAR_RE = re.compile(r"[\u0980-\u09FF]")

# English & Bengali profile/identity query patterns
_ASK_FULL_NAME_RE = re.compile(
    r"^(?:"
    r"(?:what(?:'s|\s+is)\s+)?my\s+full\s+name|"
    r"full\s+name|"
    r"tell\s+me\s+my\s+full\s+name|"
    r"do\s+you\s+know\s+who\s+i\s+am|"
    r"who\s+am\s+i|"
    r"আমার\s+পুরো\s+নাম\s+কী|"
    r"তুমি\s+কি\s+জানো\s+আমি\s+কে"
    r")\??$",
    re.I,
)

_ASK_NAME_RE = re.compile(
    r"^(?:"
    r"what(?:'s|\s+is)\s+my\s+name|"
    r"tell\s+me\s+my\s+name|"
    r"what\s+name\s+do\s+you\s+have\s+for\s+me|"
    r"আমার\s+নাম\s+কী|"
    r"আমার\s+নাম\s+কি"
    r")\??$",
    re.I,
)

_ASK_NICKNAME_RE = re.compile(
    r"^(?:"
    r"what\s+(?:do|should)\s+you\s+call\s+me|"
    r"how\s+(?:do|should)\s+you\s+call\s+me|"
    r"what(?:'s|\s+is)\s+my\s+(?:preferred\s+name|nickname)|"
    r"tell\s+me\s+my\s+(?:preferred\s+name|nickname)|"
    r"আমাকে\s+কী\s+নামে\s+ডাকবে|"
    r"আমাকে\s+কি\s+নামে\s+ডাকবে|"
    r"আমার\s+ডাকনাম\s+কী"
    r")\??$",
    re.I,
)

_ASK_LOCATION_RE = re.compile(
    r"^(?:where\s+do\s+i\s+live|what(?:'s|\s+is)\s+my\s+(?:location|city))\??$",
    re.I,
)

_ASK_COLOR_RE = re.compile(
    r"^(?:what(?:'s|\s+is)\s+my\s+favou?rite\s+colou?r)\??$",
    re.I,
)

_ASK_EDUCATION_RE = re.compile(
    r"^(?:"
    r"what\s+(?:am\s+i|are\s+you)\s+studying|"
    r"where\s+(?:do\s+i|am\s+i)\s+study(?:ing)?|"
    r"what(?:'s|\s+is)\s+my\s+(?:education|degree|course|university|college)|"
    r"tell\s+me\s+about\s+my\s+education"
    r")\??$",
    re.I,
)

_PURE_PROFILE_STATEMENT_RE = re.compile(
    r"^(?:"
    r"(?:my\s+(?:full\s+)?name\s+is|you\s+can\s+call\s+me|call\s+me|the\s+correct\s+spelling\s+is|"
    r"i\s+live\s+in|my\s+favou?rite\s+colou?r\s+is|my\s+(?:preferred\s+name|nickname)\s+is|"
    r"i\s+am\s+(?:currently\s+)?(?:pursuing|studying|doing))"
    r"[^?!]+[.!]?\s*)+$",
    re.I,
)


@dataclass
class MemoryObservationOutcome:
    events: List[str] = field(default_factory=list)
    updated_keys: Dict[str, Any] = field(default_factory=dict)
    is_correction: bool = False
    direct_reply: Optional[str] = None


class ObliqueMemoryController:
    """Coordinates persistent profile learning, correction precedence, and local QA."""

    def __init__(
        self,
        *,
        memory: MemoryManager,
        experience_memory: ObliqueExperienceMemory,
    ) -> None:
        self.memory = memory
        self.experience_memory = experience_memory

    def observe_and_learn(self, text: str, *, source: str = "text") -> MemoryObservationOutcome:
        cleaned = (text or "").strip()
        outcome = MemoryObservationOutcome()
        if not cleaned:
            return outcome

        extraction = self.memory.extractor.extract(cleaned, source=source)
        if not extraction.profile_updates and not extraction.chroma_memories:
            return outcome

        previous_profile = self.memory.get_profile()
        # Allow explicit user profile statements to update if not locked, or if correction
        if extraction.profile_updates:
            self.memory.profile_memory.update(
                extraction.profile_updates,
                force=extraction.is_correction,
                source=source,
            )
            status_tag = (
                "explicitly_corrected" if extraction.is_correction else "explicitly_stated"
            )
            for k, v in extraction.profile_updates.items():
                self.experience_memory.record_profile_fact(
                    key=k,
                    value=str(v),
                    source=source,
                    verification_status=status_tag,
                    confidence=1.0,
                    supersede_existing=extraction.is_correction,
                )
            outcome.updated_keys = dict(extraction.profile_updates)
            outcome.is_correction = extraction.is_correction
            if extraction.is_correction:
                outcome.events.append("USER_CORRECTION_APPLIED")
            elif any(k in previous_profile for k in extraction.profile_updates):
                outcome.events.append("MEMORY_UPDATED")
            else:
                outcome.events.append("MEMORY_CREATED")

        # Also persist non-profile facts (preferences, projects, goals, notes)
        if extraction.chroma_memories:
            self.memory.observe(cleaned, metadata={"source": source})
            if not outcome.events:
                outcome.events.append("MEMORY_CREATED")

        # If the user's message is purely a profile statement/correction, confirm locally (0 cloud calls)
        if extraction.profile_updates and _PURE_PROFILE_STATEMENT_RE.match(cleaned):
            profile = self.memory.get_profile()
            parts: List[str] = []
            if "name" in extraction.profile_updates:
                parts.append(f"your name is {profile.get('name')}")
            if "nickname" in extraction.profile_updates:
                parts.append(f"I'll call you {profile.get('nickname')}")
            if "preferred_spelling" in extraction.profile_updates:
                parts.append(f"spelling is {profile.get('preferred_spelling')}")
            if "location" in extraction.profile_updates:
                parts.append(f"you live in {profile.get('location')}")
            if "favorite_color" in extraction.profile_updates:
                parts.append(f"your favorite color is {profile.get('favorite_color')}")
            if "education_status" in extraction.profile_updates:
                edu_str = str(profile.get("education_status"))
                if profile.get("institution"):
                    edu_str += f" at {profile.get('institution')}"
                parts.append(edu_str.lower())
            if parts:
                verb = "Updated" if extraction.is_correction else "Remembered"
                outcome.direct_reply = f"{verb}: " + ", and ".join(parts) + "."

        return outcome

    def try_answer_locally(self, text: str) -> Optional[tuple[str, str]]:
        """
        Return (answer, event_name) if persistent memory can answer locally
        with zero external AI calls; otherwise None.
        """
        cleaned = " ".join((text or "").strip().split())
        if not cleaned:
            return None

        profile = self.memory.get_profile()
        full_name = str(profile.get("name") or "").strip()
        nickname = str(profile.get("nickname") or "").strip()
        is_bn = bool(_BENGALI_CHAR_RE.search(cleaned))

        if _ASK_FULL_NAME_RE.match(cleaned):
            if full_name:
                if is_bn:
                    reply = f"আপনার পুরো নাম {full_name}।" + (f" আমি আপনাকে {nickname} বলে ডাকি।" if nickname else "")
                else:
                    reply = f"Your full name is {full_name}." + (f" I call you {nickname}." if nickname else "")
                return reply, "MEMORY_RETRIEVED"
            return None

        if _ASK_NAME_RE.match(cleaned):
            if full_name or nickname:
                if is_bn:
                    reply = f"আপনার নাম {full_name or nickname}।" + (
                        f" আমি আপনাকে {nickname} নামে ডাকি।" if (full_name and nickname) else ""
                    )
                else:
                    reply = f"Your name is {full_name or nickname}." + (
                        f" I call you {nickname}." if (full_name and nickname) else ""
                    )
                return reply, "MEMORY_RETRIEVED"
            return None

        if _ASK_NICKNAME_RE.match(cleaned):
            if nickname or full_name:
                target = nickname or full_name
                if is_bn:
                    reply = f"আমি আপনাকে {target} নামে ডাকব।"
                else:
                    reply = f"I should call you {target}."
                return reply, "MEMORY_RETRIEVED"
            return None

        if _ASK_LOCATION_RE.match(cleaned) and profile.get("location"):
            return f"You live in {profile['location']}.", "MEMORY_RETRIEVED"

        if _ASK_COLOR_RE.match(cleaned) and profile.get("favorite_color"):
            return f"Your favorite color is {profile['favorite_color']}.", "MEMORY_RETRIEVED"

        if _ASK_EDUCATION_RE.match(cleaned) and (profile.get("education_status") or profile.get("institution")):
            edu = str(profile.get("education_status") or "Studying").strip()
            inst = str(profile.get("institution") or "").strip()
            # Format cleanly: "You are currently pursuing MBA at Calcutta University."
            if edu.lower().startswith("currently pursuing "):
                deg = edu[len("currently pursuing ") :].strip()
                msg = f"You are currently pursuing {deg}" + (f" at {inst}." if inst else ".")
            else:
                msg = f"{edu}" + (f" at {inst}." if inst else ".")
            return msg, "MEMORY_RETRIEVED"

        return None

    def inspect_memories(self) -> Dict[str, Any]:
        return {
            "profile": self.memory.get_profile(),
            "superseded": self.memory.profile_memory.get_superseded_history(),
            "audit": self.experience_memory.get_active_profile_audit(),
        }

    def delete_memory(self, key: str) -> bool:
        removed = self.memory.profile_memory.remove_value(key, force=True)
        self.experience_memory.delete_profile_fact(key)
        return removed
