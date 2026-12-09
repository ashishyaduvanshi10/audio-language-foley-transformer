"""Prompt validation, multilingual normalization, scene parsing, and description generation."""

from __future__ import annotations

import re

from foley.config import MAX_PROMPT_CHARS, AudioLayer, PromptAnalysis


MULTILINGUAL_FOLEY_LEXICON: dict[str, tuple[str, str]] = {
    # Hindi / Hinglish (Romanized)
    "baarish": ("rain", "hi"),
    "barish": ("rain", "hi"),
    "tez baarish": ("heavy rain", "hi"),
    "tez barish": ("heavy rain", "hi"),
    "kutta": ("dog", "hi"),
    "kutte": ("dog", "hi"),
    "bhaunkna": ("barking", "hi"),
    "bhaunk": ("barking", "hi"),
    "bhonk": ("barking", "hi"),
    "bhaunkne": ("barking", "hi"),
    "kaanch": ("glass", "hi"),
    "kanch": ("glass", "hi"),
    "tootna": ("breaking", "hi"),
    "tootne": ("breaking", "hi"),
    "darwaza": ("door", "hi"),
    "darwaja": ("door", "hi"),
    "hawa": ("wind", "hi"),
    "bijli": ("thunder", "hi"),
    "garaj": ("thunder", "hi"),
    "badal": ("thunder", "hi"),
    "kadmon": ("footsteps", "hi"),
    "kadam": ("footsteps", "hi"),
    "chalna": ("walking", "hi"),
    "chalne": ("walking", "hi"),
    "paani": ("water", "hi"),
    "pani": ("water", "hi"),
    "chhapak": ("water splash", "hi"),
    "aag": ("fire crackling", "hi"),
    # Hindi (Devanagari)
    "बारिश": ("rain", "hi"),
    "तेज बारिश": ("heavy rain", "hi"),
    "कुत्ता": ("dog", "hi"),
    "भौंकना": ("barking", "hi"),
    "भौंकने": ("barking", "hi"),
    "कांच": ("glass", "hi"),
    "टूटना": ("breaking", "hi"),
    "दरवाजा": ("door", "hi"),
    "हवा": ("wind", "hi"),
    "बिजली": ("thunder", "hi"),
    "गरज": ("thunder", "hi"),
    "कदम": ("footsteps", "hi"),
    "पानी": ("water", "hi"),
    "आग": ("fire crackling", "hi"),
    # Spanish
    "lluvia": ("rain", "es"),
    "trueno": ("thunder", "es"),
    "truenos": ("thunder", "es"),
    "perro": ("dog", "es"),
    "ladrando": ("barking", "es"),
    "pasos": ("footsteps", "es"),
    "puerta": ("door", "es"),
    "vidrio": ("glass", "es"),
    "cristal": ("glass", "es"),
    "roto": ("breaking", "es"),
    "viento": ("wind", "es"),
    "agua": ("water", "es"),
    "salpicaduras": ("water splashes", "es"),
    # French
    "pluie": ("rain", "fr"),
    "tonnerre": ("thunder", "fr"),
    "chien": ("dog", "fr"),
    "aboiement": ("barking", "fr"),
    "pas": ("footsteps", "fr"),
    "porte": ("door", "fr"),
    "verre": ("glass", "fr"),
    "brisé": ("breaking", "fr"),
    "vent": ("wind", "fr"),
    "eau": ("water", "fr"),
    "éclaboussures": ("water splashes", "fr"),
    # German
    "regen": ("rain", "de"),
    "donner": ("thunder", "de"),
    "hund": ("dog", "de"),
    "bellen": ("barking", "de"),
    "schritte": ("footsteps", "de"),
    "tür": ("door", "de"),
    "glas": ("glass", "de"),
    "wind": ("wind", "de"),
    "wasser": ("water", "de"),
}

STOPWORDS_NON_EN = {
    "aur", "ke", "ki", "ka", "mein", "me", "par", "se", "ek", "raha", "hai", "aawaj", "awaz",
    "y", "con", "en", "un", "una", "de", "la", "el", "et", "avec", "dans", "une", "le", "und", "mit",
}

AMBIENCE_KEYWORDS = (
    "rain", "drizzle", "downpour", "wind", "breeze", "gale", "storm", "traffic",
    "forest", "woods", "jungle", "crowd", "ocean", "waves", "sea", "river", "stream",
    "waterfall", "fire", "campfire", "crackling", "insects", "crickets", "ambience",
    "ambient", "room tone", "hum", "engine idling", "snowstorm",
)

PERIODIC_EVENT_KEYWORDS = (
    "footstep", "footsteps", "walking", "walk", "running", "jogging", "marching",
    "clock", "ticking", "typing", "keyboard", "heartbeat", "trotting", "gallop",
)

OCCASIONAL_EVENT_KEYWORDS = (
    "thunder", "lightning", "splash", "splashes", "puddle", "door", "slam", "creak",
    "knock", "glass", "shatter", "breaking", "bark", "barking", "howl", "bell",
    "horn", "siren", "bird", "chirp", "crash", "gunshot", "explosion", "bang", "drop",
    "laugh", "laughing", "laughter", "giggle", "chuckle", "scream", "applause", "cheering",
)

CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*(?:,|;|\bwith\b|\bduring\b|\bwhile\b|\bfollowed by\b|\bplus\b|\bamid\b)\s*",
    flags=re.IGNORECASE,
)

ADVERB_OR_MODIFIER_WORDS = {
    "loud", "loudly", "soft", "softly", "quiet", "quietly", "slow", "slowly",
    "fast", "quickly", "heavy", "heavily", "gentle", "gently", "steady", "steadily",
    "repeated", "repeatedly", "continuous", "continuously", "strongly", "clearly",
}


def _split_clauses_smart(text: str) -> list[str]:
    """Splits scene clauses while keeping adverbial pairs like 'repeatedly and loudly' intact."""
    primary = [c.strip(" .") for c in CLAUSE_SPLIT_PATTERN.split(text) if c.strip(" .")]
    out: list[str] = []
    for chunk in primary:
        parts = re.split(r"\s+\band\b\s+", chunk, flags=re.IGNORECASE)
        merged: list[str] = []
        for part in parts:
            p = part.strip(" .")
            if not p:
                continue
            words = {w.lower() for w in re.findall(r"[a-zA-Z]+", p)}
            if merged and words and words.issubset(ADVERB_OR_MODIFIER_WORDS):
                merged[-1] = f"{merged[-1]} and {p}"
            else:
                merged.append(p)
        out.extend(merged)
    return out


def _infer_atmosphere(normalized_prompt: str) -> str:
    lower = normalized_prompt.lower()
    if any(w in lower for w in ("rain", "thunder", "storm", "wet", "wind")):
        return "an immersive, moody outdoor storm atmosphere"
    if any(w in lower for w in ("forest", "birds", "crickets", "river", "fire", "campfire")):
        return "a calm, natural outdoor ambience"
    if any(w in lower for w in ("glass", "crash", "slam", "gunshot", "siren")):
        return "a sharp, high-impact acoustic atmosphere"
    if any(w in lower for w in ("dog", "footstep", "walking", "door")):
        return "a realistic, grounded everyday Foley environment"
    return "a natural, cohesive acoustic environment"


def build_scene_description(normalized_prompt: str, layers: list[AudioLayer]) -> str:
    """Generates a concise 2-3 line human description of the sounds, interaction, and mood."""
    atmosphere = _infer_atmosphere(normalized_prompt)
    if len(layers) <= 1:
        layer = layers[0]
        if layer.role == "ambience":
            return (
                f"Features continuous {layer.prompt.lower()} with smooth tonal evolution over time. "
                f"Natural amplitude variations sustain the texture cleanly without abrupt cuts, creating {atmosphere}."
            )
        return (
            f"Captures {layer.prompt.lower()} with clear transient detail and natural acoustic decay. "
            f"Events unfold with realistic spacing rather than static repetition, creating {atmosphere}."
        )

    ambience_layers = [l.prompt.lower() for l in layers if l.role == "ambience"]
    event_layers = [l.prompt.lower() for l in layers if l.role != "ambience"]
    present_text = ", ".join(l.prompt.lower() for l in layers)

    if ambience_layers and event_layers:
        interaction = (
            f"The steady {ambience_layers[0]} forms a continuous background bed while "
            f"{', '.join(event_layers)} interleave at organic intervals across the stereo field."
        )
    else:
        interaction = (
            "Multiple acoustic elements blend together across balanced stereo positions and realistic timing."
        )

    return f"Present sounds include {present_text}. {interaction} Together they create {atmosphere}."


class PromptProcessor:
    """Validates, normalizes, and decomposes Foley prompts into coherent audio layers."""

    def validate_prompt(self, prompt: str) -> str:
        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a text string.")
        cleaned = " ".join(prompt.strip().split())
        if not cleaned or not re.search(
            r"[a-zA-Z0-9\u0900-\u097F\u00C0-\u024F\u4e00-\u9fff\u0400-\u04FF]", cleaned
        ):
            raise ValueError(
                "Prompt is empty or invalid. Please describe a sound (e.g., 'heavy rain with distant thunder')."
            )
        if len(cleaned) < 2:
            raise ValueError("Prompt is too short. Please provide a descriptive sound prompt.")
        if len(cleaned) > MAX_PROMPT_CHARS:
            cleaned = cleaned[:MAX_PROMPT_CHARS].rsplit(" ", 1)[0] or cleaned[:MAX_PROMPT_CHARS]
        return cleaned

    def normalize_language(self, cleaned_prompt: str) -> tuple[str, str, bool, list[str]]:
        warnings: list[str] = []
        detected_langs: set[str] = set()
        translated = cleaned_prompt
        translation_applied = False

        for src in sorted(MULTILINGUAL_FOLEY_LEXICON, key=len, reverse=True):
            target, lang = MULTILINGUAL_FOLEY_LEXICON[src]
            pattern = re.compile(rf"\b{re.escape(src)}\b", flags=re.IGNORECASE) if src.isascii() else re.compile(re.escape(src))
            if pattern.search(translated):
                translated = pattern.sub(target, translated)
                detected_langs.add(lang)
                translation_applied = True

        if translation_applied:
            tokens = translated.split()
            filtered = [t for t in tokens if t.lower() not in STOPWORDS_NON_EN]
            if filtered:
                translated = " ".join(filtered)

        has_non_ascii = bool(re.search(r"[^\x00-\x7F]", translated))
        if has_non_ascii:
            warnings.append(
                "Prompt contains untranslated non-English characters; AudioLDM works best with English prompts."
            )
            detected_lang = "+".join(sorted(detected_langs)) if detected_langs else "non-en"
        elif detected_langs:
            detected_lang = "+".join(sorted(detected_langs))
        else:
            detected_lang = "en"

        return " ".join(translated.split()), detected_lang, translation_applied, warnings

    def _classify_clause(self, clause: str) -> str:
        lower = clause.lower()
        if any(re.search(rf"\b{re.escape(k)}\b", lower) for k in PERIODIC_EVENT_KEYWORDS):
            return "periodic_event"
        if any(re.search(rf"\b{re.escape(k)}\b", lower) for k in AMBIENCE_KEYWORDS):
            return "ambience"
        if any(re.search(rf"\b{re.escape(k)}\b", lower) for k in OCCASIONAL_EVENT_KEYWORDS):
            return "occasional_event"
        return "single"

    def _refine_layer_prompt(self, clause: str, role: str, context_hints: list[str]) -> str:
        text = clause.strip(" .")
        lower = text.lower()
        if "ghost" in lower and any(w in lower for w in ("laugh", "laughing", "laughter")):
            return "A creepy eerie person laughing loudly with echo"
        if any(w in lower for w in ("human laugh", "person laugh", "man laugh", "woman laugh")) or lower in (
            "laugh", "laughing", "laughter"
        ):
            return "A person laughing out loud naturally, clear human laughter"
        if role == "ambience":
            if "rain" in lower and "falling" not in lower:
                return f"{text} falling steadily"
            return text
        if role == "periodic_event":
            if "walking" in lower and "footstep" not in lower:
                text = f"footsteps {text}"
            for hint in context_hints:
                if hint not in text.lower() and any(
                    s in hint for s in ("wet", "gravel", "wood", "snow", "mud", "leaves", "pavement")
                ):
                    text = f"{text} on {hint}"
                    break
            return text
        return text

    def _compute_gain_and_timing(self, clause: str, role: str) -> tuple[float, float, float]:
        lower = clause.lower()
        gain_db = 0.0
        if role == "ambience":
            gain_db = -2.5
        elif role == "periodic_event":
            gain_db = -1.0
        elif role == "occasional_event":
            gain_db = -1.5

        if any(w in lower for w in ("distant", "far", "far away", "background", "soft", "subtle", "light")):
            gain_db -= 5.0
        if any(w in lower for w in ("loud", "heavy", "close", "nearby", "intense")):
            gain_db += 1.0

        if role == "periodic_event":
            if any(w in lower for w in ("running", "jogging")):
                return gain_db, 0.32, 0.48
            return gain_db, 0.55, 0.85

        if role == "occasional_event":
            if any(w in lower for w in ("continuously", "repeatedly", "constant", "rapid")):
                return gain_db, 1.0, 2.5
            if any(w in lower for w in ("thunder", "lightning")):
                return gain_db, 7.0, 16.0
            if any(w in lower for w in ("occasional", "sparse", "sometimes", "every few")):
                return gain_db, 4.0, 10.0
            return gain_db, 2.5, 6.5

        return gain_db, 0.0, 0.0

    def analyze(self, prompt: str, allow_scene_layering: bool = True) -> PromptAnalysis:
        cleaned = self.validate_prompt(prompt)
        normalized, lang, translated, warnings = self.normalize_language(cleaned)

        raw_clauses = _split_clauses_smart(normalized)
        meaningful_clauses = [
            c for c in raw_clauses if len(c.split()) >= 1 and c.lower() not in {"a", "an", "the", "in", "on"}
        ]

        if not allow_scene_layering or len(meaningful_clauses) <= 1:
            role = self._classify_clause(normalized)
            refined = self._refine_layer_prompt(normalized, role, [])
            gain_db, min_i, max_i = self._compute_gain_and_timing(normalized, role)
            layer = AudioLayer(
                name="Primary Layer",
                prompt=refined,
                role="single" if role != "ambience" else "ambience",
                gain_db=0.0,
                min_interval_s=min_i,
                max_interval_s=max_i,
                pan=0.0,
            )
            description = build_scene_description(normalized, [layer])
            return PromptAnalysis(
                original_prompt=prompt,
                normalized_prompt=normalized,
                detected_language=lang,
                translation_applied=translated,
                description=description,
                warnings=warnings,
                layers=[layer],
            )

        context_hints = re.findall(
            r"\b(?:wet road|wet pavement|gravel|wooden floor|muddy path|dry leaves)\b",
            normalized.lower(),
        )

        layers: list[AudioLayer] = []
        pan_cycle = [-0.25, 0.25, -0.15, 0.15]
        for idx, clause in enumerate(meaningful_clauses):
            role = self._classify_clause(clause)
            refined = self._refine_layer_prompt(clause, role, context_hints)
            gain_db, min_i, max_i = self._compute_gain_and_timing(clause, role)
            pan = 0.0 if role == "ambience" else pan_cycle[idx % len(pan_cycle)]
            layers.append(
                AudioLayer(
                    name=f"Layer {idx + 1}",
                    prompt=refined,
                    role=role,
                    gain_db=gain_db,
                    min_interval_s=min_i,
                    max_interval_s=max_i,
                    pan=pan,
                )
            )

        layers.sort(key=lambda l: 0 if l.role == "ambience" else 1)
        description = build_scene_description(normalized, layers)

        return PromptAnalysis(
            original_prompt=prompt,
            normalized_prompt=normalized,
            detected_language=lang,
            translation_applied=translated,
            description=description,
            warnings=warnings,
            layers=layers,
        )
