---
name: Project voiceauth — context
description: voiceauth is a speaker-verification pipeline MVP (v0.1) with 6 sequential steps tracked in PROMPTS.md
type: project
---

Projekt `voiceauth` w `c:/Users/MSI/Desktop/VoiceAgent`.

**Why:** pierwszy moduł większego voice agenta (STT→LLM→TTS) i materiał do magisterki.

**How to apply:**
- Source of truth: `SPEC.md` (§3 architektura, §6 API, §7 config, §14 roadmap).
- Workflow: gotowe prompty dla kroków 1–6 w `PROMPTS.md` — jeden krok = jedna sesja = jeden commit (conventional commits: `feat:`, `fix:` itd.).
- Stan prac (v0.1): wszystkie 6 kroków jeszcze niezrobione (checklist w `CLAUDE.md` pod "Stan prac").
- Zasady architektoniczne (NIE łamać): wątek audio callback tylko pushuje do kolejki, hysteresis VAD 0.5/0.3, embedding tylko na segmentach ≥ MIN_SEGMENT_FOR_VERIFY_MS, profil L2-normalizowany, fallback CPU jeśli brak CUDA, `data/profiles/` i `data/recordings/` są gitignored (dane biometryczne).
- Stack: Python 3.11, uv, PyTorch 2.1+ CUDA 11.8, sounddevice, silero-vad, speechbrain ECAPA-TDNN, typer, rich, loguru, pydantic-settings, pytest.
