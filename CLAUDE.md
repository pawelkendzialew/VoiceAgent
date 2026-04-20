# CLAUDE.md

Ten plik jest czytany przez Claude Code przy starcie sesji w tym projekcie. Zawiera konwencje, stan prac i zasady współpracy.

## Czym jest ten projekt

`voiceauth` — pipeline ciągłej weryfikacji mówcy. Cel: z strumienia audio z mikrofonu rozpoznawać **tylko głos zarejestrowanego użytkownika**, ignorując szum, innych mówiących i ciszę. To pierwszy moduł większego projektu voice agenta (reaktywny voicebot z STT → LLM → TTS).

**Pełna specyfikacja techniczna jest w `SPEC.md` — to source of truth.** Zanim cokolwiek zaczniesz, przeczytaj `SPEC.md` i upewnij się że rozumiesz sekcje 3 (architektura), 6 (API), 7 (config).

**Gotowe prompty dla kolejnych kroków są w `PROMPTS.md`.** Pracujesz krok po kroku — po każdym commit, aktualizacja statusu w tym pliku, następny prompt.

## Stack

- **Python 3.11**
- **PyTorch 2.1+ z CUDA 11.8** (GTX 1060, Pascal) — instalacja przez custom uv index, patrz `pyproject.toml`
- **sounddevice** — mikrofon (PortAudio)
- **silero-vad** (torch.hub) — VAD
- **speechbrain** ECAPA-TDNN — speaker embeddings
- **typer, rich, loguru, pydantic-settings** — CLI/UI/logging/config
- **pytest** — testy

Zarządzanie zależnościami: **`uv`**. Wszystkie komendy uruchamiaj przez `uv run ...`.

## Struktura

```
src/voiceauth/
  config.py        — Settings (pydantic-settings)
  exceptions.py    — własne wyjątki
  events.py        — dataclasses: Verdict, SpeechSegment
  audio_io.py      — MicCapture, sounddevice callback
  vad.py           — SileroVad + SpeechSegmenter (state machine)
  speaker.py       — SpeakerEncoder, SpeakerVerifier, VoiceProfile
  pipeline.py      — LivePipeline: orkiestracja wątków
  ui.py            — rich Live panel + renderer
  enroll_cmd.py    — komenda CLI: enrollment
  live_cmd.py      — komenda CLI: live verification
  cli.py           — typer app

data/profiles/     — .npy embeddings (GITIGNORED)
data/recordings/   — .wav enrollments (GITIGNORED)
logs/              — live session logs (GITIGNORED)
scripts/           — helpery poza pakietem
tests/             — pytest
```

## Najczęstsze komendy

```bash
# Instalacja/aktualizacja zależności
uv sync

# Weryfikacja CUDA (po instalacji)
uv run python -c "import torch; print('cuda:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
# Oczekiwane: cuda: True + device: NVIDIA GeForce GTX 1060 6GB

# Preload modeli (Silero + ECAPA) — raz po instalacji
uv run python scripts/download_models.py

# Smoke test mikrofonu
uv run python scripts/test_mic.py

# Enrollment
uv run voiceauth enroll --name pawel --duration 45

# Live verification
uv run voiceauth live --profile pawel

# Testy
uv run pytest -v
uv run pytest tests/test_vad.py -v    # pojedynczy plik

# Lint + typecheck
uv run ruff check .
uv run ruff format .
uv run mypy src/
```

## Konwencje kodu

- **Typing**: pełne type hints wszędzie. Na górze każdego pliku `from __future__ import annotations`.
- **Docstrings**: Google style. Moduły wewnętrzne — PL OK. Public API — EN.
- **Logging**: **tylko `loguru`**. Nie używaj `print()` poza `cli.py` i skryptami w `scripts/`.
- **Error handling**: własne wyjątki w `voiceauth/exceptions.py` (`EnrollmentError`, `AudioDeviceError`, `ProfileNotFoundError`). Nie łap gołego `Exception`.
- **Config**: nigdy hardcoded progi/ścieżki. Wszystko przez `Settings` z `config.py` (env vars lub CLI flags).
- **Audio format**: **int16 PCM, 16 kHz, mono** przez cały pipeline. Konwersje tylko na wejściu jeśli trzeba. Nie rób float32 bez powodu.
- **Timestamps**: UTC, `datetime.now(timezone.utc)`. Format loga: `HH:MM:SS.mmm`.
- **Numpy arrays**: `np.ndarray` w type hints, dokumentuj shape i dtype w docstringu (`# shape: (N,), dtype: int16`).
- **Commits**: conventional commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`).

## Zasady architektoniczne (NIE LEKCEWAŻYĆ)

1. **Wątek audio (sounddevice callback) tylko pushuje do kolejki**. Żadnego przetwarzania, ML, I/O. Każda milisekunda lagu = dropped samples.
2. **Hysteresis w VAD (dwa progi)** — nie redukuj do jednego, flickeruje.
3. **Embedding liczony tylko na segmentach ≥ `MIN_SEGMENT_FOR_VERIFY_MS`**. Krótsze są niemiarodajne. Skip z reason `too_short`.
4. **Profil embeddingu jest L2-normalizowany**. Cosine similarity zakłada znormalizowane wektory.
5. **`SpeakerEncoder` z fallbackiem na CPU**: jeśli `torch.cuda.is_available()` zwróci False, loguj warning i jedź dalej.
6. **Nie commituj `data/profiles/` ani `data/recordings/`**. To dane biometryczne.

## Czego NIE robić

- **Nie** używaj `pyaudio` — problemy z Windows wheels. Zostajemy przy `sounddevice`.
- **Nie** dodawaj kolejnych backendów "na wszelki wypadek" (drugi VAD, drugi encoder). Silero + ECAPA to wybór.
- **Nie** mieszaj asyncio z threading. V1 to threading + `queue.Queue`. Asyncio dojdzie dopiero przy warstwie sieciowej (v0.3).
- **Nie** rób optymalizacji przed benchmarkiem. Najpierw zmierz (to v0.2 swoją drogą).
- **Nie** twórz nowych plików jeśli rzecz pasuje do istniejącego modułu. Rozrośnięcie `speaker.py` do 400 linii jest OK.
- **Nie** używaj `print()` w module code. Tylko `loguru`.
- **Nie** akceptuj segmentów krótszych niż `MIN_SEGMENT_FOR_VERIFY_MS`. Reason `too_short`, nie próbuj werdyktu.
- **Nie** używaj `torch>=2.5` bez potrzeby — trzymamy 2.1+ z CUDA 11.8 dla kompatybilności z Pascalem.

## Workflow z użytkownikiem

Projekt jest implementowany krok po kroku — roadmapa v0.1 w `SPEC.md` §14, gotowe prompty w `PROMPTS.md`. **Jeden krok = jedna sesja pracy**. Każdy krok kończy się:

1. Kod działa (kryteria w `PROMPTS.md` dla danego kroku).
2. Testy przechodzą (`uv run pytest`).
3. Ruff czysty (`uv run ruff check .`).
4. `README.md` zaktualizowany jeśli doszły nowe komendy.
5. Checkbox kroku w sekcji "Stan prac" poniżej → `[x]`.

**Zanim zaczniesz duży task, podsumuj w 3-5 punktach co masz zamiar zrobić i poczekaj na potwierdzenie.** Nie wchodzimy w tryb "zapomnij o 100 linii kodu bo poszedłeś w złą stronę".

## Stan prac

### v0.1 — must have

- [ ] **Krok 1** — szkielet projektu
- [ ] **Krok 2** — audio I/O (MicCapture + test_mic.py)
- [ ] **Krok 3** — VAD (SileroVad + SpeechSegmenter + testy)
- [ ] **Krok 4** — speaker (Encoder + Profile + Verifier + testy)
- [ ] **Krok 5** — enrollment CLI
- [ ] **Krok 6** — live pipeline + rich Live terminal

**DoD v0.1**: `uv run voiceauth live --profile pawel` pokazuje w terminalu accept/reject w czasie rzeczywistym. Mój głos akceptowany, inny odrzucany.

### v0.2 — quality (nie dotyczy tej iteracji)

- [ ] Krok 7 — benchmark latencji
- [ ] Krok 8 — kalibracja progu (ROC/EER)
- [ ] Noise suppression przed VAD
- [ ] Multi-profile identify mode

## Środowisko

- **OS**: Windows 11 — ale kod ma być cross-platform.
- **GPU**: NVIDIA GeForce GTX 1060 6GB (Pascal, CUDA 11.8). Fallback na CPU zaimplementowany w `SpeakerEncoder`.
- **Terminal**: Git Bash (unikaj cmd.exe — problemy z kolorami `rich`/loguru i encoding).
- **Editor**: VS Code + Claude Code.
- **Python**: 3.11 z `uv` (`.python-version` w repo).

## Przydatne konteksty przy debug

- **`torch.cuda.is_available()` zwraca False** → sprawdź drivery NVIDIA (`nvidia-smi` w Git Bashu), sprawdź że `uv sync` zainstalował torch z indexu `pytorch-cu118` (nie zwykły z PyPI bez CUDA). Reinstall: `uv sync --reinstall-package torch`.
- **sounddevice nie widzi mikrofonu** → `uv run python -c "import sounddevice as sd; print(sd.query_devices())"` i sprawdź indexes. Ustaw `VOICEAUTH_AUDIO_DEVICE=<index>`.
- **Silero VAD zawiesza się przy pierwszym uruchomieniu** → pobiera model z torch.hub (~2 MB). Jeśli bez neta, odpal `scripts/download_models.py` wcześniej.
- **SpeechBrain wyrzuca błąd o brakujących plikach** → pierwsze uruchomienie pobiera ECAPA (~80 MB) do `~/.cache/speechbrain/`. Preload przez `download_models.py`.
- **Werdykty zawsze `rejected`** → sprawdź czy profil policzony na tym samym mikrofonie. Enrollment na laptopie, live na słuchawkach USB = różne embeddingi, nie zadziała.
- **"too_short" dla każdego segmentu** → za wysoki `min_silence_ms` albo bardzo szybka mowa ciągła. Dobierz empirycznie w `config.py`.
- **Rich Live krzaczy się w cmd.exe** → użyj Git Basha albo Windows Terminala z PowerShellem. Cmd.exe ma problemy z Unicode i ANSI.

---

**Wersja:** 0.1.1 · **Ostatnia aktualizacja:** 2026-04-20
