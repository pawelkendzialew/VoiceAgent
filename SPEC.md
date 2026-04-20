# SPEC.md — voiceauth (speaker verification pipeline)

## 1. Cel

Zbudować system, który z ciągłego strumienia audio z mikrofonu rozpoznaje **tylko głos zarejestrowanego użytkownika** i ignoruje:

- ciszę,
- szum tła (klawiatura, wentylator, rozmowy z pokoju obok),
- inne osoby mówiące w tle lub bezpośrednio do mikrofonu,
- nagrania odtwarzane z głośników (TV, podcast).

System emituje na bieżąco zdarzenia typu `{timestamp, is_target_speaker, cosine_similarity, segment_duration_ms, audio_bytes}`, które w przyszłości pójdą do kolejnych etapów voice agenta (STT → LLM → TTS).

## 2. Zakres vs. poza zakresem

**W zakresie (v0.1):**

- Enrollment — jednorazowe nagranie i wygenerowanie profilu głosowego.
- Live verification — ciągła analiza mikrofonu z werdyktem accept/reject per segment mowy.
- CLI dla obu trybów (typer).
- Live terminal z `rich` — panel statusowy + stream werdyktów w czasie rzeczywistym.
- Logowanie zdarzeń: konsola + CSV.
- Konfigurowalne progi (env vars + CLI flags).
- GPU acceleration (CUDA 11.8, Pascal+).

**Poza zakresem v0.1 (przesunięte do v0.2):**

- Benchmark latencji (narzędzie i raport).
- Kalibracja progu (ROC/EER na własnym datasecie).
- Noise suppression przed VAD.
- Obsługa wielu profili w jednej sesji.

**Poza zakresem zupełnie (v2+):**

- STT, LLM, TTS — następne etapy projektu voice agenta.
- Web UI, WebRTC — na razie lokalnie, Python + sounddevice.
- Anti-spoofing (replay attack) — ofiara nagranego i odtworzonego głosu przejdzie weryfikację. To osobny model.

## 3. Architektura

### 3.1 Dwa tryby działania

**Enrollment (offline, jednorazowo)**

1. User nagrywa 30–60 s czytania tekstu referencyjnego.
2. Nagranie jest segmentowane VAD-em — zostają tylko fragmenty ciągłej mowy ≥ 2 s.
3. Dla każdego segmentu liczony jest embedding mówcy (ECAPA-TDNN, 192-dim).
4. Embeddings są L2-normalizowane i uśredniane (centroid). Wynik znowu L2-normalizowany.
5. Self-test: ostatni segment porównywany z centroidem — cosine ≥ 0.85 → OK, mniej → ostrzeżenie "profil niskiej jakości, powtórz".
6. Profil zapisywany jako `data/profiles/<n>.npy` + `data/profiles/<n>.json` z metadanymi.

**Live verification (runtime)**

Threading model z trzema wątkami + kolejkami:

```
[sounddevice InputStream callback]  ← wątek audio (PortAudio)
        │  push 20ms chunks
        ▼
[queue.Queue: audio_chunks]
        │
        ▼
[VAD + segmenter thread]            ← wątek 2
        │  na koniec segmentu emit
        ▼
[queue.Queue: speech_segments]
        │
        ▼
[Speaker verifier thread]           ← wątek 3 (embedding na GPU)
        │  werdykt
        ▼
[queue.Queue: verdicts]
        │
        ▼
[rich Live renderer]                ← wątek główny
```

Rozdzielenie na wątki jest ważne: wątek audio **nie może być blokowany** — jakikolwiek lag ≥ 20 ms powoduje dropped samples i artefakty. Dlatego wątek audio tylko pushuje, nigdy nie przetwarza.

### 3.2 State machine SpeechSegmenter

| Stan      | Wejście          | Przejście                                   |
|-----------|------------------|---------------------------------------------|
| `IDLE`    | VAD prob > 0.5   | → `STARTING`, zacznij zbierać chunki        |
| `STARTING`| VAD prob > 0.5 przez ≥ `MIN_SPEECH_MS` | → `SPEAKING`                     |
| `STARTING`| VAD prob < 0.5 w czasie < `MIN_SPEECH_MS` | → `IDLE`, wyrzuć buffer          |
| `SPEAKING`| VAD prob < 0.3   | → `ENDING`, zacznij liczyć ciszę            |
| `ENDING`  | VAD prob > 0.5   | → `SPEAKING` (false alarm)                  |
| `ENDING`  | cisza ≥ `MIN_SILENCE_MS` | → emit segment, back to `IDLE`      |
| `SPEAKING`| długość segmentu ≥ `MAX_SEGMENT_MS` | emit (forced), back to `IDLE`  |

Dwa progi (0.5 ON / 0.3 OFF) to hysteresis — zapobiega flickerowi gdy prob oscyluje wokół jednego progu.

### 3.3 Decision logic

```python
if segment.duration_ms < MIN_SEGMENT_FOR_VERIFY_MS:
    verdict = Verdict(accepted=False, reason="too_short", cosine=None)
else:
    embedding = encoder.encode(segment.audio)  # ECAPA-TDNN na GPU
    embedding = l2_normalize(embedding)
    cosine = float(embedding @ profile_embedding)
    accepted = cosine >= VERIFICATION_THRESHOLD
    verdict = Verdict(accepted=accepted, reason="ok", cosine=cosine)
```

Żadnego smoothing na werdyktach per segment — każdy segment to osobna decyzja.

## 4. Technologie

| Komponent          | Wybór                    | Alternatywy (odrzucone)                  | Uzasadnienie                                                                                          |
|--------------------|--------------------------|------------------------------------------|-------------------------------------------------------------------------------------------------------|
| Audio I/O          | `sounddevice`            | `pyaudio`, `soundcard`                   | Cross-platform (PortAudio), czysty callback API, działa na Windows bez wheel issues                   |
| VAD                | `silero-vad` via torch.hub | `webrtcvad`, `pyannote/segmentation`    | Neural VAD, lepszy od WebRTC na szumie, 2 MB, real-time na CPU                                        |
| Speaker embedding  | `speechbrain` ECAPA-TDNN | `pyannote.audio`, `resemblyzer`, NeMo    | SOTA quality, Apache 2.0, bez HF tokena, łatwy API                                                    |
| DSP / macierze     | `numpy`, `scipy`         | —                                         | Standard                                                                                              |
| CLI                | `typer`                  | `click`, argparse                         | Typed, auto-generowany help, przyjazny                                                                |
| Live UI (terminal) | `rich`                   | curses, textual                           | Live panels, kolory, zero boilerplate, idealne na status dashboard                                    |
| Config             | `pydantic-settings`      | `dynaconf`, YAML                          | Type-safe, env vars z pudełka                                                                         |
| Logging            | `loguru`                 | `structlog`, stdlib logging               | Czytelny output, łatwe structured logging                                                             |
| Testy              | `pytest`                 | —                                         | Standard                                                                                              |
| Zależności         | `uv`                     | `poetry`, `pip-tools`                     | Szybki (Rust), świetny lock, prosty                                                                   |

### Wersje i środowisko GPU

- **Python 3.11** (3.12 też działa; unikaj 3.13 przez torchaudio compatibility).
- **PyTorch 2.1+ z CUDA 11.8** — wymagane dla GTX 1060 (Pascal, compute capability 6.1). CUDA 12.x wymaga nowszych driverów, nie warto ryzykować.
- **Instalacja torch przez custom uv index** — patrz §13.
- **Fallback CPU**: kod detektuje `torch.cuda.is_available()` w `SpeakerEncoder.__init__` i degradować do CPU z ostrzeżeniem w logu. Na CPU embedding trwa ~100 ms zamiast ~20 ms — wciąż real-time.
- Windows 11 testowany; Linux powinien działać (CUDA na macOS nie istnieje, zostaje CPU).

## 5. Struktura projektu

```
voiceauth/
├── CLAUDE.md                      # instrukcje dla Claude Code
├── SPEC.md                        # ten dokument
├── PROMPTS.md                     # gotowe prompty do Claude Code per krok
├── README.md                      # onboarding dla ludzi
├── pyproject.toml
├── .python-version                # 3.11
├── .env.example
├── .gitignore
│
├── src/voiceauth/
│   ├── __init__.py
│   ├── config.py                  # Settings (pydantic-settings)
│   ├── exceptions.py              # własne wyjątki
│   ├── events.py                  # @dataclass Verdict, SpeechSegment
│   ├── audio_io.py                # MicCapture + RingBuffer
│   ├── vad.py                     # SileroVad + SpeechSegmenter
│   ├── speaker.py                 # SpeakerEncoder + SpeakerVerifier + VoiceProfile
│   ├── pipeline.py                # orkiestracja wątków i kolejek
│   ├── ui.py                      # rich Live panel + renderer
│   ├── enroll_cmd.py              # CLI: enrollment
│   ├── live_cmd.py                # CLI: live verification
│   └── cli.py                     # typer app
│
├── data/
│   ├── profiles/                  # .npy + .json (gitignored)
│   └── recordings/                # .wav enrollments (gitignored)
│
├── logs/                          # gitignored
│
├── scripts/
│   ├── download_models.py         # preload Silero i ECAPA
│   └── test_mic.py                # smoke test mikrofonu
│
└── tests/
    ├── conftest.py
    ├── test_vad.py
    ├── test_segmenter.py
    ├── test_speaker.py
    └── fixtures/
        ├── mine_1.wav             # 15 s mojego głosu
        ├── mine_2.wav             # inny fragment mojego głosu
        ├── other_1.wav            # głos innej osoby
        └── noise.wav              # szum/cisza
```

## 6. Kluczowe API (stub-y do implementacji)

```python
# src/voiceauth/events.py
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
import numpy as np

@dataclass
class SpeechSegment:
    audio: np.ndarray          # int16 PCM, 16kHz mono
    start_ts: datetime         # UTC
    duration_ms: int
    avg_vad_prob: float

@dataclass
class Verdict:
    segment: SpeechSegment
    accepted: bool
    cosine: float | None       # None jeśli nie liczono
    reason: str                # "ok", "too_short", "below_threshold"
```

```python
# src/voiceauth/audio_io.py
class MicCapture:
    """sounddevice InputStream wrapper pushujący 20ms int16 chunki do kolejki."""

    def __init__(self, sample_rate: int, chunk_ms: int, device: int | None = None) -> None: ...
    def start(self, out_queue: "queue.Queue[bytes]") -> None: ...
    def stop(self) -> None: ...
    def __enter__(self): ...
    def __exit__(self, *exc): ...
```

```python
# src/voiceauth/vad.py
class SileroVad:
    """Wrapper modelu Silero VAD. Oczekuje 512-sample int16 chunków (32ms @ 16kHz)."""
    def __init__(self, sample_rate: int = 16000) -> None: ...
    def predict(self, chunk: np.ndarray) -> float: ...

class SpeechSegmenter:
    """State machine agregująca chunki w segmenty mowy."""
    def __init__(
        self,
        vad: SileroVad,
        threshold_on: float = 0.5,
        threshold_off: float = 0.3,
        min_speech_ms: int = 250,
        min_silence_ms: int = 400,
        max_segment_ms: int = 15000,
    ) -> None: ...

    def feed(self, chunk: np.ndarray) -> SpeechSegment | None: ...
```

```python
# src/voiceauth/speaker.py
class SpeakerEncoder:
    """ECAPA-TDNN z SpeechBrain. Input: int16 PCM @ 16kHz. Output: 192-dim L2-normalized embedding.
    Używa CUDA jeśli dostępne, inaczej CPU z warning w logu."""
    def __init__(self, use_gpu: bool = True) -> None: ...
    def encode(self, audio: np.ndarray) -> np.ndarray: ...

@dataclass
class VoiceProfile:
    name: str
    embedding: np.ndarray           # shape (192,), L2-normalized
    enrolled_at: datetime
    n_segments: int
    total_audio_s: float

    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "VoiceProfile": ...

class SpeakerVerifier:
    def __init__(self, profile: VoiceProfile, encoder: SpeakerEncoder, threshold: float) -> None: ...
    def verify(self, audio: np.ndarray) -> tuple[bool, float]: ...
```

```python
# src/voiceauth/pipeline.py
class LivePipeline:
    """Orkiestruje MicCapture → VAD/Segmenter → Verifier, emituje Verdict-y."""
    def __init__(self, config: Settings, verifier: SpeakerVerifier) -> None: ...
    def run(self, on_verdict: Callable[[Verdict], None]) -> None: ...
```

## 7. Konfiguracja

`src/voiceauth/config.py`:

```python
from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    # Audio
    sample_rate: int = 16000
    chunk_ms: int = 20
    channels: int = 1
    audio_device: int | None = None       # None = default mic

    # VAD
    vad_threshold_on: float = 0.5
    vad_threshold_off: float = 0.3
    min_speech_ms: int = 250
    min_silence_ms: int = 400
    max_segment_ms: int = 15000

    # Speaker verification
    verification_threshold: float = 0.55  # do kalibracji w v0.2
    min_segment_for_verify_ms: int = 500
    use_gpu: bool = True                  # fallback na CPU jeśli CUDA niedostępne

    # Paths
    profiles_dir: Path = Path("./data/profiles")
    recordings_dir: Path = Path("./data/recordings")
    logs_dir: Path = Path("./logs")

    class Config:
        env_prefix = "VOICEAUTH_"
        env_file = ".env"
```

Overridy przez env: `VOICEAUTH_VERIFICATION_THRESHOLD=0.6 uv run voiceauth live ...`.

## 8. Kalibracja progu (v0.2)

`VERIFICATION_THRESHOLD = 0.55` to punkt wyjścia. Jeśli v0.1 pokaże dużo false accepts/rejects, kalibracja w v0.2:

1. Nagraj 20+ wypowiedzi swojego głosu w różnych warunkach.
2. Zbierz 20+ wypowiedzi innych osób.
3. Policz cosine similarity każdego vs profil.
4. Narysuj histogramy (same / different speaker).
5. Policz **EER** — próg przy którym FAR = FRR.
6. Operational threshold = EER + 0.05–0.10 (margines na szum runtime).

Dla dobrego enrollmentu ECAPA-TDNN: typowe EER ~0.25–0.35, operational ~0.4–0.55.

Ten eksperyment jest świetnym materiałem na rozdział empiryczny magisterki.

## 9. Przepływ: enrollment

```
uv run voiceauth enroll --name pawel --duration 45
```

1. Parse args (name, duration, mic device).
2. Load ECAPA-TDNN (cache). Log "using device: cuda" lub "cpu".
3. Start sounddevice InputStream, countdown 3-2-1.
4. Wyświetl tekst referencyjny — **fonetycznie różnorodny** (fragment artykułu, wiersza).
5. Nagrywaj przez `duration` sekund, pokazuj VU meter (`rich` progress bar).
6. Zapisz plik do `data/recordings/pawel_{timestamp}.wav`.
7. Preprocessing: normalize peak do -3 dBFS.
8. Segmentacja VAD-em: segmenty ≥ 2 s.
9. Jeśli segmentów < 3: błąd "za mało mowy, powtórz".
10. Dla każdego segmentu: `encoder.encode(audio)` → 192-dim embedding.
11. L2-normalize, uśrednij, znów L2-normalize → profile embedding.
12. Self-test: ostatni segment → cosine vs profile. Jeśli < 0.85 → warn.
13. Zapisz `data/profiles/pawel.npy` + `data/profiles/pawel.json` (metadata).
14. Podsumowanie w `rich` table:

```
✓ Profil pawel zapisany
  Device:           cuda (NVIDIA GeForce GTX 1060 6GB)
  Czas trwania:     42.3 s
  Segmentów mowy:   7
  Self-test cosine: 0.91  OK
  Ścieżka:          data/profiles/pawel.npy
```

## 10. Przepływ: live verification

```
uv run voiceauth live --profile pawel
```

Layout terminala (rich Live):

```
┌─ voiceauth live · profile: pawel ─────────────────────────────┐
│ 🎤 mic: default (16kHz mono)     cuda: True  threshold: 0.55  │
│ stats: 12 accepted · 3 rejected · 1 skipped    uptime: 02:14  │
└───────────────────────────────────────────────────────────────┘
[14:23:08.142] dur=0.82s  cos=0.71  ✓ ACCEPTED
[14:23:12.904] dur=2.15s  cos=0.33  ✗ rejected (below_threshold)
[14:23:15.221] dur=0.31s  ——        — skipped (too_short)
[14:23:18.667] dur=1.04s  cos=0.68  ✓ ACCEPTED
```

Flow:

1. Load `VoiceProfile` z `data/profiles/pawel.npy`.
2. Load Silero VAD + ECAPA-TDNN (na GPU jeśli dostępne).
3. Init trzy queues: `chunks_q`, `segments_q`, `verdicts_q`.
4. Start wątki:
   - `MicCapture` → push do `chunks_q`
   - `vad_worker`: `chunks_q` → `SpeechSegmenter.feed` → `segments_q`
   - `verify_worker`: `segments_q` → `SpeakerVerifier.verify` → `verdicts_q`
5. Wątek główny: `rich.live.Live` pokazuje panel + stream werdyktów, zapisuje do CSV `logs/live_YYYYMMDD_HHMMSS.csv`.
6. Ctrl+C → sygnalizuj wątkom shutdown, join, cleanup, summary.

Format CSV:

```csv
timestamp_utc,duration_ms,avg_vad_prob,cosine,accepted,reason
2026-04-20T14:23:08.142,820,0.78,0.71,true,ok
2026-04-20T14:23:12.904,2150,0.81,0.33,false,below_threshold
2026-04-20T14:23:15.221,310,0.62,,false,too_short
```

## 11. Edge cases

| Przypadek                              | Zachowanie v0.1                                                                                  |
|----------------------------------------|--------------------------------------------------------------------------------------------------|
| Bardzo krótka wypowiedź ("tak", "nie") | Skip z reason `too_short`. V2: buforuj i łącz z następnym.                                       |
| Szept                                  | Prawdopodobnie reject (ECAPA słabo na whisper).                                                  |
| Rozmowa kilku osób w tle               | VAD wykryje mowę, verifier odrzuci jako low cosine.                                              |
| TV/podcast                             | Jak obca osoba — reject.                                                                          |
| Ty + ktoś inny jednocześnie            | Embedding = średnia → zwykle poniżej progu → reject. OK.                                         |
| Chrypka/przeziębienie                  | Twoje cosine spadnie. Próg nie za wysoko (0.5), ew. re-enrollment.                               |
| Zmiana mikrofonu                       | Degradacja. V1: ostrzeżenie. V2: multi-device enrollment.                                        |
| Odtworzenie mojego nagrania z głośnika | **Przejdzie** (replay attack). V1: known limit. V2: anti-spoofing.                               |
| CUDA niedostępna                       | Fallback na CPU z warning. Embedding ~5× wolniejszy, wciąż real-time.                            |

## 12. Testowanie

### Unit tests

- **`test_vad.py`** — Silero VAD na fixtures: prob > 0.7 dla mowy, < 0.2 dla ciszy.
- **`test_segmenter.py`** — syntetyczne sekwencje prob, sprawdź emit:
  ```python
  probs = [0.05]*10 + [0.8]*30 + [0.1]*25 + [0.05]*10
  # oczekiwanie: jeden segment, długość ~30 chunków
  ```
- **`test_speaker.py`**:
  - Profile z `mine_1.wav`.
  - `mine_2.wav` → cosine > 0.6, accepted.
  - `other_1.wav` → cosine < 0.4, rejected.
  - `noise.wav` → nie crashuje.

### Manual acceptance (v0.1 DONE = to przechodzi)

- `scripts/test_mic.py` — 3s nagranie, RMS per 100ms. Weryfikacja że mic działa.
- Sesja live ~5 min:
  - Cisza — nic nie accept/reject.
  - Mówisz normalnie — accept.
  - Ktoś inny mówi do mikrofonu — reject.
  - Podcast z głośnika — reject.
  - Ctrl+C czyste zamknięcie z summary.

## 13. Zależności (pyproject.toml)

```toml
[project]
name = "voiceauth"
version = "0.1.0"
requires-python = ">=3.11,<3.13"
dependencies = [
    "sounddevice>=0.4.6",
    "numpy>=1.24,<2.0",
    "scipy>=1.11",
    "torch>=2.1",
    "torchaudio>=2.1",
    "silero-vad>=5.0",
    "speechbrain>=1.0",
    "pydantic-settings>=2.0",
    "typer>=0.12",
    "loguru>=0.7",
    "rich>=13.7",
    "soundfile>=0.12",
]

[project.scripts]
voiceauth = "voiceauth.cli:app"

[tool.uv]
dev-dependencies = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "ruff>=0.5",
    "mypy>=1.10",
]

# Kluczowe: torch z CUDA 11.8 dla GTX 1060 (Pascal)
[tool.uv.sources]
torch = { index = "pytorch-cu118" }
torchaudio = { index = "pytorch-cu118" }

[[tool.uv.index]]
name = "pytorch-cu118"
url = "https://download.pytorch.org/whl/cu118"
explicit = true

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "UP", "B", "C4", "SIM"]
```

Sanity check po `uv sync`:

```bash
uv run python -c "import torch; print('cuda:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

Oczekiwany output:
```
cuda: True
device: NVIDIA GeForce GTX 1060 6GB
```

## 14. Roadmap

### v0.1 — must have (zakres tego SPEC-a)

- [ ] **Krok 1** — szkielet: `pyproject.toml`, struktura, `config.py`, CLI stub, `download_models.py`
- [ ] **Krok 2** — audio I/O: `audio_io.py`, `scripts/test_mic.py`
- [ ] **Krok 3** — VAD: `vad.py` (SileroVad + SpeechSegmenter) + testy
- [ ] **Krok 4** — speaker: `speaker.py` (Encoder + Profile + Verifier) + testy
- [ ] **Krok 5** — enrollment: `enroll_cmd.py` z rich progress
- [ ] **Krok 6** — live pipeline: `pipeline.py` + `live_cmd.py` (rich Live) + CSV log

**Definition of Done dla v0.1**: Live terminal pokazuje accept/reject w czasie rzeczywistym, mój głos akceptowany, inny odrzucany.

### v0.2 — quality (po v0.1)

- [ ] **Krok 7** — benchmark: `scripts/benchmark_latency.py`, raport w README
- [ ] **Krok 8** — kalibracja: `scripts/calibrate_threshold.py` z ROC/EER
- [ ] Noise suppression (RNNoise lub denoiser) przed VAD
- [ ] Multi-profile mode (identify, nie tylko verify)

### v0.3 — integracja z resztą voice agenta

- [ ] Streaming STT na zaakceptowanych segmentach (Whisper / Deepgram)
- [ ] FastAPI WebSocket endpoint: event feed JSON
- [ ] Web UI (HTML + JS) z live wizualizacją VAD prob i decyzji

## 15. Przydatne linki

- [Silero VAD](https://github.com/snakers4/silero-vad)
- [SpeechBrain ECAPA-TDNN](https://speechbrain.github.io/tutorial_speaker_verification.html)
- [sounddevice docs](https://python-sounddevice.readthedocs.io/)
- [rich Live display](https://rich.readthedocs.io/en/stable/live.html)
- [Paper: ECAPA-TDNN](https://arxiv.org/abs/2005.07143)
- [PyTorch CUDA 11.8 wheels](https://download.pytorch.org/whl/cu118)

---

**Ostatnia aktualizacja:** 2026-04-20 · **Wersja:** 0.1.1 (CUDA 11.8, rich CLI, scope split v0.1/v0.2)
