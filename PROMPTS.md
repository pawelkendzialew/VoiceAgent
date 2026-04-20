# PROMPTS.md — gotowe prompty do Claude Code

Każda sesja pracy nad voiceauth = jeden prompt z tego pliku. Po ukończeniu kroku:
1. Review kodu.
2. `git add . && git commit -m "feat: krok N — ..."`.
3. Zaznacz checkbox w `CLAUDE.md` → `[x]`.
4. Następny prompt.

**Zasada**: nie łącz dwóch kroków w jednej sesji. Dostaniesz za duży diff i trudny review.

---

## Krok 1 — Szkielet projektu

**Cel**: Działający fundament — zależności instalują się, CUDA działa, modele się pobierają, CLI odpala się i pokazuje help.

**Definition of Done**:
- [ ] `uv sync` kończy się sukcesem
- [ ] `uv run python -c "import torch; print(torch.cuda.is_available())"` → `True`
- [ ] `uv run python -c "import torch; print(torch.cuda.get_device_name(0))"` → `NVIDIA GeForce GTX 1060 6GB`
- [ ] `uv run python scripts/download_models.py` pobiera Silero i ECAPA bez błędów
- [ ] `uv run voiceauth --help` pokazuje komendy `enroll` i `live`
- [ ] `uv run voiceauth enroll` i `uv run voiceauth live` rzucają `NotImplementedError("TODO: Krok N")`
- [ ] Checkbox Krok 1 w CLAUDE.md = `[x]`

**Prompt (wklej do Claude Code):**

```
Przeczytaj CLAUDE.md i SPEC.md. Zanim cokolwiek zaczniesz kodować, potwierdź w 1-2 zdaniach każdy punkt:
1. Jak wygląda podział na wątki w pipeline live i dlaczego wątek audio nie może nic przetwarzać
2. Dlaczego VAD ma dwa progi (0.5/0.3) a nie jeden
3. Co dokładnie jest zapisywane jako profil głosowy po enrollmencie

Gdy potwierdzisz, zrób Krok 1 — szkielet projektu:

- pyproject.toml zgodnie z SPEC.md §13 (WSZYSTKIE zależności), włączając sekcje [tool.uv.sources] i [[tool.uv.index]] dla torch z CUDA 11.8 (mam GTX 1060)
- .python-version z "3.11"
- Struktura katalogów jak w SPEC.md §5 (src/voiceauth, data/profiles, data/recordings, logs, scripts, tests)
- src/voiceauth/__init__.py (z __version__ = "0.1.0")
- src/voiceauth/config.py — klasa Settings (pydantic-settings) z domyślnymi wartościami z SPEC.md §7, włącznie z use_gpu=True
- src/voiceauth/exceptions.py — EnrollmentError, AudioDeviceError, ProfileNotFoundError (wszystkie dziedziczą po własnym VoiceauthError)
- src/voiceauth/cli.py — typer app, dwie komendy: enroll(name: str, duration: int = 45) i live(profile: str), obie rzucają NotImplementedError("TODO: Krok 5") / ("TODO: Krok 6")
- scripts/download_models.py — preload Silero VAD przez torch.hub (torch.hub.load('snakers4/silero-vad', 'silero_vad')) i ECAPA-TDNN z speechbrain (speechbrain.inference.SpeakerRecognition.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")). Po pobraniu wypisz rozmiar każdego cache.
- .gitignore — Python standardowy + data/profiles/*, data/recordings/*, logs/*, .env (nie .env.example)
- .env.example — wszystkie zmienne VOICEAUTH_* z komentarzami
- README.md — tylko overview, setup instrukcja (uv sync, download_models, test_mic), i "patrz SPEC.md dla szczegółów, PROMPTS.md dla kolejnych kroków"

NIE implementuj żadnej logiki biznesowej. Tylko kościec.

Na koniec odpal:
1. uv sync
2. uv run python -c "import torch; print('cuda:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
3. uv run python scripts/download_models.py
4. uv run voiceauth --help

Pokaż mi output każdej komendy. Jak działa, zaktualizuj checkbox Kroku 1 w CLAUDE.md na [x].
```

---

## Krok 2 — Audio I/O

**Cel**: Czytanie mikrofonu w 20ms chunkach, push do kolejki, weryfikacja że sygnał dociera.

**Definition of Done**:
- [ ] `src/voiceauth/audio_io.py` z `MicCapture` (context manager, callback push do `queue.Queue`)
- [ ] `scripts/test_mic.py` nagrywa 3 s, pokazuje RMS per 100 ms w terminalu (rich)
- [ ] Widać różnicę między ciszą a mową (RMS rośnie gdy mówię)
- [ ] Brak droppeds samples (sounddevice callback nie blokuje się)
- [ ] `tests/test_audio_io.py` — minimalny test RingBuffera / formatu chunków
- [ ] Checkbox Krok 2 w CLAUDE.md = `[x]`

**Prompt:**

```
Przeczytaj CLAUDE.md (sekcja "Zasady architektoniczne") i SPEC.md §3.1, §6 (API MicCapture).

Zrób Krok 2 — audio I/O:

1. src/voiceauth/audio_io.py:
   - Klasa MicCapture z API jak w SPEC.md §6
   - Używa sounddevice.InputStream z blocksize odpowiadającym chunk_ms @ sample_rate (dla 20ms @ 16kHz = 320 samples)
   - dtype='int16', channels z config
   - W callbacku: konwersja indata (numpy int16) na bytes, push do out_queue (nonblocking, drop jeśli pełna z warnem w loguru)
   - Context manager (__enter__/__exit__) dla clean start/stop
   - Parametr device opcjonalny (None = default)
   - Loguj start (device name, sample_rate, chunk size) przez loguru
   - Obsłuż sounddevice.PortAudioError → rzuć AudioDeviceError z sensownym message

2. scripts/test_mic.py:
   - Parse arg --duration (default 3s), --device (default None)
   - Użyj MicCapture, zbieraj chunki przez duration
   - Co 100ms policz RMS z zebranych chunków (int16 → float, sqrt(mean(x**2)))
   - Pokazuj live w rich.progress lub rich.live z prostym bar "[████████░░░░] RMS: 1234 | mic OK"
   - Na koniec: summary z min/max/avg RMS
   - Jeśli avg RMS < 50 → warning "mic prawdopodobnie nie łapie"

3. tests/test_audio_io.py:
   - Test że MicCapture oblicza poprawnie blocksize z chunk_ms i sample_rate (bez uruchamiania streamu)
   - Test że context manager wywołuje stop() przy wyjściu (mock sounddevice)
   - Jeśli łatwe — integration test z dummy device, bez nagrywania

Odpal:
- uv run python scripts/test_mic.py
- uv run pytest tests/test_audio_io.py -v

Pokaż mi output. Checkbox Krok 2 → [x].
```

---

## Krok 3 — VAD + Segmenter

**Cel**: Wykrywanie mowy w strumieniu chunków, agregacja do segmentów ze stan-maszyną.

**DoD**:
- [ ] `src/voiceauth/vad.py` z `SileroVad` i `SpeechSegmenter`
- [ ] `tests/test_vad.py` — Silero na fixtures (mowa vs cisza)
- [ ] `tests/test_segmenter.py` — syntetyczne sekwencje prob, sprawdzenie emit
- [ ] Testy przechodzą
- [ ] Checkbox Krok 3 → `[x]`

**Prompt:**

```
Przeczytaj SPEC.md §3.2 (state machine) i §6 (API SileroVad, SpeechSegmenter).

Zrób Krok 3 — VAD + Segmenter:

1. src/voiceauth/vad.py:
   - Klasa SileroVad:
     * __init__: load model przez torch.hub.load('snakers4/silero-vad', 'silero_vad', trust_repo=True)
     * Device wybór: cuda jeśli dostępne (Silero jest mikry ale GPU i tak szybszy dla batcha)
     * predict(chunk: np.ndarray) -> float: chunk musi być 512 samples int16 @ 16kHz, konwersja na float32 tensor w [-1,1], forward przez model, zwróć prob jako Python float
     * Obsłuż shape mismatch — rzuć ValueError z jasnym komunikatem
   - Klasa SpeechSegmenter:
     * Dokładnie state machine z SPEC.md §3.2 (IDLE/STARTING/SPEAKING/ENDING)
     * feed(chunk) wywołuje vad.predict wewnętrznie
     * Akumuluje chunki w bufferze dla aktywnego segmentu (list[bytes] lub np.ndarray)
     * Na emit zwraca SpeechSegment (events.py) z audio (np.concatenate), duration_ms, avg_vad_prob, start_ts (zapamiętane przy wejściu STARTING→SPEAKING)
     * Loguj transitions przez loguru debug (żeby było widać flow przy debugowaniu)

2. tests/fixtures/ — upewnij się że masz fixtures WAV (jeśli nie, wygeneruj placeholdery pytest fixture z synthesized tone + silence). Jeśli user ma mine_1.wav etc., użyj ich.

3. tests/test_vad.py:
   - Fixture dummy_speech_chunk — 512 samples int16 syntezowane (np. sinus 200Hz z noise modulation symulujący mowę)
   - Fixture silence_chunk — 512 samples szumu o RMS < 50
   - test_silero_on_speech: prob > 0.6
   - test_silero_on_silence: prob < 0.3
   - Jeśli mamy prawdziwe WAV fixtures w tests/fixtures/ — użyj ich, są bardziej miarodajne

4. tests/test_segmenter.py:
   - Mock SileroVad z predict zwracającym wartości z listy sekwencyjnie
   - test_basic_segment: probs = [0.05]*10 + [0.8]*30 + [0.1]*25 + [0.05]*10
     * Oczekiwanie: jeden emit po silence, segment length ~30 chunków
   - test_short_burst_ignored: [0.05]*10 + [0.8]*3 + [0.05]*10
     * Za krótkie (min_speech_ms), żaden emit, stan wraca do IDLE
   - test_false_alarm_in_ending: [0.8]*30 + [0.1]*5 + [0.8]*10 + [0.1]*30
     * Powinien być jeden długi segment (bo prob wrócił powyżej 0.5 w ENDING)
   - test_max_segment_forced_emit: probs który nigdy nie spada, sprawdzamy że po MAX_SEGMENT_MS jest force emit

Odpal: uv run pytest tests/test_vad.py tests/test_segmenter.py -v
Pokaż mi output. Checkbox Krok 3 → [x].
```

---

## Krok 4 — Speaker embedding + verifier

**Cel**: ECAPA-TDNN wrapper, profil głosowy (save/load), verification z cosine.

**DoD**:
- [ ] `src/voiceauth/speaker.py` z `SpeakerEncoder`, `VoiceProfile`, `SpeakerVerifier`
- [ ] Fallback CPU jeśli CUDA niedostępne (z warning w logu)
- [ ] `tests/test_speaker.py` — profile z `mine_1.wav`, verify `mine_2.wav` (accept) i `other_1.wav` (reject)
- [ ] Checkbox Krok 4 → `[x]`

**Prompt:**

```
Przeczytaj SPEC.md §3.3 (decision logic) i §6 (API SpeakerEncoder, VoiceProfile, SpeakerVerifier).

PRZED rozpoczęciem: powiedz mi czy masz w tests/fixtures/ pliki mine_1.wav, mine_2.wav, other_1.wav. Jeśli nie, poproś mnie o ich dostarczenie (15s mojego głosu, inny fragment mojego głosu, 10s kogoś innego, wszystko 16kHz mono WAV).

Zrób Krok 4 — speaker:

1. src/voiceauth/speaker.py:
   - Klasa SpeakerEncoder:
     * __init__(use_gpu: bool = True):
       - Sprawdź torch.cuda.is_available()
       - Jeśli use_gpu=True ale CUDA niedostępne — warning w loguru, fallback na CPU
       - Load ECAPA-TDNN przez speechbrain.inference.SpeakerRecognition.from_hparams(
             source="speechbrain/spkrec-ecapa-voxceleb",
             savedir="~/.cache/speechbrain/spkrec-ecapa-voxceleb",
             run_opts={"device": self.device}
         )
       - self.device = "cuda" lub "cpu" — loguj po inicie
     * encode(audio: np.ndarray) -> np.ndarray:
       - Input: int16 PCM @ 16kHz, any length
       - Konwersja int16 → float32 [-1,1]: audio.astype(np.float32) / 32768.0
       - torch tensor shape (1, N), wysłany na self.device
       - model.encode_batch(tensor) → (1, 1, 192), .squeeze() → (192,)
       - L2-normalize: emb / np.linalg.norm(emb)
       - Return np.ndarray dtype float32 shape (192,)
       - Obsłuż za krótkie audio (<0.3s) → ValueError

   - Dataclass VoiceProfile z metodami save/load:
     * save: .npy z embeddingiem + .json z metadata (name, enrolled_at ISO, n_segments, total_audio_s)
     * load: czyta oba pliki, waliduje że embedding ma shape (192,) i jest znormalizowany (np.isclose(norm, 1.0))

   - Klasa SpeakerVerifier:
     * __init__(profile, encoder, threshold)
     * verify(audio) -> tuple[bool, float]: encode audio, cosine = float(emb @ profile.embedding), accepted = cosine >= threshold

2. tests/test_speaker.py:
   - Fixture encoder — SpeakerEncoder(use_gpu=False) (testy na CPU żeby były powtarzalne)
   - Fixture mine_profile: 
     - Wczytaj tests/fixtures/mine_1.wav soundfile.read → int16
     - encoder.encode(audio) → embedding
     - Zapakuj w VoiceProfile(name="test", embedding=emb, ...)
   - test_save_load_roundtrip: profile.save(tmp_path), VoiceProfile.load(tmp_path), sprawdź equality
   - test_verify_same_speaker: verify(mine_2.wav) → accepted=True, cosine > 0.6
   - test_verify_different_speaker: verify(other_1.wav) → accepted=False, cosine < 0.4
   - test_verify_noise: verify(noise.wav) → nie crashuje
   - test_encode_short_audio_raises: encode(0.1s audio) → ValueError

Odpal: uv run pytest tests/test_speaker.py -v
Pokaż mi output i wartości cosine dla każdego testu (żebym wiedział jak daleko od progu). Checkbox Krok 4 → [x].
```

---

## Krok 5 — Enrollment CLI

**Cel**: `uv run voiceauth enroll --name pawel --duration 45` nagrywa, segmentuje, liczy profil, zapisuje.

**DoD**:
- [ ] `src/voiceauth/enroll_cmd.py` — cała logika enrollmentu
- [ ] Countdown 3-2-1 przed nagrywaniem
- [ ] Tekst referencyjny wyświetlany (fragment do czytania)
- [ ] VU meter z `rich.progress` podczas nagrywania
- [ ] Zapis WAV do `data/recordings/`
- [ ] Segmentacja VAD-em ≥ 2 s
- [ ] Embedding centroid + L2-normalizacja
- [ ] Self-test cosine i warning jeśli < 0.85
- [ ] Zapis profilu do `data/profiles/<name>.npy` + `.json`
- [ ] Podsumowanie w `rich.table`
- [ ] Checkbox Krok 5 → `[x]`

**Prompt:**

```
Przeczytaj SPEC.md §9 (flow enrollment) i §6 (VoiceProfile API).

Zrób Krok 5 — enrollment CLI:

1. src/voiceauth/enroll_cmd.py:
   - Funkcja run_enrollment(name: str, duration: int, device: int | None, config: Settings) -> None
   - Kroki dokładnie jak w SPEC.md §9:
     a) Load encoder (SpeakerEncoder)
     b) Walidacja: name pasuje do [a-zA-Z0-9_-]+, nie ma kolizji z istniejącym profilem (chyba że --overwrite — dodaj flagę)
     c) Print tekstu referencyjnego — wybierz coś fonetycznie bogatego, np. pierwszy akapit jakiegoś wiersza Tuwima lub fragment wprowadzenia z Wikipedii. Hardcoduj w stałej REFERENCE_TEXT w pliku.
     d) Countdown 3-2-1 z rich.print
     e) sounddevice.rec(duration * sample_rate, ...) ale z live VU meterem — zrób to przez InputStream + callback + rich.progress.Progress z wyliczaniem RMS co 100ms, nie rec() (bo blokuje)
     f) Zapisz raw WAV do config.recordings_dir / f"{name}_{timestamp}.wav" przez soundfile.write
     g) Normalize peak do -3 dBFS (peak = np.max(np.abs(audio)), scale = 0.707 / peak if peak > 0)
     h) Segmentacja: karm chunki przez SpeechSegmenter, zbierz wszystkie segmenty gdzie duration_ms >= 2000
     i) Jeśli len(segments) < 3: raise EnrollmentError("za mało mowy w nagraniu, powtórz z dłuższym nagraniem / mów więcej")
     j) Dla każdego segmentu: embedding = encoder.encode(segment.audio)
     k) profile_emb = mean(embeddings), potem L2-normalize
     l) Self-test: last_emb = embeddings[-1], cosine = float(last_emb @ profile_emb). Jeśli < 0.85: warning w loguru, kontynuuj ale oznacz w metadata ("quality_warning": true)
     m) Zapisz VoiceProfile.save() do config.profiles_dir / f"{name}.npy" i .json
     n) Pokaż rich.Table z summary: device (cuda/cpu), czas trwania, liczba segmentów, self-test cosine, ścieżka

2. src/voiceauth/cli.py:
   - Zamień NotImplementedError na enroll_cmd.run_enrollment(...)
   - Dodaj --overwrite flag
   - Dodaj --device flag (int)

3. Ręczny test:
   - uv run voiceauth enroll --name pawel --duration 30
   - Upewnij się że countdown działa, tekst jest pokazany, VU meter rośnie gdy mówisz
   - Sprawdź że data/profiles/pawel.npy i data/profiles/pawel.json są zapisane
   - Sprawdź że data/recordings/pawel_<timestamp>.wav istnieje
   - Otwórz ten WAV w czymś (soundfile.info) i sprawdź że to 16kHz mono ~30s

Pokaż mi output enrollment (od startu do summary table). Checkbox Krok 5 → [x].
```

---

## Krok 6 — Live pipeline + rich Live terminal

**Cel**: `uv run voiceauth live --profile pawel` — accept/reject w czasie rzeczywistym w ładnym terminalu.

**DoD** (to jest DoD całego v0.1):
- [ ] `src/voiceauth/pipeline.py` — threading + queues orkiestracja
- [ ] `src/voiceauth/ui.py` — rich Live panel + stream werdyktów
- [ ] `src/voiceauth/live_cmd.py` — komenda CLI
- [ ] CSV log do `logs/live_<timestamp>.csv`
- [ ] Ctrl+C czyste zamknięcie z summary
- [ ] Manual test: mój głos accept, podcast z głośnika reject
- [ ] Checkbox Krok 6 → `[x]`

**Prompt:**

```
Przeczytaj SPEC.md §3.1 (threading model) i §10 (live flow + format terminala).

Zrób Krok 6 — live pipeline + terminal:

1. src/voiceauth/pipeline.py:
   - Klasa LivePipeline:
     * __init__(config, verifier)
     * Queues: chunks_q, segments_q, verdicts_q (wszystkie queue.Queue z maxsize)
     * Wątki (threading.Thread z daemon=True):
       - audio_thread: MicCapture push do chunks_q (właściwie sounddevice callback robi to sam)
       - vad_thread: loop: chunk = chunks_q.get(timeout=0.1), segment = segmenter.feed(chunk), if segment: segments_q.put(segment)
       - verify_thread: loop: segment = segments_q.get(timeout=0.1), verdict = verifier.verify + Verdict(...), verdicts_q.put(verdict)
     * run(on_verdict callback):
       - Start wszystkich wątków
       - Main loop: verdict = verdicts_q.get(timeout=0.1), on_verdict(verdict)
       - KeyboardInterrupt → signal shutdown (threading.Event), join wszystkich wątków z timeout 2s
     * Uwaga na Silero VAD chunk size: wymaga 512 samples, a MicCapture daje 320 (20ms @ 16kHz). W vad_thread potrzebny re-bufferring: akumuluj 20ms chunki aż jest ≥ 512 samples, potem feed, keep remainder dla następnej iteracji.

2. src/voiceauth/ui.py:
   - Klasa LiveDashboard (używa rich.live.Live + rich.layout.Layout)
   - Layout: header panel (statyczny po inicie) + log panel (rolling, rich.console.Console z len-limit history, np. ostatnie 30 wierszy)
   - Header pokazuje: profile name, mic name, cuda/cpu, threshold, stats (accepted/rejected/skipped), uptime
   - on_verdict(verdict) → append do log panelu w formacie z SPEC.md §10
   - Kolory: ✓ ACCEPTED = green, ✗ rejected = red, — skipped = yellow
   - Update header co verdict (stats rosną) — rich.live auto-refresh lub manual refresh co 250ms

3. src/voiceauth/live_cmd.py:
   - run_live(profile: str, config: Settings, device: int | None):
     a) VoiceProfile.load(config.profiles_dir / f"{profile}.npy") — ProfileNotFoundError jeśli nie ma
     b) encoder = SpeakerEncoder(use_gpu=config.use_gpu)
     c) verifier = SpeakerVerifier(profile, encoder, config.verification_threshold)
     d) pipeline = LivePipeline(config, verifier)
     e) csv_path = config.logs_dir / f"live_{timestamp}.csv", otwórz writer z nagłówkiem
     f) dashboard = LiveDashboard(...)
     g) on_verdict: dashboard.on_verdict(verdict) + csv_writer.writerow(...)
     h) with dashboard.live: pipeline.run(on_verdict)
     i) Na KeyboardInterrupt: dashboard zamknij, print summary (total accepted, rejected, skipped, avg cosine dla accepted), CSV flush

4. src/voiceauth/cli.py:
   - Zamień live NotImplementedError na live_cmd.run_live(...)

5. Manual acceptance test:
   - uv run voiceauth live --profile pawel
   - Siedź cicho 10s — brak accept/reject (może jakieś too_short)
   - Mów normalnie 3-4 zdania — accept, cosine > threshold
   - Poproś kogoś innego (lub puść podcast) — reject, cosine < threshold
   - Ctrl+C → summary i czyste zamknięcie (no hanging threads, no traceback)
   - Sprawdź logs/live_<timestamp>.csv — są wpisy

Pokaż mi screenshot terminala (lub copy-paste output) z sesji live trwającej ~1min. Pokaż też zawartość CSV loga.

To jest OSTATNI KROK v0.1. Jak przejdzie, zaktualizuj oba checkboxy: Krok 6 [x] i całość "DoD v0.1" osiągnięte. Committuj jako "feat: krok 6 — live pipeline + rich dashboard (v0.1 done)".
```

---

## Co po v0.1

Gdy wszystkie 6 kroków odhaczone i manual acceptance test przechodzi, masz działający MVP. Następne decyzje:

1. **Kalibracja progu** — jeśli w praktyce widzisz false accepts/rejects, czas na `calibrate_threshold.py` (v0.2 Krok 8). Nagraj dataset (20+ swoich, 20+ innych), policz ROC/EER, wybierz operational threshold.

2. **Benchmark latencji** — `benchmark_latency.py` mierzący czas `segment_end → verdict` na Twojej maszynie. Wyniki wprost do rozdziału eksperymentalnego magisterki.

3. **Integracja z STT** — v0.3. Na zaakceptowane segmenty puszczasz Whisper (lokalnie przez faster-whisper) albo Deepgram streaming. Output: transcript przywiązany do Twojego głosu.

---

**Wersja:** 0.1.1 · **Ostatnia aktualizacja:** 2026-04-20
