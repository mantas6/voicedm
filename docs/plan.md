# Implementation plan

voicedm is a self-hosted, hands-free voice conversation with a local LLM, used from a
browser. You open the page, press **Call**, and talk; the bot answers with speech and can
be interrupted mid-sentence.

This document describes the first version (v1): a browser call over WebRTC. Phone-style
calling (SIP, Matrix, messenger bridges) is out of scope for v1, but the design keeps the
voice pipeline independent of the transport so it can be added later.

## Goals

- Low latency: speech starts streaming sentence by sentence while the LLM is still
  generating, instead of waiting for the whole reply.
- Barge-in: talking over the bot stops its speech and starts a new turn.
- Fully self-hosted and open source: no cloud STT, LLM or TTS.
- Experimentation friendly: pick the LLM model, TTS voice and system prompt from the UI.
- Durable sessions with summary memory, so long conversations stay within the context
  window.
- Deployed as a NixOS module.

## Non-goals for v1

- SIP / phone calls, Matrix, Telegram or any other call transport.
- Authentication and multiple users. v1 is a single-user app on a trusted network.
- Languages other than English.
- Importing history from earlier prototypes.
- Context-usage meter, listening sound cues, loudness normalisation.

## Architecture

```
Browser (mic/speaker)
   │  WebRTC audio (UDP, direct on the local network)
   │  HTTP: page, REST API, WebRTC offer/answer
   ▼
voicedm server (Python, FastAPI + Pipecat)
   ├─ Silero VAD ─ turn detection and interruptions
   ├─ faster-whisper or Parakeet (CPU) ─ speech-to-text
   ├─ Ollama (HTTP, one or more servers) ─ LLM, streamed
   ├─ Chatterbox TTS server (HTTP) ─ speech, per sentence
   └─ SQLite ─ sessions, messages, summaries, saved prompts
```

External services, all reached over HTTP and configured by URL:

| Service | API used | Notes |
|---|---|---|
| Ollama | `/api/chat` (streamed replies, and summaries), `/api/generate` (warm-up, unload), `/api/ps` (context size loaded, models to unload, which models are loaded), `/api/tags` (the models and their details) | Native API only: the OpenAI-compatible one ignores the context size. One or more servers (see Several Ollama servers). May run on CPU only; prompt prefix caching matters a lot (see Memory). |
| Chatterbox TTS Server | `/v1/audio/speech`, `/v1/audio/voices` | OpenAI-style endpoint, but returns `wav`/`mp3`/`opus`, not raw PCM. May stop when idle, so the first request can take tens of seconds. |

The voice server may be started on demand and stopped after a while without
connections (by a socket proxy in front of it), to free its memory. So voicedm leaves
it alone outside calls: every request to it asks it to close the connection once it
has answered (`Connection: close`), so no kept-alive connection stays open between
requests or after a call; and nothing asks it anything by itself. The health check
the page polls does not ask it (only `/api/health?chatterbox=true` does), and the page
asks for its voices only when Settings is opened. What still reaches it outside a
call comes from a person: opening Settings, picking a voice (which is checked), and
the first session when no default voice is configured. Ollama unloads models on its
own timer whatever the connections, so its requests keep the usual kept-alive
connections.

Speech-to-text runs inside the voicedm process.

### Pipeline (Pipecat)

```
transport.input()
  → STT (faster-whisper, or Parakeet: the session's choice)
  → user context aggregator
  → LLM (Ollama)
  → TTS (Chatterbox)
  → transport.output()
  → assistant context aggregator
```

- **Transport:** Pipecat `SmallWebRTCTransport`. The server exposes `POST /api/offer`
  for the SDP offer/answer. On a local network, host ICE candidates are enough; a STUN
  server URL is optional config.
- **VAD / turns:** `SileroVADAnalyzer` (on the user context aggregator) with
  interruptions enabled, and an explicit silence-based end of turn
  (`SpeechStopStrategy`, Pipecat's `SpeechTimeoutUserTurnStopStrategy` that also ends
  a turn without words, see Speech without words); Pipecat's default stop strategy is the
  smart-turn model, which needs torch. Smart turn is a later improvement if the
  silence-based end-of-turn feels too eager or too slow. The VAD's `stop_secs` is the
  session's speech pause (see Speech pause); its other values are Pipecat's defaults.
- **STT:** Pipecat `WhisperSTTService` (faster-whisper), English-only model, CPU, `int8`.
  The default model is `base.en`; `small.en` is configurable if the CPU keeps up. The
  model is loaded once at startup. A session can pick Parakeet instead (see Speech
  recognition).
- **LLM:** a small Pipecat LLM service of our own (`ChatLLMService` in `llm.py`) that
  streams from the session's LLM server through its backend (see LLM backends under
  OpenRouter); for an Ollama server, from the native `/api/chat` endpoint, over the
  app's shared `httpx` client. Pipecat's `OLLamaLLMService` uses the OpenAI-compatible
  endpoint, which ignores a context size. Ollama keeps one loaded copy of a model with one
  context size and reloads it (seconds to minutes) for a request that asks for another
  or for none, so every request of a call (turns, warm-up, summaries) sends the
  session's context size as `options.num_ctx`. Each of them also sends the session's
  `keep_alive` (see Keeping models loaded); one body builder (`ollama_body` in
  `upstream.py`) puts the two into every request that uses a model, with the `think`
  option of the session's reasoning setting (see Reasoning), which each caller has to
  give.
  The service works like Pipecat's own: each context frame is answered with the
  streamed text between `LLMFullResponseStartFrame` and `LLMFullResponseEndFrame`; the
  model, system instruction, context size, keep-alive time and reasoning change
  through update-settings frames;
  it reports time to first byte, processing time and token usage, and logs one line
  per reply (prompt and reply tokens, load time). An interruption cancels the request,
  which closes the connection, and Ollama stops generating. A failure (unreachable,
  timeout, an HTTP error, or an error Ollama reports in the middle of a streamed
  answer) becomes an error frame whose exception is an `UpstreamError`; a missing
  model writes the service off until the model changes, as before.
  A model that reasons sends its thinking apart from the answer (`message.thinking`):
  it is neither spoken nor stored nor kept in the context, as with the
  OpenAI-compatible endpoint before. Reasoning a model writes into the answer text
  itself is taken out too (see Reasoning).
- **TTS:** a custom `ChatterboxTTSService` (about 50 lines). It requests `wav` for each
  sentence, parses the RIFF header and yields mono PCM frames at the server's rate
  (24 kHz); Pipecat resamples if that differs from the pipeline's output rate. Pipecat's sentence
  aggregation feeds it text, so the TTS server does not need to stream.
  `OpenAITTSService` cannot be used as-is because it asks for raw `pcm`.
- **Transcripts:** Pipecat's RTVI processor (added by the pipeline worker by default)
  sends user and bot transcription events over the WebRTC data channel, and the page
  shows them live. The page opens the data channel and sends RTVI `client-ready`.
- **Warm-up:** when a call connects, start a background no-op request to the session's
  Ollama server (load the selected model with the session's context size) and a
  one-word synthesis to Chatterbox, so the first real turn does not pay the cold-start
  cost. After the model is loaded, Ollama's list of loaded models (`/api/ps`) says
  which context size it really got: Ollama gives a model no more than it was made
  for. If that is less than asked for, it is logged, the memory budget follows the
  smaller size, and the page shows a notice (`{"type": "notice", "key": "context",
  "message": ...}`; a `null` message withdraws it). The UI shows "warming up" (with what is still
  loading and for how long) until both answer: the server sends RTVI `server-message`s
  `{"type": "warmup", "state": "warming", "pending": [...]}` as each one finishes and
  then `{"type": "warmup", "state": "done", "ollama": bool, "chatterbox": bool,
  "errors": {name: message}}`. The user can talk meanwhile; the first turn then waits
  for the model inside Ollama. Changing the model or the context size mid-call warms
  the model the same way (with only `ollama` in the messages); a new size reloads it
  then rather than on the next turn.
- **Metrics:** enable Pipecat metrics. An observer logs one line per turn
  (`Turn timing (session N): turn=… transcript=… turn_end=… first_text=… first_audio=…
  llm_end=… ttfb_stt=… ttfb_llm=… ttfb_tts=… interrupted=yes|no`): seconds after the
  end of the user's speech (as the VAD reports it) when the transcript arrived, the
  turn ended, the LLM produced its first text, the bot's first audio started playing
  (the headline number) and the LLM finished, plus Pipecat's time to first byte of each
  service for that turn. For a model that reasons before answering, `first_text` is the
  real wait; its LLM time to first byte only counts until the first (reasoning) chunk.
  The LLM service also logs each reply's prompt and reply tokens, the context size,
  and how long Ollama spent loading the model (which shows any reload).
  A turn's line is written when its reply has played, or when the user talks over it.
- **Errors:** error frames that reach the pipeline worker become RTVI server messages
  `{"type": "error", "service": "llm" | "tts" | "storage" | "other", "message": ...}`
  in plain words (Ollama or Chatterbox unreachable, timed out, model or voice not
  available, an HTTP error with the server's reason). The call goes on. Speech that
  keeps failing (three sentences in a row, or Pipecat writing the TTS service off)
  ends the call rather than leaving a silent bot. A server-side end of a call is
  announced first: `{"type": "call-ended", "reason": ..., "message": ..., "retry":
  bool}`; `retry` (on shutdown) asks the page to call again.
- **Dropped calls:** the server ends a call whose client does not connect within 30 s
  of the answer, or from which no audio arrives for 10 s (browsers send audio packets
  even when muted; WebRTC itself takes about half a minute to notice a vanished peer).
  The page treats a connection that fails, closes, or stays disconnected for 3 s, and
  a data channel that closes without `call-ended`, as a drop: it reconnects onto the
  same session after 1, 2, 4, 8 and 15 s, naming the dropped call in the offer
  (`replaces`), which the server ends before answering. Hanging up never reconnects.
  After a reconnect the page reloads the stored messages and starts a fresh live
  transcript.

### Typed messages

A message typed during a call (`POST /api/sessions/{id}/messages`) is the user's
turn, as if it had been spoken and recognised. It joins the path of speech where the
recogniser leaves it: a small processor between the recogniser and the user
aggregator (`UserTextInput` in `bot.py`, the one entry point for putting text into a
call as the user's words) hands the aggregator a transcription of the text. The
recogniser itself is passed by, as it would count the text in its timing and mark it
as the end of an utterance. From there it is speech: a transcription starts a user
turn (Pipecat's transcription start strategy), which interrupts the bot; the turn
ends once no more words have come for the end-of-turn pause (0.6 s); the text goes
into the context, the stored history (and so the summary and folds), the turn timing
log (with no times measured from the end of speech) and the page's transcript
(`user-transcription`). The microphone stays on throughout. The frame is marked
uninterruptible, as an interruption drops frames still queued, and the one its own
turn starts would drop a second message sent right behind it. So:

- **The bot is speaking or thinking:** it is interrupted as by speech; a reply cut off
  is kept as far as it was spoken (marked interrupted) and comes before the typed
  message in the context and the history.
- **The user is speaking:** the text joins the turn under way, before the words still
  being recognised, and the turn ends when they stop talking: one user message.
- **Two messages in quick succession** (within the pause): one turn, one message.
  Later than that, the second is a new turn and interrupts the reply to the first,
  as speech would.
- **A fold is running:** nothing special; the turn waits for or runs beside it as a
  spoken one does (see Memory).
- **No call, or a call still being set up:** 409; nothing is stored.

### Settings and mid-call changes

Each session stores its own model, context size, keep-alive time, speech pause, voice,
system prompt, silence timer with the message it sends, whether actions are voiced as
sounds and whether the model is asked for sound tags, with the instruction for them
(below). The UI can
change them at any time:

- Between calls, the new values apply to the next call.
- During a call, the server pushes Pipecat update-settings frames (LLM model, system
  instruction, context size and keep-alive time, TTS voice) into the running
  pipeline, and a `VADParamsUpdateFrame` for the speech pause. These take
  effect from the next turn. (The system prompt is the LLM service's `system_instruction` setting, not a
  message in the context: Pipecat deprecates system messages in `LLMContext`.)
  Voicing actions as sounds switches from the next sentence, and the silence timer
  at once; a new silence message is sent the next time the timer fires. A change to asking for sound tags, or to its instruction, goes to the LLM
  service as a new system instruction from the next turn (the TTS service cleans tags
  from the next sentence).
  The speech recogniser is the exception: it applies from the next call.

The model list comes from each Ollama server's `/api/tags` and the voice list from
Chatterbox `/v1/audio/voices` (asked for when Settings is opened, see the voice server
above; when it cannot be had, the reason is shown under the voice in Settings, not
among the page's notices, which nothing would clear once Settings is closed). Both are
proxied by the server so the browser only talks
to voicedm. For each model the list has what `/api/tags` says that helps to choose
one: its size on disk, its parameter size and quantisation (`details.parameter_size`,
`details.quantization_level`), its family and its capabilities (a recent Ollama lists
`thinking` for a model it knows to reason); a value Ollama does not send is null, and
capabilities are empty from an Ollama too old to report them. `reasoned` is true for a
model a call has seen reason since the server started (see Reasoning). It also marks each model
that is loaded right now, from the same server's `/api/ps`, asked at the same time
(with a 3-second timeout). When `/api/ps` fails, no model is marked and the list still
stands. Checking a model sent in a `PATCH` and finding a session's server use the
names alone, from `/api/tags`.

A new session copies the settings of a session named in the request (the page sends the
one it shows), else of the most recently used session, including the Ollama server its
model is on, its context size, its keep-alive time, its speech pause and its silence
timer and message. The very first session gets a context size of 4096, a keep-alive time of 2 hours,
a speech pause of 0.2 s, no silence timer and `VOICEDM_DEFAULT_MODEL` (on the first server
that lists it) or else the first model of the first server that answers,
`VOICEDM_DEFAULT_VOICE` or else the first listed voice, and a built-in default system
prompt. An empty system prompt is a valid value: no system message.

### Speech pause

Silero VAD ends a piece of the user's speech after `stop_secs` of silence, and
`WhisperSTTService` (a segmented STT service) transcribes each piece on its own. With
Pipecat's 0.2 s a sentence is cut at short pauses, and stray background speech
becomes a piece of its own; both cost words. So each session picks the pause: 0.2,
0.4, 0.6, 0.8 or 1.0 s (`vad_stop_ms`: 200 to 1000; 200 by default, also for sessions
from before the setting). As rough guidance only: on synthetic clips with added
background voices and a simulated distant microphone, 0.8 s cut the share of wrong
words from about 40% to about 28% with `base.en`; real rooms will differ.

The cost is latency, one for one. The end of the turn is decided after the piece
ends: `SpeechTimeoutUserTurnStopStrategy` starts its `user_speech_timeout` (0.6 s)
only when the VAD reports the stop, and the transcript only starts then too, so the
reply starts `stop_secs + max(0.6 s, transcription time)` after the user falls silent.
Going from 0.2 to 0.8 s makes every reply start 0.6 s later. (Pipecat logs a warning
once per call when `stop_secs` is not 0.2, as its STT latency figures assume that.)

The analyzer gets `VADParams(stop_secs=...)` at call start. A change during a call is
sent as a `VADParamsUpdateFrame`: it passes the input transport and the STT service,
and the user aggregator's VAD controller calls `set_params` on the running analyzer.
That replaces all VAD values, so the frame carries Pipecat's defaults for the others,
built by the same function as at call start. `set_params` also resets the analyzer's
speech state: a change that arrives while the user is mid-phrase may end that piece
early if it lands in a short pause; from the next phrase on, the new pause holds.

### Speech recognition

Each session picks the recogniser of its calls (`stt_engine`): `whisper` (the default,
also for sessions from before the setting) or `parakeet`, NVIDIA's Parakeet TDT 0.6B
v2 (English only, CC-BY-4.0) as an ONNX export (`istupakov/parakeet-tdt-0.6b-v2-onnx`,
pinned revision) run on CPU by `onnx-asr`. On synthetic clips with background voices
and a simulated distant microphone it got about 17% of words wrong where `base.en`
got 40% (8% with a 0.8 s speech pause), at about the speed of `small.en`.

- Pipecat has no local Parakeet service, so `stt.py` has one: a `SegmentedSTTService`
  like Pipecat's Whisper service (raw 16 kHz PCM segments, cut by the user
  aggregator's VAD, padded with 0.5 s of silence), sharing one model across calls.
- The model is loaded on first use, not at start: a `ParakeetLoader` loads it in a
  worker thread when a call that uses it connects (as part of the call's warm-up; a
  segment that arrives first waits for the same load). If its files are not on disk
  yet, they are downloaded first, into `VOICEDM_DATA_DIR/models` next to Whisper's;
  the warm-up then reports `stt-download` instead of `stt`, and the page says it is
  downloading. Once loaded it stays loaded.
- If it cannot be loaded (no network, a bad file), the call goes on with the shared
  Whisper model and the page gets a notice (`{"type": "notice", "key": "stt"}`);
  the next call tries again. A session set to Parakeet on a server that no longer
  offers it also gets Whisper and a notice.
- Parakeet returns an empty text for silence and steady noise (fans), which is
  dropped. It has no "no speech" filter like Whisper's: a segment of background
  voices alone gives what those voices said, where Whisper mostly drops it.
- The choice applies from the next call: a change during a call is stored but not
  sent to the running pipeline (swapping the STT service mid-call is not worth it).
- The server offers Parakeet unless `VOICEDM_PARAKEET=off` (or `onnx-asr` is not
  installed); `/api/health` lists what it offers in `stt_engines`, the page offers
  only those, and `PATCH` refuses another (422). `VOICEDM_PARAKEET` also picks the
  build: `fp32` (default; 2.5 GB, about 2.5 GB of memory once loaded) or `int8`
  (0.7 GB, about 1.2 GB). Measured on the same clips (12-thread CPU, rough timings),
  `int8` got about a sixth more words wrong (15.3% against 12.9% at a 0.2 s pause,
  7.9% against 6.9% at 0.8 s) for about 10% less time per clip, so `fp32` is the
  default. Each loads in about 3 s once on disk.

### Speech without words

Voice detection hears a cough, a knock or a mumble as speech: it starts a user turn,
which stops the voice at once, as any speech does. The recogniser then often finds no
words in it (Whisper drops segments it takes for no speech, Parakeet returns empty
text). What happens next (`unheard.py`):

- **The turn ends without words** (`SpeechStopStrategy`): once the VAD has heard the
  user stop, the 0.6 s pause has passed and the recogniser has finished every piece
  of speech it was given, none with a word. Each segmented recogniser sends a
  `SegmentTranscribedFrame` after each segment, with words or without and also when
  transcribing fails (`ReportsSegments` in `stt.py`); it is an ordinary frame, not a
  system one, so it cannot pass the segment's transcription, and no interruption drops
  it. So the turn ends `max(0.6 s, transcription time)` after the VAD stop, as a turn
  with words does; in real calls with Whisper `base.en` that was 1.3 to 1.5 s, as
  Whisper tries again at higher temperatures when it is unsure. While a segment is
  still being transcribed, the turn stays open, so late words still count: they make
  an ordinary turn, which goes on interrupting the reply. Pipecat's own end of such a
  turn, five seconds without speech (`user_turn_stop_timeout`), stays as a fallback.
- **The model gets nothing for it, and nothing is stored.** Pipecat answers such a
  turn with a prompt of its own (as a user message, since Ollama has no developer
  role): "The user may have said something while you were responding, but it was not
  recognized. ... Briefly ask them to repeat what they said ...", and the model said
  sorry and asked; `UnheardUserAggregator` replaces that.
- **A reply it cut off goes on.** A turn cuts off a reply if it starts after a reply
  was asked for (a context frame from the user aggregator: speech, a typed message, a
  silence, a reply going on) and before the end of that reply has been played.
  (Pipecat's "the bot was interrupted" is not used: it is set at the start of a call
  and cleared whenever the voice pauses, between sentences too.) The request is then
  the one before, unchanged, ending:
  - with the reply as far as it was spoken, if any of it was: as the model wrote it
    (see Storage), up to where the cut sentence begins, followed by the whitespace
    the model wrote there (a space if it had written nothing more), so the
    continuation does not run on from the last word. Pipecat's sentence splitting
    gives the voice an opening quote mark at the end of the sentence before; marks
    without letters at the end are left out (`replies.resume_point`). Ollama
    continues a last assistant message, so the model goes on from there, and the
    request reuses the whole cached prompt (0.2 s to read in a real call where the
    turn before took 20 s from cold).
  - with the user message the reply was for, if none of it was spoken: the same
    request again.
  What the voice then speaks joins the same message: in the context, as the model
  wrote it (the next request starts with the continuation request, its last message
  extended); in the database, the stored message is updated in place
  (`Storage.update_message`) and is marked interrupted only if the rest is cut off
  too; on the page, the reply's bubble opens again without its "interrupted" mark.
  A model can start the reply over instead of continuing it; if the continuation
  repeats the first 40 letters of what was spoken, it takes the place of the old text
  in all three. A reply goes on at most three times in a row without words from the
  user (`MAX_RESUMES_IN_A_ROW`); after that it stays cut off.
- **Otherwise nothing happens**: no reply was cut off (the bot was waiting), or there
  is no user message in the context (a new session). The page goes back to
  "Listening" with "(not understood)" after it, until the state next changes.
- How continuing a last assistant message went on the test server, by kind of chat
  template and the request's `think`: a template rendered by Ollama itself (a recent
  reasoning family): continues cleanly with `think: false`; with the model's default
  or `true` the model reasons first, and once started the reply over (handled as
  above); a real call with the default continued from the next sentence. Older
  templates (a legacy chat template, a hybrid model's template) continue with any
  `think`, even mid-word. A small reasoning model with `think: true` continued
  correctly; with `false` it wrote notes about the task instead of the story. The
  request keeps the session's `think`: switching it changes how such a template
  renders the prompt, so Ollama would read the whole conversation again.
- Whisper sometimes turns such a sound into a word ("Two.", "You", a row of letters);
  that is words, and an ordinary turn. Pipecat's filter drops a segment Whisper gives
  a "no speech" probability of 0.4 or more, which most such sounds get.

### Silence timer

Each session can have the bot go on when the user says nothing (`silence_timeout`, in
seconds: 0 for off, the default and what older sessions get, or 15, 30, 60, 120 or
300). In a call, `SilenceTimer` (`silence.py`) counts once a reply has been played to
its end and the bot has stopped speaking; when the time is up it adds a user message,
by default `[The user has said nothing for a while.]`, and the model answers it as it
would speech. The built-in message says only that, no instruction, so the character
decides what to make of it. (Tried on a role-play model against `(silence)`, `*says nothing*` and
`(Nothing is said for a while.)`: the bare ones were at times taken for no cue, and
the model copied the parentheses into its spoken reply; the bracketed note was
answered in character every time and never copied.)

Each session can send its own text instead (`silence_message`, at most 2000
characters), such as asking the model to go on with the story. It works like the
instruction for sound tags: null stands for the built-in message, so a better one
later reaches the sessions that never changed it, and empty text or the built-in text
is stored as null. The text is sent on one line (runs of spaces and line breaks
become one space), as messages are stored, so the call's context and the history hold
the same text. A change during a call is sent the next time the timer fires.

- The timer stops when the user starts speaking, while a reply is asked for and not
  yet played (from the user aggregator's context frame to the reply's end passing the
  output transport, so a pause between two sentences does not count), and while a
  summary is being written (a reply asked for then would wait for it). It starts from
  nothing each time all that is over, also after speech that gave no words. Such
  speech stops it like speech; the model is not told of it, and the timer is not what
  answers it: if it cut off a reply, the reply goes on (a context frame, so the timer
  waits for that reply's end), and otherwise the count starts again from nothing.
  It does not count as the user saying something.
- After `MAX_SILENCES_IN_A_ROW` (3) silence messages with nothing from the user in
  between, it waits until the user says something (speech with words, or a typed
  message): nobody may be listening.
- Pipecat's own idle timer (`UserIdleController` in the user aggregator) starts on
  every `BotStoppedSpeakingFrame`, which also comes between sentences when speech
  synthesis is slower than playback, and knows nothing of folds, so voicedm has its
  own, an observer of the pipeline's frames.
- A change during a call applies at once: a timer that is counting starts again with
  the new time, and one switched on while the bot waits starts counting.
- The message is put in by `TurnRecorder.add_user_turn`: it is added to the context,
  stored, and the user aggregator pushes the context frame, as for speech. Not the
  way a typed message goes in (a transcription, below): that starts a user turn,
  which would interrupt, count as the user saying something and be stored as their
  words. A typed message does count: like speech it stops the timer and starts the
  count of silences in a row again. It is stored as a `user` message with
  `kind` `'silence'` (null for everything else), with the text the model saw, so the
  context of later calls and the fold's transcript have it as the model had it; a
  later change of the session's text leaves it as it was. The page shows such a
  message as a quiet note ("You said nothing for a while") and is told of a new one
  with `{"type": "silence"}`; a session's title and message count leave them out.
  Only the kind marks a silence, never its text.

### Keeping models loaded

Ollama unloads a model five minutes after its last request by default, and the cache
of the conversation it has read goes with it; on a CPU-only server re-reading a long
conversation then takes minutes. So each session has a keep-alive time (5 minutes, 30
minutes, 2 hours, 8 hours or no limit; 2 hours by default, also for sessions from
before the setting), sent as `keep_alive` (seconds, -1 for no limit) on every request
voicedm makes for the session: the streamed chat, the summary (fold) and the warm-up.
Each request restarts Ollama's timer with its own value; one without `keep_alive`
would keep the previous timer, and one without `options.num_ctx` would reload the
model at the server's default size, so the two always travel together. A change during
a call applies from the next request; it does not warm the model up again.

When a session's model or its Ollama server changes (in a call or not), the model it
left is unloaded from its server at once, before a running call warms the new one
up: a generate request without a prompt and with `keep_alive: 0`, which loads nothing
that is not loaded. It is skipped when the running call of another session uses that
model on that server. A context size change alone needs no unload: Ollama reloads the
model itself. A failed unload is logged and never stops the change.

"Unload all models" in Settings (`POST /api/models/unload`) reads each configured
server's `/api/ps` and unloads every model listed there, including ones other
programs loaded. It may be used during a call; the call's next reply loads its model
again.

### Reasoning

Some models reason before they answer, which adds seconds (on a CPU, often many) of
silence before each spoken reply. Each session has a reasoning setting (`reasoning`):
`default`, the default and what older sessions get, sends no `think` option, so the
model does as Ollama does for it by default; `on` sends `think: true`, `off` sends
`think: false`. A change during a call applies from the next reply, through an
update-settings frame, and never reloads the model (the option only changes how the
model writes). Summaries are not spoken, so reasoning there only costs time: they
send `think: false` when the setting is off and nothing otherwise, never `true`. The
warm-up writes nothing and sends no `think`.

A call must never fail because of the setting:

- Ollama answers `think: true` for a model whose capabilities lack `thinking` with
  HTTP 400 and `"<model>" does not support thinking`; current versions take
  `think: false` for every model, but other versions may refuse it. A request
  refused with a 4xx whose message names the option (the model's quoted name aside)
  is sent once more without it, and the value is then left out for that model on that
  server (`ThinkOption` in `llm.py`), for replies and summaries alike, so no
  reply needs two requests. What was learnt is kept until the server stops, for later
  calls too. The page gets a notice (key `think`) in each call where a value is left
  out, as for other fallbacks. The refusal only says that the server does not take
  the option, not that the model cannot reason (see the next points), so the notice
  says just that: "The server does not take Reasoning “On” for the model “…”, so the
  setting is left out and the model does what it does by default." (“Off” for a
  refused `false`.)
- A model can ignore `think: false`: its template closes an empty reasoning block,
  and it reasons on in the answer text and ends that with a lone `</think>` before
  the answer. The service drops reasoning in the answer text
  as it streams (`InlineThinking`): text between `<think>` and `</think>` (or the
  "thought" channel markers below), and a lone closing marker with what came before
  it in the same piece; the earlier pieces of that
  first reply have been spoken by then (and stored, as spoken). After such a reply
  `think: false` is left out for that model as above, with a notice: without the
  option Ollama keeps the model's reasoning apart, where it is not spoken. Keeping
  this past the call means only the first call of a server run pays for it. Summaries drop the same
  (`clean_summary`).
- A model can reason through its template although its capabilities do not list
  `thinking`: `think: true` is refused (and left out as above), while `think: false`
  is taken and does stop the reasoning. Measured with such a model on Ollama 0.40:
  with no `think` sent, Ollama turns the template's reasoning on, takes the model's
  own markers out (a "thought" channel, `<|channel>thought` … `<channel|>`) and sends
  the reasoning as `message.thinking`, as for a model listed as able to reason;
  nothing of it is in `message.content`. So with Reasoning “On” it reasons all the
  same. Once a reply of a call shows reasoning, `ThinkOption` keeps the model as one
  seen reasoning (until the server stops), and the notice changes to "The server
  does not take Reasoning “On” for the model “…”, so the setting is left out; the
  model reasons anyway, as it does by default." (sent again in that call, and given
  at once in later ones). The model list marks such a model "reasoning" too
  (`reasoned` in `/api/models`). Should an Ollama ever leave those markers in the
  text, `InlineThinking` drops them as it does `<think>` tags.

The page shows how much a reply reasoned, never the reasoning itself. The LLM
service counts the words of each reply's reasoning, from `message.thinking` and from
what `InlineThinking` drops (`ReasoningCount` in `llm.py`; a word is a run
without white space that has a letter or digit, so bullets and dashes do not count,
and a word cut between pieces counts once). It sends the count as a server message
`{"type": "reasoning", "words": n}`, pushed down the pipeline so it comes in order with
the reply's text: the first as soon as reasoning starts (it may be 0), then at most
every half second while the count grows, the last one just before the answer's first
text, and one more at the end of the reply if it grew since (also when the reply
fails). An interrupted reply sends nothing more. A reply without reasoning sends
none. The count is shown only during the call: it is not stored (no migration), and
the history loaded after the call has no counts.

### Memory in use

`GET /api/memory` is read-only and stores nothing. For each configured Ollama server,
asked at the same time with a 3-second timeout, it reads `/api/ps` and gives each
loaded model's name, `size` (bytes it holds), `vram` (the part of that on a graphics
card, Ollama's `size_vram`), `context` (`context_length`) and `expires_in` (seconds
until Ollama unloads it, from `expires_at`; -1 when that is more than ten years away,
as Ollama sets it centuries ahead for a model kept with no limit). A value Ollama does
not send is null; a server that cannot be asked gets an `error`, and the others are
still listed. For the machine voicedm runs on it reads `/proc/meminfo` (`MemTotal`,
`MemAvailable`) and its own resident memory (`VmRSS` in `/proc/self/status`), which
includes the speech models it has loaded; both stay readable under the service's
sandbox (`ProtectProc=invisible` hides only other users' processes, and `ProcSubset`
is not `pid`), which the VM test checks against the machine's own figures. Ollama's
API says nothing about the RAM of its own machine, so none is shown for a remote
server.

### Several Ollama servers

`VOICEDM_OLLAMA_URL` takes one URL or several, separated by commas (repeats and
trailing slashes are dropped). Each server is named by the host and port of its URL
(`gpu.example.lan:11434`, any user name and password left out); the name is what the
page shows and what a session stores. Two URLs with the same name are refused at
startup.

- `GET /api/models` lists the models grouped by server, in the configured order. A
  server that cannot be asked is listed with no models and the reason, so one server
  being down never hides the others' models. The servers are asked at the same time.
- A session stores its model and the server it was picked from (`llm_server`, named
  `ollama_server` before migration 19). A session without one (from before this
  existed, or after a `PATCH` that sent a model alone) or whose server is no longer
  configured is resolved when it is used: the first server that lists its model, else
  the first server, whose "model not available" error then explains.
- A call's LLM requests, its warm-up and the summarising for memory all go to the
  session's server. Picking a model on another server mid-call moves the call there
  from the next turn: an `LLMServerFrame` queued ahead of the model change points
  the LLM service at the new server. Being a frame, it is applied in order with the
  turns, between two requests, like the model change itself.
- Messages name the server ("the language model server (Ollama) at
  gpu.example.lan:11434") only when several are configured, so a single-server setup
  reads as before.

### Actions as sounds

Chatterbox's Turbo model voices nine tags as the sound itself: `[laugh]`, `[chuckle]`,
`[sigh]`, `[gasp]`, `[cough]`, `[clear throat]`, `[sniff]`, `[groan]` and `[shush]`.
Models rarely write such tags when told to, but many write actions between asterisks
unasked (`*laughs*`), which Chatterbox reads aloud as words.

With the session's `expressions` setting on (off by default), the text sent to
Chatterbox has each such action replaced by its tag:

- An action between single asterisks, of at most four words, that names one of the
  nine sounds: `*laughs*`, `*giggles*`, `*sighs softly*`, `*clears her throat*`,
  `*moans*` (`[groan]`), `*shhh*`.
- A longer action becomes the sounds that start its clauses, and the rest of it is not
  read: `*laughs and puts a hand over her mouth*`, `*She sighs, leaning on the counter*`,
  `*lets out a sigh, rubbing her eyes*`, `*waves a hand, then coughs into it*`. One that only
  mentions a sound stays as it is (`*waits for him to stop laughing*`, `*Her laughter
  fades*`), and so does one with a question in it, which is speech.
- Each sentence is rewritten as it is spoken, and an action with a full stop inside is
  cut in two (`*She sniffs.` and `* Fine.`), so an action still open where a sentence
  ends counts as one.
- A single word that sits inside a sentence is emphasis, not an action, and is read
  aloud: `Don't *laugh* at me`.
- Everything else stays exactly as it is: actions with no matching sound (`*smiles*`,
  `*whispers*`), `**bold**`, and any other text.
- Only the request to Chatterbox changes. The transcript, the stored messages and the
  LLM context keep the text as the model wrote it.

With another Chatterbox model the tags are read aloud as words, so the setting is only
useful with Turbo.

### Sound tags asked for

A separate setting, `sound_tags` (off by default), asks the model to write the tags
itself, for models that do so when told to. Either setting, both or neither can be on.

- The instruction in use is added to the end of the session's system prompt, after a
  blank line, in the one place the system instruction of the replies is put together
  (`spoken_system_prompt`, used when a call starts and when one of the three settings
  changes mid-call); the summary still comes after it. The built-in instruction lists
  the nine tags, built from the ones `expressions.py` knows, and asks for one only
  where a person would really make that sound, and for no other stage directions. It
  also says that a tag adds to the words, so the model still says "oh" or "wow" where
  it would: without that, a test with expressive prompts had about a quarter fewer
  spoken exclamations with the instruction than without it, and some tags took the
  place of an "Oh!"; with it, they were as many as without the instruction.
  Each session can have its own text (`sound_tag_prompt`, at most 2000 characters);
  null stands for the built-in one, and text that is empty or equal to it is stored
  as null, so a better built-in text later reaches the sessions that never changed
  it. The session's own system prompt is never changed. Summaries are not asked for
  sounds: their request has its own instruction and no session prompt.
- Before each sentence goes to Chatterbox, the tags in square brackets are cleaned
  (`sound_tags.clean_tags`, after the conversion of actions when that is on too):
  - A known tag stays as it is, so the tags the conversion of actions writes pass.
  - A near miss becomes the tag it means: other letter case, `[laughs]`, `[laughing]`,
    `[clears throat]`, `[chuckles softly]`, and the words the conversion of actions
    takes for a sound, from the same vocabulary (`[giggles]` is `[laugh]`).
  - Other text of up to four words of letters (`[shrug]`, `[smiles warmly]`) is left
    out, with the spaces and punctuation around it tidied (`Sure, [shrugs].` is
    `Sure.`).
  - Longer text, or text with digits or other signs (`[1]`, `[see section 2]`, a link
    `[text](url)`), is content and stays.
  - A tag cut off by the end of a reply (`[clear thro`) is left out.
  - A sentence with nothing left to say is not sent. In place of its audio the TTS
    service yields 10 ms of silence: Pipecat ends a reply's audio when its last
    sentence yields audio (else only after the stop frame timeout, about two minutes
    here), and keeps a reply that had no audio out of the history.
  - A sound written twice (`*gasps* [gasp]`) is voiced twice.
- As with actions, only the request changes: the transcript, the stored messages and
  the LLM context keep the tags as the model wrote them.

Measured on about 70 replies of a model given the built-in instruction: about three
of four replies have a tag, almost all of them known ones; under role-play prompts a
few others (`[clears throat]`, `[shrug]`) and a tag cut off by the reply's length.

## OpenRouter

A session can use a model from an Ollama server, as before, or from
[OpenRouter](https://openrouter.ai), a paid service that passes each request on to one
of many providers of many models; and it can switch between them, also in the middle of
a call. With an OpenRouter model the conversation leaves the network: it is sent to
OpenRouter and to the provider OpenRouter picks. This is the one exception to "no
cloud LLM" in the goals, and only once someone pastes a key into the page.

The work is done in four phases, one after the other, on one branch
(`feat/openrouter`) with one pull request. Each phase marks itself done here and
brings the other sections of this plan (Architecture, Storage, HTTP API, Web UI,
Configuration, Repository layout, Packaging and deployment, Testing) up to date with
what it built.

1. **Groundwork** (done): this design; the LLM backend layer in `upstream.py` with the
   Ollama code behind it (see LLM backends); the rename of `ollama_server` to
   `llm_server` (storage, API, page, tests, VM test, docs). No change in behaviour.
2. **Server** (done): the OpenRouter backend (`openrouter.py`), the key pasted into the
   page and kept in a file of its own, configuration, storage (migrations 20 and 21),
   the endpoints, the reasoning levels per model, the usage of each answer, with tests
   against a fake OpenRouter that speaks the format of real answers (no network). The
   design changed on the way: the key is no longer given in the environment (see The
   key); the server `openrouter` comes and goes with the key; the facts of real calls
   replaced the guesses (see Facts checked).
3. **Page** (done): the key's dialog, the model screen with the saved OpenRouter
   models, the catalogue view, the Model tab, the cost of a call (see Page). On the
   way the catalogue was narrowed to models that write text alone (see Facts
   checked).
4. **Nix and checks** (done): the NixOS module options, an OpenRouter imitation in
   `nix/upstream_stub.py` and a VM test with it, the README, and an end-to-end check
   by hand with a real key (recorded in the pull request).

Where this section says "check", the phase that builds that part checks it (against
OpenRouter's documentation, and by trying it with a key where that is needed) and
corrects this section if the facts differ. "Facts checked" at the end lists what was
checked already.

### One more server

The project already supports several Ollama servers: each has a name, each session
stores which server its model is on, `/api/models` lists models by server and the model
screen filters by server. OpenRouter becomes one more LLM server, named `openrouter`,
offered only while a key is stored (it comes and goes with the key, without a
restart), and listed after the Ollama servers (so a new session without
`VOICEDM_DEFAULT_MODEL` still takes the first Ollama server's first model). Ollama servers are named by host and port, so an Ollama URL whose name would be
`openrouter` (`http://openrouter/`) is refused at startup.

- A session stores `llm_server = 'openrouter'` and the OpenRouter model id (such as
  `vendor/model` or `vendor/model:free`) as its `model`. Picking an OpenRouter model
  mid-call moves the call there from the next turn, exactly as picking a model on
  another Ollama server does (`LLMServerFrame` ahead of the model change), and the
  other way round. The summariser follows the call's server, as now.
- A session whose stored server is `openrouter` while no key is stored keeps it (the
  backend is always there, only not offered: `Upstreams.known` has every server,
  `Upstreams.backends` the ones offered now). Moving a session there is refused
  (422), a call on it gets the message below at its warm-up and on each reply, and
  nothing crashes: "“vendor/model” is an OpenRouter model, and no OpenRouter key is
  stored. Add one in Settings, or pick another model." The page shows "No OpenRouter
  key is stored, so a call on this OpenRouter model cannot start. Add one in
  Settings, or pick another model." instead of the Call button's usual reason.
- Without a key the catalogue can still be browsed and models saved or removed (both
  need no key); the saved models are listed in `/api/models` only while a key is
  stored, and "Use now" needs one (the 422 above).
- Messages about OpenRouter name it "OpenRouter" (a constant beside `OLLAMA` and
  `CHATTERBOX` in `upstream.py`), whether or not other servers are configured.

### LLM backends

Built in phase 1. `upstream.py` has a small backend interface, `LLMBackend` (an
abstract class), with one backend object per server name. `Upstreams` keeps them in
`backends` (name -> backend, Ollama servers first, in the configured order) and
passes each call to the backend of the server named in it: `Upstreams.backend(server)`
(None is the first server; a name that is not configured is a `KeyError`, as before,
since callers resolve a stored server first with `resolve_server`). The Ollama code
is in `OllamaBackend`; phase 2 adds `OpenRouterBackend` beside it and hands it in with
`Upstreams(ollama, chatterbox_url, client, tts_timeout, backends=[...])` (a name that
is taken already is refused). The voice server (Chatterbox) is not an LLM backend and
stays in `Upstreams` as before.

- **Every backend has** `name` and `client` (the app's shared `httpx` client), and
  implements `service(alone)` (how messages name it; `alone` when it is the only LLM
  server), `list_models()` (names), `describe_models()` (what `/api/models` shows of
  each), `chat(model, messages, limit, *, context_size, keep_alive, think)` (a one-off
  request, for the summaries; the reply text without reasoning) and
  `stream_chat(model, messages, *, context_size, keep_alive, think)` (the call's
  replies, an async iterator of `ChatPiece`). A backend that has no use for
  `context_size` or `keep_alive` ignores them.
- **The reply stream** comes as `ChatPiece`s, the same from every backend: `text`
  (answer text), `reasoning` (reasoning text, only ever counted), `done` (the last
  piece) and `usage` (on the last piece, when the server reports it: `Usage` with
  `prompt_tokens`, `reply_tokens` and `detail`, the backend's own text for the log).
  So the call's LLM service (`ChatLLMService` in `llm.py`) and the summariser
  (`llm_summariser` in `memory.py`) are shared by all backends. Leaving the iteration
  early closes the connection. Errors are `UpstreamError`s, as before.
- **Capabilities** a backend may lack, each a constant in `upstream.py`: `HEALTH`
  (`ok()`: the health check the page polls may ask it), `WARM_UP` (`warm_up(model, *,
  context_size, keep_alive)`), `UNLOAD` (`unload(model)` and `loaded_models()`),
  `MEMORY` (`loaded_memory()`: the models it has loaded and the memory they hold, also
  the "loaded" mark in its model list) and `LOADED_CONTEXT` (`loaded_context(model)`:
  the context size a model really got). A backend lists the ones it has in its
  `capabilities` (a frozenset); the base class's methods for them do nothing. Callers
  ask `Upstreams.can(server, capability)` instead of checking a server's name, and
  `Upstreams` itself does nothing for a backend that lacks one: `warm_up_model`
  returns None (success) at once, `release` unloads nothing and returns True,
  `loaded_context` gives None, and `ollama_health` (so `/api/health`), `memory_all`
  (`/api/memory`) and `unload_all` ("Unload all") leave the server out.
  `OllamaBackend` has all five; `OpenRouterBackend` none. The bot still sends the page
  the warm-up messages under the key `ollama` for any LLM server, which then finish at
  once; phase 2 decides whether to skip them (`Upstreams.can(server, WARM_UP)`).
- **What a call learns about a model's reasoning option** (values a server refused,
  models seen reasoning) stays in `ThinkOption` (`llm.py`), kept per server and model,
  so it covers OpenRouter models without change. The value a backend gets is
  `think`, of the type `Think` in `upstream.py`: None (nothing sent), a bool, or a
  string (an effort level, or `openrouter.CHEAPEST`, the least reasoning a summary
  asks for). Each backend makes it from the session's setting
  (`LLMBackend.think_option(reasoning, side=...)`; `Upstreams.think_option(reasoning,
  server, side=...)`, which `ThinkOption` is given as `option`). Whether an error is
  a refusal of the option is decided by `think_refused()`: a 4xx other than
  401/402/403/404/408/429 whose message, without quoted names, speaks of "think",
  "reasoning" or "effort". That covers Ollama's wording and OpenRouter's one
  refusal (see Reasoning levels). A refused level is told as "The server does not
  take Reasoning “High” for the model “…”, so the setting is left out and the model
  does what it does by default."; a refused `CHEAPEST` is left out without a word
  (only summaries ask for it). A refusal is only retried when no text of the reply
  has been written yet.
- `explain()` says "model" for any service but the voice server, so it already
  serves an OpenRouter service name.

We keep our own client and do not use Pipecat's OpenRouter service: a call switches
servers mid-call, and the summariser shares the client with the call.

### The key

The key is pasted into the page (Settings), not given in an environment variable:
there is no variable and no NixOS option for it. It is sent as `Authorization: Bearer
<key>`, and only to the requests that need it (chat and `/key`; the public model list
gets none). No attribution headers (`HTTP-Referer`, `X-Title`) are sent.

- **Where it is kept**: `openrouter-key` in `VOICEDM_DATA_DIR`, a file of its own,
  mode 0600 (readable and writable only by the service user), written whole or not at
  all (a new file, made 0600 whatever the umask, synced and renamed over the old one;
  `openrouter.KeyFile`). Not in SQLite, so a copy of the database does not carry the
  key. A key file others could read is made private when it is read at startup; one
  that cannot be read or holds no key leaves OpenRouter off, with a warning that never
  quotes it.
- **Never shown**: in the program the key is a `config.Secret`, whose `repr` and
  `str` hide it. Error text from OpenRouter is cleaned of it before it is logged or
  shown, and of an error answer only `error.message` is kept (an answer may carry the
  account's `user_id` beside it). The page only ever gets whether a key is stored and
  its last four characters (none for a key shorter than 16). `GET /api/v1/key`
  answers with a `label`, a masked form of the key; it is never passed on.
  `tests/test_openrouter_api.py` checks every answer of the API, the log (loguru and
  the standard `logging`, at DEBUG) and the database files through storing, checking,
  using and removing a key, with OpenRouter repeating the key in an error; and the
  file's mode.
- **Checked when pasted**: one `GET {base}/key` with the new key (a person asked, so
  the "nothing in the background" rule allows it). A key OpenRouter does not accept
  (401) is not stored, and a key stored before stays. If OpenRouter cannot be asked
  (no connection, a timeout, an error status other than 401, an answer that cannot be
  read), the key is stored and the answer says it could not be checked.
- **Coming and going**: storing a key makes the `openrouter` server offered at once
  (`OpenRouterBackend.set_key`); removing it takes it away. A call already running on
  an OpenRouter model gets the "no key" message on its next reply.
- **No login**: voicedm has none, so anyone who can open the page can set, replace or
  remove the key and spend its credit. The README says so where the key is described.
- **OpenRouter alone**: `VOICEDM_OLLAMA_URL=off` configures no Ollama server. Until a
  key is stored there is then no LLM server at all: the page loads, the log says
  "No LLM server: no Ollama server is configured and no OpenRouter key is stored. Add
  a key in Settings.", and a first session cannot be made (503 "No OpenRouter key is
  stored. Add one in Settings."). Everything that needs an Ollama server asks
  `Upstreams.can` already: `/api/health` has no Ollama servers (`upstreams.ollama` is
  false, `llm_servers` has `openrouter` once a key is stored), the Memory tab and
  "Unload all" list nothing. A new session takes the first saved OpenRouter model.

The key endpoints (exact shapes for the page):

- `GET /api/openrouter/key` → 200 `{"set": bool, "hint": "…wxyz" | null, "check":
  null}`. No request to OpenRouter.
- `GET /api/openrouter/key?check=true` → the same with, when a key is set, `"check"`
  the result of one `GET /key` to OpenRouter: `{"checked": true, "valid": true,
  "error": null, "limit": number | null, "limit_remaining": number | null,
  "limit_reset": string | null, "usage": number | null, "is_free_tier": bool | null,
  "expires_at": "ISO time" | null}` (amounts in US dollars of credit; `limit` null:
  no spending limit; `limit_remaining` is the remaining credit to show; `expires_at`
  to show when set); `{"checked": true, "valid": false, "error": "OpenRouter does not
  accept the stored key. Add a working key in Settings."}` for a key OpenRouter
  rejects; `{"checked": false, "valid": null, "error": "Cannot reach OpenRouter."}`
  (or another message from the Errors table) when it cannot be asked.
- `PUT /api/openrouter/key` with `{"key": "..."}` → 200 `{"set": true, "hint",
  "check"}` as above (`check.checked` false with `"error": "The key is stored, but it
  could not be checked: Cannot reach OpenRouter."` when OpenRouter cannot be asked).
  422 with `{"detail": message}`: "Paste an OpenRouter key." (empty or only white
  space), "That is too long to be an OpenRouter key." (over 500 characters), "An
  OpenRouter key has no spaces in it; paste the key alone.", "That is not an
  OpenRouter key: it has characters a key does not have." (outside printable ASCII),
  "OpenRouter does not accept this key, so it was not stored. Check that it was
  copied whole." White space around the key is dropped; no prefix is asked for. A
  body that is not `{"key": string}` gets FastAPI's usual 422. 500 "The key could not
  be stored: <reason>." when the file cannot be written.
- `DELETE /api/openrouter/key` → 204, also when no key was stored. 500 "The key could
  not be removed: <reason>." when the file cannot be deleted.
- `GET /api/health` gains `llm_servers` (every LLM server offered now, by name: each
  Ollama server's answer, and `true` for `openrouter` while a key is stored; it is
  never asked) and `openrouter_key` (bool). The page's `sessionServerUp` reads
  `llm_servers` first.

### Requests

OpenAI-style chat at `{base}/chat/completions`, where `base` is
`https://openrouter.ai/api/v1` (`VOICEDM_OPENROUTER_URL` overrides it, for the VM
test's imitation; it is not meant for anything else). The call's replies are streamed
(`stream: true`, server-sent events); summaries are not. The body:

- `model`, `messages` (system, user and assistant messages with text content, laid
  out as for Ollama; see Memory) and `stream`.
- `provider: {"data_collection": "deny"}`, unless
  `VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION=true`; with the session's "Prefer the
  fastest provider" on, also `"sort": "latency"` in the same object (with data
  collection allowed and the setting off, no `provider` at all).
- `reasoning` as the session's Reasoning setting says (see Reasoning levels).
- No `max_tokens`: reasoning counts against it, and one too small leaves an empty
  answer (`finish_reason: "length"`) that is billed all the same. No `usage` or
  `stream_options` field: OpenRouter sends the usage unasked (seen).
- A last message from the assistant (a cut-off reply to go on with) is sent without
  the whitespace at its end, which some providers refuse.

The stream (as seen in real calls): lines are `data: {json}`, and `data: [DONE]` ends
it. Lines starting with `:` are comments (`: OPENROUTER PROCESSING`, documented for
slow starts; none were seen in short replies) and are skipped. Each chunk is
`{"id", "object": "chat.completion.chunk", "created", "model", "provider",
"choices": [{"index": 0, "delta": {"content", "role"}, "finish_reason",
"native_finish_reason"}]}`; `delta.content` may be `""`. A reasoning chunk has
`"content": ""`, `"reasoning": "<text>"` and `"reasoning_details": [{"type":
"reasoning.text", "text": "<the same text>", ...}]`; only `delta.reasoning` is counted,
and `"reasoning": null` comes on the chunk that ends it. A reply ends with two chunks
with `finish_reason: "stop"`: the first without usage, the second (with
`"service_tier": null`) with `usage`: `{"prompt_tokens", "completion_tokens",
"total_tokens", "cost" (US dollars, a number), "is_byok", "prompt_tokens_details":
{"cached_tokens", "cache_write_tokens", ...}, "cost_details", "completion_tokens_details":
{"reasoning_tokens", ...}}`. So the stream is read to `[DONE]`, and the usage taken
wherever it comes; a stream that stops without `[DONE]` and without a
`finish_reason` was cut off. Without `stream`, the answer is `{"choices": [{"message":
{"role", "content", "refusal", "reasoning"}, "finish_reason"}], "usage", "provider"}`.
Closing the connection (an interruption) stops the generation and the billing with
providers that support it.

`provider: {"data_collection": "deny", "sort": "latency"}` is accepted; on one try
`sort: "latency"` brought the first data after 0.5 s against 1.65 s without.

The reply's cost goes to the log line with the usage, and to the page as a server
message after the reply: `{"type": "usage", "cost", "prompt_tokens", "reply_tokens",
"reasoning_tokens"}` (sent only when OpenRouter gives a cost; the page may ignore it).

### Reasoning levels

The session's Reasoning setting (`reasoning`, a string as now) gains the effort levels
OpenRouter knows, highest first: `max`, `xhigh`, `high`, `medium`, `low`, `minimal`.
`default`, `on` and `off` stay. For Ollama models the choices stay Default, On and
Off.

Each OpenRouter model may carry a `reasoning` object in the model list:
`supported_efforts` (the levels it takes, highest first, possibly with `none`),
`default_effort`, `default_enabled` (whether it reasons when nothing is asked),
`mandatory` (it always reasons; `effort: "none"` is refused), and two fields voicedm
does not use, `supports_max_tokens` and `persistent` (`persistent` is not an effort
level and is never sent). A model without the object does not reason, and the setting
shows only "Model default". The choices are built from the current model:

- "Model default (…)": `default_effort` when `default_enabled` is not false, "off"
  when it is false, nothing in brackets when neither says.
- Each level in `supported_efforts` except `none`, in the order given.
- A model that reasons but lists no levels (no `supported_efforts`): On.
- Off, unless `mandatory`.

What is sent: Default sends no `reasoning` field; a level sends `reasoning: {"effort":
level}`; On sends `reasoning: {"enabled": true}`; Off sends `reasoning: {"effort":
"none"}` when `none` is listed and `reasoning: {"enabled": false}` otherwise (in the
model list read, every model that is not `mandatory` and lists levels listed `none`).

What OpenRouter does with it (seen, on a model listing `xhigh`, `high`, `low`, `none`):
no field: it reasons; `{"effort": "low"}`: it reasons less; `{"effort": "none"}` and
`{"enabled": false}`: no reasoning, `reasoning_tokens` 0; `{"effort": "medium"}`, a
level the model does not list: taken (HTTP 200), and it reasons, so a level is mapped,
never refused; `{"effort": "high"}` on a model without reasoning: taken and ignored.
The one refusal: Off (either form) on a `mandatory` model, HTTP 400 `{"error":
{"message": "Reasoning is mandatory for this endpoint and cannot be disabled.",
"code": 400, "metadata": {"provider_name": null}}}`. The request then goes once more
without `reasoning`, Off is left out for that model, and the page gets the notice it
gets when Ollama refuses Off.
When a session moves to a model that does not offer its saved value (a level on an
Ollama model or on a model without it, Off on a `mandatory` one, On on a model with
levels), the stored setting becomes `default` and the page gets a one-line notice
(key `think`) saying so. The reasoning text is not excluded from the response
(`reasoning.exclude` is not sent): voicedm counts its words for the page's reasoning
indicator, as for Ollama, and never speaks, stores or shows the text. Some models do
not return their reasoning (it is billed all the same); their replies show no count.

Summaries use the cheapest reasoning the model allows: Off where it is not
`mandatory`, else the lowest level it lists, else nothing (`openrouter.CHEAPEST`, made
into a field from what is known of the model). They are not sent with `sort:
"latency"` unless the session prefers the fastest provider, as for replies. A value
OpenRouter refuses for a model is learnt and left out as for Ollama (`ThinkOption`).

The hint under the setting says that higher effort starts the answer later and costs
more, and that OpenRouter bills reasoning although it is never spoken.

### What OpenRouter does not have

Warm-up, unload, keep-alive, loaded memory and loaded context do nothing for
OpenRouter (the backend lacks those capabilities), and the page hides those controls
for its models (keep-alive, the "loaded" marks, its server in the Memory tab, and its
part of "Unload all"). The context size setting stays, as the limit on how much of the
conversation is sent (the memory budget works as for Ollama), capped at the model's
`context_length`; the window the budget uses is the smaller of the two, and the page
offers no size above the model's.

A call still starts with the warm-up message the page knows (`warmup` with the key
`ollama`, kept for the page's sake), and for an OpenRouter model it is done at once,
without a request. A move to an OpenRouter model in the middle of a call sends no
warm-up messages; the model is only checked against the saved models. Without a key
that check ends with the warm-up's error message, "No OpenRouter key is stored. Add one
in Settings.", and the call goes on with the model it had. The log says the model
"takes at most" so many tokens where it says "was loaded with" for Ollama.

### Nothing in the background

voicedm sends OpenRouter nothing on its own while no call is running, the rule it
already follows for the voice server. The health polling never reaches OpenRouter;
`/api/health` only says whether a key is stored. The catalogue is fetched when the
page asks for it and kept for about an hour (one fetch at a time; a failed fetch
keeps the old copy, marked stale). The key is checked (`GET {base}/key`) when it is
pasted in, and when the page asks with `?check=true` (when a person opens the place
that shows the credit), never otherwise. Requests that a person's action causes (a
`PATCH` checking a model against the catalogue, a call) are fine.

### Errors

Errors before a stream starts come with an HTTP status and a JSON body
`{"error": {"message", "code" (the same status), "metadata"}}` (seen); the
documentation adds `metadata.error_type`, a typed code. An answer may carry more beside
`error` (an unknown model's carries the account's `user_id`), so only `error.message`
is ever kept, logged or shown. Errors after the stream has started come inside it, by
the documentation (none could be made to happen): a chunk with a top-level `error` of
the same shape (the HTTP status stays 200) and `finish_reason: "error"`, after which
the stream ends. Each becomes a plain message (`explain_openrouter` in
`openrouter.py`, which `explain()` hands OpenRouter's errors to):

| Case | Message |
|---|---|
| 401: a wrong key ("User not found.", seen) | OpenRouter does not accept the stored key. Add a working key in Settings. |
| 402 (`payment_required`; documented) | The OpenRouter account is out of credits. |
| 403 with `metadata.limit_source` (documented) | The OpenRouter key has reached its spending limit. |
| 403 moderation or refusal (documented) | The provider refused the request: its message. |
| 403, anything else | OpenRouter refused the request: its message. |
| 429 (seen from a `:free` model: "Provider returned error", with `metadata.raw` saying the model is "temporarily rate-limited upstream" and `metadata.limit_source` "upstream_provider_shared_pool") | OpenRouter is limiting requests; try again in a moment. Free models allow only a few requests a minute and a day. |
| 404 with `metadata.failed_routing_step` "Filter by Data Policy", or "data policy" in the message (seen: "No endpoints found matching your data policy (Free model training). Configure: …") | No provider of “model” takes requests without keeping them, so it cannot be used here. Pick another model in Settings. |
| 404, any other (seen: "No allowed providers are available for the selected model. …") | OpenRouter has no provider for “model” now: its message |
| 400 "… is not a valid model ID" (seen) | OpenRouter does not know the model “model”. Pick another in Settings. |
| another 4xx | OpenRouter returned an error (HTTP n): its message |
| 5xx, an error inside the stream | OpenRouter reported an error: its message |
| no connection / no answer in time | Cannot reach OpenRouter. / OpenRouter did not answer in time. |
| the stream stops early | OpenRouter stopped answering before the reply was complete. |
| an answer that cannot be read | OpenRouter sent an answer that could not be used. |

Two of three `:free` models tried were refused for the data policy, and the same
model answered with `data_collection` left out. In phase 4's check two more `:free`
models were refused the same way, two others answered under `"deny"`, and one gave
the 429 above.

### Continuing a cut-off reply

When speech gives no words and it cut off a reply, voicedm sends the request again
ending with the reply so far as an assistant message, and the model continues it (see
Speech without words). Seen in real calls (the same request, no special flag):

- A plain model continued exactly, starting with the space (`" and every morning …"`).
- A reasoning model with reasoning off continued without the space (`"and every
  morning …"` after `"… above a bakery,"`).
- The same model reasoning by default reasoned briefly, then went on with a new
  sentence.
- A model whose reasoning is mandatory answered, but told the story over in other
  words (`"Once to the left of the bakery, a small grey cat named Miso …"` after a
  reply that began `"Once upon a time there was a small grey cat named Miso."`).
- No request was refused for ending with an assistant message.

So `replies.continued` joins the two parts with exactly one gap (`joined`: the
whitespace either wrote, a line break before a space, or a space when neither wrote
one and the continuation does not start with a mark such as a comma), and counts as
starting over not only a continuation that repeats the first 40 letters but also one
that starts with the reply's first word, capitalised, and within its first 30 words
repeats five words in a row of the reply's first sentence, or two different runs of
three words of it (`retold`); the new text then replaces the old. The second form was
added after the end-to-end check, where a model that always reasons told a story over
with another name ("In a quiet, ancient library, an owl named Orion …" after "In a
quiet old library, there lived an owl named Hoot. …"), which the first did not catch,
so the stored message held both tellings. The page applies the same rule while the
text comes in (`startedOver` and `retold` in `app.js`), so the live transcript and the
stored message agree. What is still not caught: in the same check that model, asked
three more times to go on after a noise, told the story over each time, twice
starting with another first word ("Finn the fox had found …" after "In a tall
lighthouse …"); such a reply keeps both tellings. The rule does not ask that the heard part end mid-sentence: in a call
it always ends at a sentence end, since the voice speaks whole sentences. Should a
request ever be refused as put (HTTP 400 or 422) while going on, the reply stays as it
was, logged only, without an error for the user.

### Prompt cache

No cache management for OpenRouter in this work (no `cache_control` breakpoints).
Requests keep their stable beginning (system prompt, summary, history; see Memory),
which providers that cache on their own benefit from.

Seen in phase 4's check, over 10 and more turns on one model: every request began
with exactly the messages of the one before (checked message by message). Whether
the provider used its cache (`usage.prompt_tokens_details.cached_tokens`) depended
on the provider OpenRouter picked, not on voicedm: one provider cached about 80% of
the prompt on most requests, others cached nothing or now and then, and OpenRouter
moved one model's requests between two or three providers, with or without
"Prefer the fastest provider". `cache_write_tokens` was always 0.

### Storage

- Migration 19 (phase 1) renames `sessions.ollama_server` to `llm_server`
  (`ALTER TABLE ... RENAME COLUMN`); the API field is renamed with it.
- Migration 20 (phase 2) adds `sessions.fast_provider INTEGER NOT NULL DEFAULT 1`
  ("Prefer the fastest provider", copied to new sessions like the other settings).
  Migration 21 adds a table of the owner's saved OpenRouter models, with enough of each model that the model
  screen works when the catalogue cannot be fetched:

  ```sql
  saved_models (
    id             TEXT PRIMARY KEY, -- OpenRouter model id, such as 'vendor/model:free'
    name           TEXT NOT NULL,    -- its display name ('Vendor: Model'); the id until known
    context_length INTEGER,          -- tokens; NULL: not known yet
    prompt_price   TEXT,             -- USD per token, as OpenRouter writes it ('0.0000015')
    completion_price TEXT,
    reasoning      TEXT,             -- the model's reasoning object as JSON; NULL: none
    created        INTEGER,          -- when OpenRouter added it (Unix seconds)
    offered        INTEGER,          -- 1/0: the catalogue last read lists it; NULL: not read since
    saved_at       TEXT NOT NULL
  )

  app_state (                        -- small facts about the server's own state
    key   TEXT PRIMARY KEY,          -- such as 'openrouter_models_seeded'
    value TEXT NOT NULL
  )
  ```

  Each fetch of the catalogue refreshes the saved rows from it. A saved model the
  catalogue no longer lists stays, marked as not offered any more.
- `reasoning` keeps storing a string and takes the level names.
- `VOICEDM_OPENROUTER_MODELS` (ids, separated by commas) fills the saved list on the
  first start of a database, key or not (only their ids: their details come with the
  first catalogue read); that it was done is recorded in `app_state`, so removing
  every saved model does not bring them back.

### Models: two views

1. **The model screen** ("choose a model") stays the quick picker: the Ollama models
   plus the saved OpenRouter models under the `openrouter` server, which show their
   context length and their price per million tokens (input and output) where Ollama
   models show their size, and a reasoning mark. A button opens the catalogue view.
2. **The OpenRouter catalogue view**: every model that writes text alone and can be used
   for a chat (see the model list below), with a search by name or provider; filters
   for free only, a maximum price (per million tokens of output), a minimum context
   length, "can reason" and "can turn reasoning off"; sorting by price, context,
   newest or name. Each row: name, provider, context, input and output price, a
   reasoning badge, and two actions: "Use now" (sets the session's model, on the
   `openrouter` server) and save / unsave (adds the model to the quick picker or
   takes it off).

### Endpoints

Exact shapes, for the page (phase 3). Prices are numbers in US dollars per million
tokens (null when OpenRouter gives none, or a negative one, as for its routers);
`context_length` is tokens (null: not known yet); `created` is Unix seconds.

**A model, as the catalogue describes it** (`ModelInfo.describe`):

```json
{"id": "vendor/model:free", "name": "Vendor: Model", "provider": "vendor",
 "context_length": 131072, "prompt_price": 0.0, "completion_price": 0.0,
 "free": true, "created": 1797000000,
 "reasoning": {"efforts": ["high", "low"], "default_effort": "high",
               "default_enabled": null, "mandatory": false},
 "reasoning_choices": ["default", "high", "low", "off"],
 "reasoning_default": "high"}
```

`provider` is the part of the id before the `/` (without a leading `~`); `reasoning`
is null for a model that does not reason, else its levels without `none`
(`efforts`: empty when it reasons without levels), `default_effort`,
`default_enabled` and `mandatory`. `reasoning_choices` are the values the Reasoning
setting offers for it, in order (see Reasoning levels; for a saved model whose
details are not known yet, all nine). `reasoning_default` is what "Model default"
means for it: a level, `"on"`, `"off"`, or null when the model does not say.

- `GET /api/openrouter/catalogue[?refresh=true]` → 200 `{"models": [model + "saved":
  bool, ...], "fetched_at": "2026-12-17T10:00:00+00:00", "stale": bool, "error":
  string | null}`, in OpenRouter's order, only models that can chat and write text
  alone (see Facts checked).
  Needs no key. Read from OpenRouter when there is no copy or the copy is an hour
  old, or with `refresh=true` (a button); after a failed read, not again for a
  minute unless refreshed. A failed read with a copy in hand gives the copy with
  `stale: true` and the reason in `error` (such as "Cannot reach OpenRouter."); with
  none, 502 `{"detail": reason}`.
- `GET /api/openrouter/saved` → 200, the saved models (as in `/api/models` below),
  key or not; nothing is asked of OpenRouter.
- `PUT /api/openrouter/saved/{id}` (the id as it is, slash and all: FastAPI's
  `{model:path}`; ids may hold `:` and `~`, which the page should percent-encode
  with `encodeURIComponent` except for the `/`) → 200 model + `{"saved": true,
  "added": bool}` (`added` false when it was saved already; its details are then
  brought up to date). Needs no key. 404 `"OpenRouter does not list the model
  “id” as one that can chat."`; 502 with the reason when the catalogue cannot be read.
- `DELETE /api/openrouter/saved/{id}` → 204; 404 `"“id” is not saved."`. Sessions
  on it keep it.
- `GET`, `PUT` and `DELETE /api/openrouter/key`: see The key.
- `GET /api/models` → each server entry gains `kind` (`"ollama"` or `"openrouter"`)
  and `can` (its capabilities, sorted: `health`, `loaded_context`, `memory`,
  `unload`, `warm_up` for Ollama, `[]` for OpenRouter), so the page hides controls
  without checking names. The `openrouter` entry is there only while a key is
  stored, after the Ollama servers. Each Ollama model gains `"reasoning_choices":
  ["default", "on", "off"]` and `"reasoning_default": null`. Each OpenRouter model is
  the model above plus the fields an Ollama model has, so the page can treat both
  alike: `"name"` is the id (what a session stores as `model`), `"title"` the display
  name, `size`, `parameter_size`, `quantization_level` and `family` null,
  `"capabilities": ["thinking"]` for one that reasons (else `[]`), `"loaded": false`,
  `"reasoned"` as for Ollama, `"offered"` (false when the catalogue last read no
  longer lists it, null before it was read since it was saved) and `"known"` (false
  for a saved id whose details were not read yet). It is read from the database
  alone: listing models never asks OpenRouter anything.
- `PATCH /api/sessions/{id}` takes `fast_provider` (a boolean; every session has it,
  `true` by default, copied to new sessions) and the level names in `reasoning`. A
  model sent with `"llm_server": "openrouter"` is checked against the saved models,
  then the catalogue. Without a key that is 422 "“id” is an OpenRouter model, and no
  OpenRouter key is stored. Add one in Settings, or pick another model." `reasoning`
  is checked against the session's model (the new one when both are sent): 422 "The
  model “id” does not take Reasoning “High”." (for an Ollama model any level; Off
  for one that always reasons). When only the model changes and the new one does not
  offer the session's setting, the setting becomes `default`, and the answer's
  `notice` is `{"key": "think", "message": "The model “id” does not take Reasoning
  “Max”, so Reasoning is back to Model default."}`; otherwise `notice` is null. A
  running call gets the new setting with the model. The answer of every `PATCH` has
  `notice`.

The names the page shows for the values: Model default, On, Off, Max, Extra high,
High, Medium, Low, Minimal (`config.REASONING_LABELS`).

### Page

Built in phase 3. What the page shows for a server is decided by the `kind` and `can`
of its entry in `/api/models`; the name `openrouter` is used only for a session whose
model is on OpenRouter while no key is stored, when `/api/models` does not list that
server. Nothing on the page asks OpenRouter anything by itself: page load, the health
polling and the model screen read only voicedm's own state (`/api/models`,
`/api/openrouter/saved`, `GET /api/openrouter/key` without `check`); the catalogue is
asked for when its view opens, and the key is checked when its dialog opens or Check
again is pressed.

- **The key** has a small dialog of its own, "OpenRouter key", over whatever opened it
  (a centred dialog; a sheet from the bottom on a phone). It is a setting of the whole
  app, not of a session, so it is not on a Settings tab (the row of six has no room
  for a seventh on a desktop-width dialog either); instead it opens from every place
  that needs a key: the model screen's foot ("OpenRouter key", or "Add a key" while
  saved models wait for one), the catalogue's top line ("Key and credit" / "Add a
  key"), "Use now" in the catalogue while no key is stored, the Model tab's line under
  an OpenRouter model ("OpenRouter key" / "Add an OpenRouter key"), and the notice of
  a session on an OpenRouter model without a key, which has an "Add a key" button. It
  says what OpenRouter is, with a link to openrouter.ai/settings/keys; whether a key
  is stored ("A key ending in …7e2d is stored." or "No key is stored."); on opening,
  "Checking it with OpenRouter…" and then the check: "It works. Credit left: $17.50 of
  $20.00, renewed monthly. Spent with it so far: $2.50. It expires on <date and
  time>." (the expiry, sent in UTC, as a date and time in the reader's own zone; "The key has no
  spending limit." when it has none), or the server's message in red. Check again and
  Remove key (after a confirmation: "Remove the OpenRouter key? Sessions on OpenRouter
  models cannot answer until a key is added again.") are there while a key is stored.
  The field is a password field, "Paste a key" or "Replace it with another key", with
  Store / Replace; it never shows a stored key (the server never sends one) and is
  cleared when the key is stored or the dialog closes. The server's messages show
  under it as they come. Under everything, once: "The key is kept on the voicedm
  server, not in this browser, and is never shown again. Anyone who can open this page
  can use it, replace it or remove it." Opened from "Use now", it first says "To use
  “Model”, add an OpenRouter key first. The model is used as soon as the key is
  stored.", and storing a key then uses that model and closes back to Settings.
- **The model screen** lists the saved OpenRouter models under the server filter's
  own entry, "OpenRouter", after the Ollama servers, while a key is stored. Such a row
  shows the model's display name ("Vendor: Model"), its context and its price per
  million tokens ("1M context · $0.034 in, $0.46 out per 1M tokens"; "Free"), and
  "reasoning" or "always reasons" where an Ollama row shows size and "loaded"; "no
  longer offered" when the catalogue last read does not list it, and "details not
  read yet" for one saved by id only. The session's own OpenRouter model is listed
  even when it is not saved, marked "not saved". With the key stored but nothing
  saved, the OpenRouter entry says "No OpenRouter models are saved yet. Browse
  OpenRouter models and save the ones you want here." Without a key the saved models
  are not listed and the foot says "4 saved OpenRouter models are not listed, as no
  OpenRouter key is stored. Add a key to use them." The foot has "Browse OpenRouter
  models" always (the one way in for an Ollama-only setup, which sees nothing else of
  OpenRouter), the key's button once there is a key or a saved model, and "Edit saved"
  while models are saved: it turns the list into the saved models, each with a Remove
  button ("Remove Vendor: Model from the saved models" for screen readers; no
  confirmation, as a model is saved again with one press), with "Done editing" to go
  back. The list box of models cannot hold buttons, hence the separate mode.
- **The catalogue view**, "OpenRouter models", is a larger dialog of its own over the
  model screen (the full sheet on a phone). From the top: the key's line; a search
  field ("Search by name or provider"; every word typed must be in the name, the id
  or the provider; applied 120 ms after typing pauses); "Filters and order", a
  disclosure open on a wider screen and closed on a phone, saying how many filters are
  on: Free only, Can reason, Can turn reasoning off, Saved only, "Output price at
  most" ($0.50 to $30 per million tokens), "Context at least" (16k to 1M tokens) and
  Order (price, lowest first, by output then input price, unknown prices last;
  context, largest first; newest first; name); a line with the count ("12 of 364
  models · list read 8 min ago"), the outcome of the last action, or for a stale copy
  "… This list is old, as OpenRouter could not be asked again: Cannot reach
  OpenRouter.", with Refresh (`?refresh=true`). Each row: the display name, the id,
  provider · context · input and output price, a reasoning badge ("Reasoning Low to
  Max", "Reasoning High", "Reasoning on / off", "Reasoning always on", "…, always on"
  for a model that must reason at its levels), "current" for the session's model, a
  star (a toggle button, `aria-pressed`, "Save Vendor: Model" for screen readers) and
  "Use now". The rows are made once per reading of the catalogue and only picked and
  ordered by the filters, so typing stays smooth with a few hundred. Loading says
  "Loading the models from OpenRouter…"; a failed first read says "Cannot load the
  models: …" with Try again; no match says "No model matches the search and filters."
  with "Clear search and filters". Use now saves the session's model at once (as
  picking it in the model screen does, with a note if Reasoning was reset) and closes
  the catalogue and the model screen, back to the Model tab. Free models that the
  no-data-collection rule refuses cannot be told apart in advance; the call says so.
- **The Model tab**, for an OpenRouter model: under the model's row, "While this model
  is chosen, the conversation is sent to OpenRouter and to the provider it picks."
  with the key's button; "No OpenRouter key is stored, so this model cannot answer."
  in the warning colour without a key. Context sizes above the model's are not
  offered (the session's own stays, marked "(more than the model takes)"), and the
  hint says "How much of the conversation is sent with each reply; this model takes
  at most 1M tokens. More costs more per reply." where a server that loads models
  (`loaded_context`) keeps the old one. Keep-alive is shown only where the server can
  `unload`. The Reasoning choices are the model's `reasoning_choices`, the first as
  "Model default (high)" from `reasoning_default` (lower case, nothing in brackets when
  null), the rest by their names; a value the session has that the model does not
  offer stays listed, "(not offered by this model)". The hint: "Higher effort starts
  the answer later and costs more. OpenRouter bills the reasoning although it is never
  spoken." ("Reasoning starts …" for a model without levels; "This model does not
  reason." for one that does not; "This model always reasons, so Off is not offered."
  added for one that must). "Prefer the fastest provider" (a checkbox, "Replies start
  sooner, but may cost more.") is shown for OpenRouter models only. A model change
  that resets Reasoning adds the `notice` of the PATCH answer to the note under the
  tabs: "Saved. The model “…” does not take Reasoning “Max”, so Reasoning is back to
  Model default." The settings summary names the server "OpenRouter".
- **During a call**, each `usage` message adds its cost to a running total shown
  quietly after the state ("Listening · $0.000038"; on a phone on a small line under
  the state), only once an OpenRouter reply has reported one, so never for Ollama.
  Amounts have two decimals from a dollar up, four from a cent, and two significant
  digits below ($0.0000052), so a call's cost is never "$0.00". Its tooltip and the
  text screen readers get say "What this call has cost on OpenRouter so far (2
  replies)"; after the call "What the last call cost on OpenRouter". A new call or
  another session clears it. The reasoning indicator works for OpenRouter replies as
  for Ollama, and the call's messages (no key, a refused model, other errors) come as
  the page's usual notices.

### Configuration and Nix

| Variable | Default | Meaning |
|---|---|---|
| `VOICEDM_OPENROUTER_MODELS` | unset | Model ids to save on the first start, separated by commas |
| `VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION` | `false` | `true` drops `data_collection: "deny"` |
| `VOICEDM_OPENROUTER_URL` | `https://openrouter.ai/api/v1` | For the VM test's imitation only |

There is no variable for the key: it is pasted into the page (see The key).

NixOS module (phase 4): `openrouter.models` (the starting list; default `[ ]`) and
`openrouter.allowDataCollection` (default false); `ollamaUrls = [ ]` for no Ollama
server (`VOICEDM_OLLAMA_URL=off`). No option for the key, which is kept in the state
directory as above (the module's `StateDirectory` stays private to the service user,
0700, and the file is 0600; the VM test checks both, and that the key survives a
restart). No option for the address either: the VM test sets
`VOICEDM_OPENROUTER_URL` through `environment`. The VM test's OpenRouter imitation
and what it covers are described under Packaging and deployment.

### Facts checked

Checked in phase 1 (December 2026) against OpenRouter's public model list
(`GET https://openrouter.ai/api/v1/models`, no key) and its documentation:

- The list is `{"data": [...]}` (472 models when read). Each model has `id`, `name`
  ("Vendor: Model"), `created` (Unix seconds), `context_length`, `architecture`
  (`input_modalities`, `output_modalities`, `modality`), `pricing` (strings, USD per
  token: `prompt`, `completion`, and others such as `request`, `internal_reasoning`,
  `input_cache_read`, and `overrides` for prices that change above a prompt size),
  `top_provider` (`context_length`, `max_completion_tokens`), `supported_parameters`,
  `endpoints` and `expiration_date`; some have `reasoning` and `alias_target`.
- Not every model can chat: 89 are batch-only (`endpoints` is
  `["/api/v1/batches"]`, ids ending `:batch`). The catalogue keeps a model only when
  `endpoints` includes `/api/v1/chat/completions` and `output_modalities` is exactly
  `["text"]` (364 when read). A first version kept every model whose outputs
  included text (383), and a real run showed 19 that are not for talking: music
  models (`["text", "audio"]`, one of them free, so it sorted first by price), audio
  and picture models (`["image", "text"]`, `["text", "video"]`) and OpenRouter's
  routers (`openrouter/auto` and two more, `["text", "image"]`, which may pick a
  picture model). Saving one of them is refused (404) as for a batch-only model. Ids starting with `~` are aliases that follow the newest
  model of a line (`alias_target` names it); they are kept. 17 such models cost
  nothing (`prompt` and `completion` both `"0"`), 13 of them with ids ending `:free`.
- The `reasoning` object: `mandatory` (always there), `supported_efforts`,
  `default_effort`, `default_enabled`, `supports_max_tokens`, `persistent`. The
  levels seen were `max`, `xhigh`, `high`, `medium`, `low`, `minimal` and `none`, in
  that order. Corrections to the earlier reading: `supported_efforts` is left out,
  not null, for models that reason without levels (108 when read); the
  documentation says null would mean "every level". `default_enabled` exists and is
  false for some models that reason only when asked. Off can be sent as
  `effort: "none"` or as `enabled: false`, and `mandatory` models refuse it.
  `supported_parameters` also names `reasoning` and `reasoning_effort`, but does not
  agree with the `reasoning` object for a few models; the object is what counts.
- Checked in phase 2 with real calls made by the owner with their key (voicedm's
  developers make none): the stream and its two closing chunks, the usage and its
  cost, what each `reasoning` value does and the one refusal, the error answers (401,
  the data policy's 404, other routing 404s, an unknown model's 400), the answer of
  `GET /api/v1/key` and going on with a cut-off reply. These are written into the
  sections above, and the fake OpenRouter in the tests speaks exactly this.
- Checked in phase 4 (December 2026) with voicedm itself, driven through the page
  with a real key and cheap models (a model without reasoning, one with levels that
  can be turned off, one that always reasons, and a few `:free` ones):
  - the stream as written above, on every provider met: a comment line now and then,
    the text in `delta.content`, the reasoning in `delta.reasoning`, then two closing
    chunks with the usage (and its `cost`) in the second. Every stream that ran to
    its end carried the usage; the only ones without it were stopped by voicedm when
    the user spoke;
  - `effort` levels, `effort: "none"` and leaving `reasoning` out do what is written
    in Reasoning levels; a model that always reasons answers with `reasoning` left
    out; `reasoning_tokens` grows with the reasoning words the page counts;
  - the cheapest reasoning for a summary (`effort: "low"` on a model whose lowest
    level is low) gives a summary for well under a tenth of a cent;
  - going on with a cut-off reply (an assistant message at the end) works on every
    provider met, with or without a space at the start of the rest;
  - `GET /api/v1/key` answers with more fields than voicedm reads (`budgets`,
    `effective_budget`, `is_provisioning_key`, `include_byok_in_limit`); the ones it
    reads are unchanged;
  - 401, the data policy's 404 and a `:free` model's 429 (see Errors).
- Still not seen, built from the documentation: 402, 403, an error inside a stream,
  a `GET /api/v1/key` answer other than 200 or 401, a stream stopped by `max_tokens`
  or cut by the provider, and a provider that refuses an assistant message at the end.
  None of them turned up on their own, and the check did not try to force them.

## Storage

SQLite in the service's state directory (`voicedm.db` in `VOICEDM_DATA_DIR`), WAL mode.
Queries run in a worker thread (`asyncio.to_thread`) so they never block the event loop.

```sql
sessions (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,  -- never reused after a delete
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL,
  model         TEXT NOT NULL,
  llm_server    TEXT,            -- name of the LLM server of the model; NULL: find it
  voice         TEXT NOT NULL,
  system_prompt TEXT NOT NULL,
  summary       TEXT NOT NULL DEFAULT '',
  summary_upto  INTEGER,         -- last message id folded into the summary
  expressions   INTEGER NOT NULL DEFAULT 0, -- voice actions such as *laughs* as sounds
  context_size  INTEGER NOT NULL DEFAULT 4096, -- tokens Ollama loads the model with
  keep_alive    INTEGER NOT NULL DEFAULT 7200, -- seconds Ollama keeps it loaded; -1: no limit
  vad_stop_ms   INTEGER NOT NULL DEFAULT 200,  -- silence that ends a piece of speech (VAD)
  stt_engine    TEXT NOT NULL DEFAULT 'whisper', -- speech recogniser: whisper or parakeet
  silence_timeout INTEGER NOT NULL DEFAULT 0, -- seconds of silence the model is told of; 0: off
  reasoning     TEXT NOT NULL DEFAULT 'default', -- Ollama: default, on, off; OpenRouter: a level
  sound_tags    INTEGER NOT NULL DEFAULT 0, -- ask the model for sound tags, clean them
  sound_tag_prompt TEXT,         -- the session's instruction for them; NULL: built-in
  silence_message TEXT,          -- what a silence sends the model; NULL: built-in
  prompt_id     INTEGER REFERENCES prompts(id) ON DELETE SET NULL,
                                 -- saved prompt the text was picked from or saved as
  fast_provider INTEGER NOT NULL DEFAULT 1 -- OpenRouter: ask for the fastest provider
)

messages (
  id          INTEGER PRIMARY KEY,
  session_id  INTEGER NOT NULL REFERENCES sessions(id),
  role        TEXT NOT NULL,     -- 'user' | 'assistant'
  content     TEXT NOT NULL,
  model       TEXT,              -- model that produced an assistant message
  interrupted INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL,
  kind        TEXT               -- 'silence': stood for the user saying nothing; else NULL
)

prompts (                        -- saved system prompts, never pruned
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  name       TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (name <> ''),
  text       TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
)
```

The saved OpenRouter models (`saved_models`) and `app_state` are described under
OpenRouter, Storage. The OpenRouter key is not in the database: it is kept in
`openrouter-key` in the data directory, a file only voicedm's user can read (mode
0600, written to a temporary file and renamed), see OpenRouter, The key.

- Messages are saved when the context aggregators finish a turn (the user aggregator's
  `on_user_turn_message_added`, the assistant aggregator's `on_assistant_turn_stopped`).
  For an interrupted reply, only the text that was actually spoken is stored, marked
  `interrupted`. That is what the assistant aggregator reports: it sits after the output
  transport, which releases each sentence's text once its audio has played, so
  "spoken" means the sentences played to the end. A reply interrupted before its first
  sentence finished is not stored. Hanging up mid-reply counts as an interruption,
  also once the whole reply has been written: with the client gone, the output
  transport has nowhere to play it and lets the rest through at once, as if played, so
  the assistant aggregator keeps no text that comes after the client has left and
  counts the reply as interrupted (`connected` in `WrittenReplyAggregator`). This
  holds for the rest of a reply that went on as well.
- During a call, the live context keeps each reply as the model wrote it, not as it was
  stored (`replies.py`). The output transport hands on the spoken sentences one by one
  and the aggregator joins them with single spaces, which loses the model's line breaks
  and the spacing around quotes. A context that differs from what the model wrote makes
  Ollama read the reply again from the first difference on, on every later turn (a few
  seconds for a long reply on a slow server). So the aggregator matches the spoken text
  against the model's text, ignoring whitespace, and keeps the matching start of the
  model's text: all of it for a reply played to the end, the played sentences for an
  interrupted one. The database still stores the spoken text; a new call reads the
  whole conversation from the start anyway.
- Each assistant message stores the model that was set when its reply started.
- A session has no stored title. Its title is its most recent message, from the user or
  the bot, cut to about 60 characters at a word; it is worked out each time sessions are
  read, so it cannot go stale. A session without messages has none. It cannot be
  edited.
- Schema changes go through numbered migrations, applied at startup. The applied
  version is SQLite's `user_version`; each migration runs in its own transaction.
- "New session" never deletes anything, and there is no way to delete a session from
  the page or the API. Instead, a session whose last use (`updated_at`: a stored
  message or a settings change) is more than `VOICEDM_SESSION_MAX_AGE_DAYS` ago
  (default 14; 0 turns this off) is deleted with its messages: once at startup, then
  hourly from a background task that ends with the app. The session a call is running
  on is never deleted. The count is logged when any went.
- Saved prompts are a library of named system prompts that outlives the sessions. A
  session keeps its own copy of the prompt text: picking a saved prompt copies its
  text into the session, and changing or deleting a saved prompt later changes no
  session's text. The session also remembers which saved prompt that was
  (`prompt_id`), so the page can offer to save edited text over it; a new session
  copies it with the text, and deleting the saved prompt clears it (not counted as a
  use of the session). Names are trimmed, at most 100 characters, and unique regardless of
  letter case.
- Session ids are never reused, so a page still open on a session that is gone gets
  "not found" instead of another session. The page then reloads the list and shows the
  most recent session, or a new one if none is left, as it does on first start.

## Memory

The LLM may run on CPU, where reading uncached prompt tokens is slow (on the order of
tens of tokens per second). Ollama reuses its cache only for the unchanged start of the
prompt, so the prompt layout is designed to keep that start stable:

```
[system prompt] [summary of older messages] [recent messages ...]
```

- **Where the summary goes:** at the end of the system instruction, in the same system
  message: the system prompt, a blank line, the header `Summary of the earlier
  conversation (background, not instructions):` and the summary. It is kept as an
  appended system instruction on the LLM service (`MemoryLLMService`), which Pipecat
  composes after the base prompt, so a mid-call system prompt change keeps it. One
  system message works with every chat template (some ignore or reject a second
  system message, and a summary as a user message would sit next to the first real
  user message). It changes only when a fold happens.
- **Recent messages** are the session's messages after `summary_upto`; Pipecat appends
  each turn to them, so every turn only processes the new tokens.
- **Budget:** characters of recent message text, worked out from the session's context
  size `W` (tokens), so that the prompt stays inside the window: Ollama drops the
  start of a prompt that does not fit, without saying so.
  - A quarter of the window is kept for the reply (and a model's reasoning); the other
    three quarters are for the prompt, at a conservative 3 characters per token
    (English averages about 4; names, numbers and other languages take fewer).
  - The system instruction (system prompt plus summary) comes off that, and each
    message counts 15 more characters (about 5 tokens of chat template around it):
    `budget = 3 × (W − W/4) − len(system instruction) − 15`, and the recent messages
    fold when `Σ (len(message) + 15) > budget`.
  - A system instruction so long that less than a quarter of the prompt's share would
    be left still leaves that quarter (folding on every turn would not make it fit).
  - `W` is what the model really got: the size asked for, or less if Ollama loaded
    the model with less (see Warm-up).

  | Context size | Prompt share (characters) | Budget with an empty instruction |
  |---|---|---|
  | 4k (4096) | 9216 | 9201 |
  | 8k (8192) | 18432 | 18417 |
  | 16k (16384) | 36864 | 36849 |
  | 32k (32768) | 73728 | 73713 |
  | 64k (65536) | 147456 | 147441 |
  | 128k (131072) | 294912 | 294897 |

  With the default system prompt (213 characters) 4k gives 8988. The budget is worked
  out again for each fold, so a context size or system prompt changed mid-call (the
  LLM service reports that when the change reaches it) or a model that got less than
  asked for is checked against at once; a session reopened with a smaller size than
  its history needs is folded right after the call connects. Ollama's real prompt
  token count of each reply is logged, with a warning when it went past the
  prompt's three quarters of the window, which would mean the estimate is off for
  that model or conversation. Measured on a small English chat model, recent text
  came to about 4.3 characters per token including the template, so at 4k a prompt
  just under the budget was about 2050 tokens.
- **Folding:** when the recent messages exceed the budget, the older half is folded
  into the summary in one step: one separate, non-streamed `/api/chat` request (the
  `VOICEDM_SUMMARY_PROMPT` instructions, then the previous summary and the messages
  being folded as a `User:` / `Assistant:` transcript, interrupted replies marked)
  returns the new summary, which is stored with `summary_upto` = the id of the last
  folded message. Then the call switches to the new summary and drops the folded
  messages from its context. That costs one full prompt read and then stays cached
  again. It is not done on every turn: after a fold about half the budget is left.
  Full messages always stay in the database.
- **Which half:** the cut closest to half of the recent text that makes the recent
  window start with a user message; only if there is none may it start with a reply.
  The newest message always stays.
- **Model:** the call's current model summarises, on the call's current server and
  with its context size, so no second model has to be loaded and the loaded one is not
  reloaded. Its thinking comes apart from the summary on the native API; inline
  `<think>` blocks are dropped too, and so is what comes before a lone `</think>`. It
  is asked not to reason when the session's reasoning is off (see Reasoning).
- **When:** a fold is checked after each reply has ended and been saved (between
  turns), when a changed context size or system prompt reaches the LLM service, when
  the model turns out to have less context than asked for, and right after a call
  connects (a session whose stored tail is over budget
  starts with the full tail and is folded in the background). The user never waits on
  it: a turn that starts while the summary is being written uses the old context. The
  switch is made by the LLM service itself, between two requests (a frame queued into
  it), so no request sees the new summary without the shorter context or the other
  way round, a turn being answered keeps its old context, and messages added while
  the summary was written stay. If Ollama serves one request at a time
  (`OLLAMA_NUM_PARALLEL=1`), a turn that starts during a summarisation still queues
  behind it inside Ollama.
- **What the page is told:** the server sends `{"type": "compaction", "state":
  "started"}` when a fold is due and its summary request is about to go out (not when
  folding is only checked), then `{"type": "compaction", "state": "done", "summary":
  ..., "summary_upto": id}` once the new summary is stored, or `{"type": "compaction",
  "state": "failed"}`, and `{"type": "compaction", "state": "switched"}` once the LLM
  service uses the new summary (a refused switch sends nothing). A fold cancelled
  with the call sends nothing more. These explain the slow turns around a fold: a turn
  waits behind the summary request, and the first turn after the switch is slow
  because the start of the prompt changed, so Ollama reads the conversation from the
  start again. The turn that waited is not read again: its prompt is unchanged, and
  Ollama was seen to keep what it had read of it across the summary request.
- **Failures** (Ollama down, timeout after `VOICEDM_SUMMARY_TIMEOUT`, empty summary)
  are logged and change nothing, neither the context nor the database; the fold is
  tried again after the next reply. The call carries on regardless; the page hears
  `failed`.
- Changing the system prompt or model also invalidates the cache. That is expected and
  only costs the next turn.
- A new call starts from the summary and the messages after `summary_upto`
  (`memory.build_context`); after a fold the live context is the same as what a new
  call would start from (apart from whitespace: the call keeps each reply as the
  model wrote it, the database as it was spoken).

`GET /api/sessions/{id}` returns `summary` and `summary_upto`; the page shows the
summary as a collapsed "Earlier conversation summary" block above the history. During
a call the block is replaced in place (kept open if it was) or added when a fold's
`done` message brings a new summary; the folded messages stay listed below it.

The summary prompt is a config value; the budget follows each session's context size.

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Page (static files; the browser re-checks them on every load, so an update shows up at once) |
| `GET` | `/api/models` | Models of each LLM server: `[{"server": name, "kind", "can", "models": [{"name", "size", "parameter_size", "quantization_level", "family", "capabilities", "loaded", "reasoned", "reasoning_choices", "reasoning_default"}], "error": null or reason}]` (`size` in bytes, null when unknown, as are the three texts; `capabilities` a list, empty when unknown; see "Settings and mid-call changes"; OpenRouter's saved models while a key is stored, with more fields: see OpenRouter, Endpoints) |
| `GET` | `/api/voices` | Chatterbox voices |
| `GET` | `/api/sessions` | List sessions |
| `POST` | `/api/sessions` | New session (copies the current settings; body `{"copy_from": id}` optional) |
| `GET` | `/api/sessions/{id}` | Session with settings and messages |
| `GET` | `/api/memory` | Memory in use: `{"servers": [{"server": name, "models": [{"name", "size", "vram", "context", "expires_in"}], "error": null or reason}], "host": {"total", "available", "process"}}` (bytes; see "Memory in use") |
| `POST` | `/api/models/unload` | Unload every model each Ollama server has loaded (its `/api/ps`), also those other programs loaded: `[{"server": name, "unloaded": [...], "error": null or reason}]` |
| `PATCH` | `/api/sessions/{id}` | Change model (with its `llm_server`), `context_size`, `keep_alive`, `vad_stop_ms`, `stt_engine` (from the next call), `silence_timeout`, `reasoning`, `fast_provider`, voice, system prompt, `expressions`, `sound_tags`, `sound_tag_prompt` (at most 2000 characters; null, empty or the built-in text is stored as null, the built-in one), `silence_message` (the same rules) or `prompt_id` (the saved prompt the text belongs to; null for none, and a deleted one is stored as null). Sessions come with `sound_tag_prompt_effective` (the instruction in use) and `sound_tag_prompt_default`, and `silence_message_effective` and `silence_message_default` |
| `GET` | `/api/prompts` | Saved prompts, by name: `[{"id", "name", "text", "created_at", "updated_at"}]` |
| `POST` | `/api/prompts` | Save a prompt: `{"name": ..., "text": ...}`; 201 with the prompt, 409 if the name is taken |
| `PATCH` | `/api/prompts/{id}` | Change a saved prompt's `name` and/or `text`; 409 if the name is taken |
| `DELETE` | `/api/prompts/{id}` | Delete a saved prompt (204) |
| `POST` | `/api/sessions/{id}/messages` | A message typed during a call: `{"text": ...}` goes to the call running on the session as the user's turn (see Typed messages); 204, 409 if no call runs on it, 422 for text that is empty after trimming or over 2000 characters |
| `POST` | `/api/offer` | WebRTC offer/answer for a call on a session (`session_id` in the body) |
| `GET` | `/api/health` | Liveness, plus reachability of Ollama and of each Ollama server, and the speech recognisers offered (`stt_engines`); with `?chatterbox=true` also of Chatterbox (`upstreams.chatterbox`, else null); `llm_servers` (each LLM server's answer by name, `openrouter` only while a key is stored) and `openrouter_key` (whether one is stored) |
| `GET` | `/api/openrouter/key` | Whether a key is stored and its hint; with `?check=true` also whether it works and its credit |
| `PUT` | `/api/openrouter/key` | Store a key pasted into the page, after one check with OpenRouter |
| `DELETE` | `/api/openrouter/key` | Remove the stored key |
| `GET` | `/api/openrouter/catalogue` | OpenRouter's catalogue of chat models that write text alone (no key needed; `?refresh=true` reads it again) |
| `GET` | `/api/openrouter/saved` | The saved OpenRouter models, key or not |
| `PUT` | `/api/openrouter/saved/{id}` | Save an OpenRouter model for the model screen |
| `DELETE` | `/api/openrouter/saved/{id}` | Remove a saved model |

The OpenRouter routes, the fields they add to `/api/models` (`kind`, `can`,
`reasoning_choices`, `reasoning_default`) and to `PATCH` (`fast_provider`, the level
names in `reasoning`, `notice` in the answer), with their exact shapes, are in
OpenRouter, The key and Endpoints.

Only one call runs at a time. A second offer while a call is active gets HTTP 409 with
`{"detail": {"message": ..., "session_id": ...}}`; the slot is claimed atomically and
released however the call ends (including setup failures and offers that fail). An
offer may name the call it `replaces` (the page's own dropped call), which is ended
first. Sessions carry `in_call` while a call runs on them, and `/api/health` reports
`call` (`{"session_id": ...}` or null). `/api/health` also has `upstreams.ollama`,
true while at least one Ollama server answers, and `ollama_servers` with each server's
answer by name (the page warns about the one its session uses). `PATCH` validates its
fields (422 for unknown fields, nulls, an empty model or voice, a `context_size` that
is not one of 4096, 8192, 16384, 32768, 65536 and 131072, a `keep_alive` that is not
one of 300, 1800, 7200, 28800 and -1, a `vad_stop_ms` that is not one of 200, 400,
600, 800 and 1000, a `silence_timeout` that is not one of 0, 15, 30, 60, 120 and 300,
a `reasoning` that is not one of `default`, `on`, `off` and the effort levels, or
that the session's model does not take (see OpenRouter, Endpoints),
an `stt_engine` that the server does not offer, an `llm_server` that is
not configured, and a model or voice that the server or Chatterbox does not list; a
model sent without a server is looked for on all of them, and one sent alone moves the
current model to that server; a service that cannot be asked right now does not block
the change); a PATCH to the session in a call also queues update-settings frames into
that call's pipeline, with the model's server resolved. Upstream failures in
`/api/voices` (502) and the first `POST /api/sessions` (503) carry a plain-words
`detail`; `/api/models` answers 200 even with every server down, with a plain-words
`error` for each server that failed. The saved-prompt routes reject unknown fields,
nulls, an empty name and a text over 20000 characters (the session prompt's limit)
with 422, answer 404 for an unknown id, and refuse a name in use with 409 and
`{"detail": "A saved prompt is already called “…”."}`.

On SIGTERM the server ends a running call (telling the page to call again), waits at
most a few seconds for it, and exits.

## Web UI

Plain HTML, CSS and JavaScript served by the app, with no build step. It talks to
`RTCPeerConnection` and the RTVI data-channel messages directly. If that gets awkward, it
can switch to Pipecat's JS client SDK vendored as ES modules.

- Session list, new session. The session's title (its last message, silences left out) shows in the top
  bar as plain text, "Untitled session" while it has no messages. During a call the
  server sends `{"type": "saved"}` after storing each message, and the page reloads the
  session list and the title from it.
- Model, voice, context size, system prompt, "voice actions as sounds" and "ask the
  model for sound tags" controls for
  the current session, in a Settings panel over the chat (a modal `<dialog>`): a
  button in the top bar opens it (with the model and voice as its summary on wider
  screens), and Done, Escape or a tap beside it closes it. On a phone it is a sheet
  from the bottom; on a wider screen a centred dialog. It is closed when the page
  loads and can be used during a call. Its controls are in six tabs under the
  heading: Prompt (the system prompt and the saved prompts), Model (the model, context
  size, keep-alive, reasoning), Speech (voice, speech recognition, the pause that ends
  what you said; for OpenRouter models "Prefer the fastest provider", see OpenRouter,
  Page), Sounds ("voice actions as sounds", "ask the model for sound tags"
  with its instruction in a text field under it), Silence ("When you say nothing",
  and under it "Said to the model for you", the message a silence sends) and Memory
  (the unload button and the memory in use). They are proper tabs (`tablist`, `tab`, `tabpanel`): left
  and right arrows move between them (round the ends), Home and End go to the first
  and last, and only the selected tab is in the Tab order. Settings opens on the tab
  used last, remembered in `localStorage` (if storage is blocked, only until the page
  is loaded again). The tab row stays in place while a tab's content scrolls, and the
  dialog keeps one height whichever tab is shown (the full sheet on a phone, where the
  tabs share the width), so the row does not move under a finger. On a desktop the six
  names fit the dialog's width. On a phone too narrow for them (390 px is) the row
  scrolls sideways instead (no scroll bar, no smaller text, no second row); an edge
  with more tabs beyond it fades out, so a name cut there reads as one of more. The
  tab shown is scrolled into sight, also when Settings opens on it, with about 32 px
  of the tab beside it still showing (the first and last tab scroll the row to its
  end). The outcome note shows under the tabs. Every control applies at once; the system prompt is
  stored when the field loses focus, its tab is left or the panel closes, if it
  changed, and so are the sound tag instruction and the silence message. Those two
  fields share their code and look: each stays editable while its setting is off (the
  checkbox, or the timer at "Wait for me"), shown dashed and dimmed with a line under
  it saying whether it is the default or the session's own text and whether it is
  used; Reset to default is offered while it is not the default. Text that could not be stored stays in the field, with the reason, and is
  tried again the next time. With several Ollama servers the server comes first in the
  settings summary: `server · model · voice`. The server is shown by its host without
  the port (`gpu.example.lan`), or as host and port for servers that share a host;
  warnings use the full name. With one server the summary has no server label.
- The model, at the top of the Model tab: a row with the session's model (the name,
  with a registry or organisation part in front of it quieter than the rest) and under
  it its server, parameter size, quantisation, size on disk and "loaded" when the
  server holds it now, and a Change button that opens the model screen. A model that
  its server no longer lists says "Not available on" the server (or "in Ollama" with
  one server), and one on a server that cannot be reached says so, both in the warning
  colour, as the notice above the call controls does. While a model picked in the
  screen is being saved, the row shows that one.
- The model screen: a second dialog over Settings, built and closed as the others
  (a centred dialog, a sheet from the bottom on a phone; Cancel, Escape or a tap
  beside it closes it without a change and puts the focus back on Change). It keeps
  one height whatever it lists, and the list scrolls inside it. At the top, a Server
  select: "All servers" and each configured server in the configured order (a server
  that is down reads "(not reachable)"); it opens on the server of the session's model
  and is hidden when only one server is configured. Below it, the list of models of
  the server picked, sorted by name (without the registry part, numbers in number
  order). Each row has the model's name and, smaller, its server (with "All servers"
  only), parameter size, quantisation and size on disk, and marks for "current",
  "loaded" and "reasoning" (the model can think, from its capabilities, or a call
  saw it reason since the server started); what the
  server did not say is left out. The session's model is marked with a check and a
  tint and is scrolled into view when the screen opens. Above the list, a server
  that cannot be reached gives its reason in red, and one without models says so.
  The list is asked for again each time the screen opens ("Checking…" in its heading
  meanwhile); the last list stays shown until the answer comes. The list is a
  `listbox` of `option`s with the session's model selected: Up and Down move, Home
  and End go to the first and last, Page Up and Page Down by ten, and typed letters to
  the next model whose name starts with them; only the option moved to is in the Tab
  order. Enter, Space, a click or a tap choose the model: it is saved at once with the
  same `PATCH` as any setting (so the model left is unloaded, and the note under the
  tabs says "Saved." or why not), and the screen closes with the focus back on Change.
  Rows are at least 44 pixels tall, 52 on a phone. The saved OpenRouter models, the
  screen's foot (the catalogue, the key, "Edit saved") and the catalogue view are
  described in OpenRouter, Page.
- The context size is a select (4k to 128k) under the model, with a hint that larger sizes need
  more memory and are slower and that a change reloads the model; on a wider screen
  the hint sits beside the select. Under it, "Keep the model loaded" (5 minutes, 30
  minutes, 2 hours, 8 hours, no limit) with the note that the model and its cache stay
  in the server's memory for this long after the last reply, and an "Unload all
  models" button with a one-line note on what it does (no confirmation). The button is
  disabled while its request runs; the outcome shows under it in plain words (what was
  unloaded, and from which server when there are several; "Nothing was loaded."; or
  why a server failed, in red), and during a call that the next reply loads the model
  again.
- Memory in use, under the unload button, with a Refresh button: a box per Ollama
  server (labelled "Ollama", or "Ollama on" and the server label when there are
  several), listing each loaded model with the memory it holds, whether it is on the
  graphics card, in RAM or split between them, its context size and how long until it
  is unloaded, and the server's total; "Nothing loaded." or the server's error in red
  otherwise. Then a box for the machine voicedm runs on (RAM free of total, and
  voicedm's own memory), and a note that Ollama does not report its own machine's RAM.
  Sizes are in GB (1024³ bytes, as system monitors show RAM) with one decimal. It is
  read only while the Memory tab is shown: when it is shown (Settings opening on it,
  or a switch to it), on Refresh, every 10 seconds (not while the page is hidden, and
  not after a switch to another tab or closing), and right after "Unload all models"
  and again 2 seconds later, as Ollama can take a moment to let a model go. A new
  reading waits while a press in the panel is held, like the note under the tabs, so
  nothing below moves under a finger.
- Saved prompts, above the system prompt field: a picker that shows the session's
  saved prompt: the one last picked, saved as new or updated for the session (the
  session stores it as `prompt_id`, so it survives closing the panel, a reload, a
  switch of session and a new session copied from it), else one whose text is the
  text in the field, which then stays chosen as the text is edited. "Custom text (not
  saved)" if there is none; "(changed)" once the field differs from its text. Picking
  one copies its text into the session (asking first if the text in the field is not
  saved anywhere). Buttons: Save as new (asks for a name in place; always there),
  Update "name" (there whenever a saved prompt is chosen, usable once the text
  differs), Rename, and Delete (after a confirmation). A change to the saved prompts
  disables these buttons until it is answered, so a double click sends it once.
  Leaving the field for one of these buttons stores the session's prompt, and the
  "Saved." note under the tabs would push the buttons down between press and
  release, losing the click; the note therefore waits until a press in the panel is
  let go.
- Call / Hang up button with state: connecting, warming up, listening, thinking,
  speaking.
- Compaction (see Memory) is added to the state, never shown instead of it, and the
  state dot keeps showing the state: while a fold runs, "Listening (compacting)",
  "Thinking… (compacting)" and "Speaking (compacting)". "Thinking… (re-reading)"
  marks a reply that is slow because the model reads the conversation again: it is
  set for the first reply request (`bot-llm-started`) after `switched`, or the one
  awaited when `switched` arrives if its request has started without text (the switch
  waits for a request under way, so that one came after it). A reply that waited
  through the fold goes back to plain "Thinking…" when the fold ends.
  It ends with the first text of that reply, the end of the request, or any change of
  state. On a phone the addition goes on a second, smaller line. A hang-up, a
  server-side end, a drop and a new call forget a running fold; a reconnected call
  sends `started` again if it folds.
- Live transcript, plus history loaded from the API. The bot's reply shows as the LLM
  generates it (`bot-llm-text`), muted until each sentence is reported spoken
  (`bot-tts-text`); after a call the page reloads the stored messages.
- Reasoning indicator: while the model reasons for a reply, the reply's bubble shows
  "Reasoning…" and then "Reasoning… 42 words", counting up (from the `reasoning`
  server messages, see Reasoning), in place of the dots, pulsing gently (not with
  reduced motion). When the answer's first text comes, or the request ends, it
  settles to "Reasoned 212 words" ("1 word" for one) in small muted type above the
  reply's text, and stays there for the rest of the call. A reply without reasoning,
  or with none that has a word, shows nothing. A reply that goes on after speech
  without words counts on from the count it had: "Reasoning… 52 words" again while the
  rest is reasoned for, then the sum for the whole reply. A request cut off before it
  wrote anything adds nothing, and if the model starts the reply over, only its new
  count stays. An interrupted reply settles to the
  count it had, or goes with its bubble if nothing of it was spoken; a count for a
  reply already finished is dropped, and a new request starts from none. The
  transcript is a polite live region, so the changing count is hidden from screen
  readers; a hidden text says "Reasoning" when it starts and "Reasoned 212 words" when
  it settles. The counts are not kept after the call.
- Speech without words shows no user message. If it cut off a reply that then goes
  on (`{"type": "unheard", "resume": true}`), that reply's bubble opens again, without
  its "interrupted" mark and from the start of the cut sentence, and the rest joins
  it; if the model starts the reply over, the new text replaces the old. Otherwise
  (`"resume": false`) the state goes back to "Listening (not understood)"; the note
  goes with the next change of state.
- The state stays "speaking" while a reply still has unspoken text, and "listening"
  follows "bot stopped speaking" only after a short delay, because Pipecat reports a
  stop between sentences whenever synthesis is slower than playback.
- Mute toggle.
- Type: a button in the call controls, there only during a call (disabled while it
  connects or reconnects), opens a small dialog like Settings (a centred dialog, a
  sheet from the bottom on a phone) with a text field and Send. Enter sends,
  Shift+Enter starts a new line; an empty field cannot be sent; the field takes at
  most 2000 characters. Send is disabled while the message is on its way, so it goes
  once however often it is pressed; the dialog then closes and the field is cleared,
  or, if it was refused, stays open with the text and the reason. The message shows in
  the transcript when the server reports it as the user's words, as speech does. On a
  phone the sheet sits above the on-screen keyboard: the page lifts it by the part of
  the screen the visual viewport says is covered. Hanging up closes it.
- Works on a phone-width screen. Pinch and double-tap zoom are off, as an accidental
  zoom during a call breaks the single-screen layout: the viewport limits zooming,
  `touch-action: pan-x pan-y` on the page covers iOS Safari (which ignores those
  limits), and Safari's `gesturestart` / `gesturechange` events are cancelled.
  Scrolling lists and fields and selecting text still work.
- Notices above the call controls for upstream problems and call errors: the page
  checks `/api/health` on load, every 30 s (10 s while the session's Ollama server is
  down) and when it regains focus, and disables Call while that server is unreachable
  (the check does not ask the voice server: see the voice server under Architecture);
  it warns when the session's model or voice is not installed, when a call
  runs elsewhere (another tab or device), explains a missing or denied microphone, and
  says when the model got less context than the session asks for. A model's error
  in a call (a refused model, a server that is down) stays until the model answers
  again or the next call starts.
- Screen kept on: while the page is visible it holds a screen wake lock
  (`navigator.wakeLock.request("screen")`), call or not, as it is used hands-free.
  The browser drops the lock when the page is hidden, so it is taken again on
  `visibilitychange` (and on a back/forward-cache restore), and released on
  `pagehide`. A refused request (power saving, a browser that wants a tap first) is
  tried once more on the next tap or key press, then not until the page is shown
  again; a lock the system takes away while the page is shown is likewise taken again
  on the next tap. Without the API (not a secure origin, older browser) nothing
  happens and nothing is logged; the first refusal per page load is logged at debug
  level. No setting or control. Support: Chrome 84 (Android too), Firefox 126,
  Safari 16.4; on iOS/iPadOS from a home-screen icon only since 18.4.

The browser's echo cancellation and noise suppression are requested on the mic track,
which is what makes barge-in work on a phone speaker.

### HTTPS and the microphone

The app serves plain HTTP. Browsers only allow microphone access on secure origins, so
for use from another device either:

- put an HTTPS reverse proxy or tunnel in front. The page and the WebRTC offer/answer go
  through it; the audio still flows directly between the browser and the server on the
  local network.
- or mark the LAN origin as secure in the browser for testing (in Chrome:
  `chrome://flags/#unsafely-treat-insecure-origin-as-secure`).

v1 has no authentication, so anything that exposes it beyond a trusted network must add
access control in front of it.

## Configuration

Environment variables, set by the NixOS module:

| Variable | Default | Meaning |
|---|---|---|
| `VOICEDM_HOST` | `0.0.0.0` | Listen address |
| `VOICEDM_PORT` | `8780` | Listen port |
| `VOICEDM_DATA_DIR` | `./data` | SQLite database and model cache |
| `VOICEDM_OLLAMA_URL` | `http://localhost:11434` | Ollama base URL, or several separated by commas; `off` for none (OpenRouter only, once a key is pasted into the page) |
| `VOICEDM_CHATTERBOX_URL` | `http://localhost:8004` | Chatterbox TTS server base URL |
| `VOICEDM_WHISPER_MODEL` | `base.en` | faster-whisper model name, or a directory holding a converted model |
| `VOICEDM_PARAKEET` | `fp32` | Parakeet build to offer (`fp32` or `int8`), or `off` |
| `VOICEDM_DEFAULT_MODEL` | first installed model | Model for new sessions |
| `VOICEDM_DEFAULT_VOICE` | first listed voice | Voice for new sessions |
| `VOICEDM_STUN_URL` | unset | Optional STUN server |
| `VOICEDM_TTS_TIMEOUT` | `120` | Seconds; allows for a TTS cold start |
| `VOICEDM_SUMMARY_PROMPT` | built in | Instructions for writing the summary |
| `VOICEDM_SUMMARY_TIMEOUT` | `300` | Seconds for one summarisation request |
| `VOICEDM_SESSION_MAX_AGE_DAYS` | `14` | Sessions not used for this many days are deleted; `0` keeps them all |
| `VOICEDM_LOG_LEVEL` | `INFO` | Log level; `DEBUG` adds Pipecat's per-frame detail, including conversation text |
| `VOICEDM_OPENROUTER_MODELS` | unset | Model ids to save on the first start, separated by commas (the key itself is pasted into the page) |
| `VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION` | `false` | `true` drops `data_collection: "deny"` (yes/no, on/off and 1/0 work too) |
| `VOICEDM_OPENROUTER_URL` | `https://openrouter.ai/api/v1` | For a stand-in in tests and the VM test only |

The summary settings have no dedicated NixOS module options; set them through the
module's `environment` option. The context size is a setting of each session, not of
the server.

## Repository layout

```
flake.nix                  package, NixOS module, checks, dev shell
nix/package.nix            uv2nix build
nix/module.nix             services.voicedm
nix/vm-test.nix            NixOS VM test
nix/upstream_stub.py       fake Ollama, OpenRouter and Chatterbox for the VM test
pyproject.toml, uv.lock
src/voicedm/
  __main__.py              entry point (uvicorn)
  config.py
  app.py                   FastAPI routes, static files
  bot.py                   Pipecat pipeline per call
  stt.py                   speech to text: shared Whisper, Parakeet loaded on first use
  llm.py                   the call's LLM service, streaming from the session's LLM server
  tts_chatterbox.py
  expressions.py           actions such as *laughs* to Chatterbox sound tags
  sound_tags.py            the instruction asking for sound tags, and their cleaning
  silence.py               the silence timer and the message it sends
  storage.py               SQLite access and migrations
  memory.py                prompt layout, summary folding
  upstream.py              LLM backends (Ollama, and what all have) and Chatterbox: listing, health, warm-up
  openrouter.py            OpenRouter: the backend, its requests and errors, the catalogue, the key file
  replies.py               the reply as the model wrote it, and going on with a cut-off one
  host_memory.py           RAM of the machine and of voicedm, from /proc
  static/                  index.html, app.js, style.css
scripts/call_client.py     headless test call against a running server
tests/
docs/
```

## Packaging and deployment

- **Development:** `uv` for Python dependencies, a flake dev shell with Python, `uv`,
  `ffmpeg` and `ruff`, and `LD_LIBRARY_PATH` set for the binary wheels (libstdc++,
  zlib). `scripts/call_client.py` makes a headless test call (aiortc) against a running
  server: it speaks WAV files, can barge in, and records and logs what comes back.
- **Package** (`nix/package.nix`): built from `uv.lock` with uv2nix (flake inputs
  `pyproject-nix`, `uv2nix`, `pyproject-build-systems`), preferring wheels, so the
  NixOS service uses exactly the pinned dependencies. pyproject.nix patches the
  binary wheels (onnxruntime, ctranslate2, av, aiortc, numpy, ...) with
  `autoPatchelfHook` and the manylinux libraries, so no `LD_LIBRARY_PATH` is needed;
  the only override is `docopt` (an sdist without its setuptools build dependency).
  `ffmpeg` is not needed at runtime (PyAV bundles its own libraries). The closure is
  about 1 GB, mostly the wheels' bundled libraries (OpenCV, which Pipecat depends on,
  ctranslate2, PyAV, onnxruntime, numpy). `nix run .` starts the server. `onnx-asr`
  (Parakeet) is a pure-Python wheel from the lock like the rest, on the onnxruntime
  already there for Silero; no model is in the package or the store.
- **NixOS module** `services.voicedm` (`nix/module.nix`):
  - `enable`, `package`, `host`, `port`, `openFirewall`
  - `ollamaUrls` (a list; the old single `ollamaUrl` still works through
    `mkChangedOptionModule`, with a warning; an empty list is `VOICEDM_OLLAMA_URL=off`,
    no Ollama server, for OpenRouter alone), `chatterboxUrl`, `whisperModel`, `stunUrl`
  - `openrouter.models` (default `[ ]`, as `VOICEDM_OPENROUTER_MODELS`; set only when
    not empty) and `openrouter.allowDataCollection` (default false, as
    `VOICEDM_OPENROUTER_ALLOW_DATA_COLLECTION`). No option for the key: it is pasted
    into the page and kept in `/var/lib/voicedm/openrouter-key` (the state directory,
    0700, of the `DynamicUser`; the file 0600). On disk systemd keeps that state
    directory and all in it owned by `nobody` and maps it to the service's own user
    inside the service, so the key file has the database's owner, and what keeps
    other users out is `/var/lib/private`, which only root may enter. The VM test checks the mode, the owner and that the
    key is still there after a restart. `VOICEDM_OPENROUTER_URL` has no option; the
    VM test sets it through `environment`.
  - `whisperModelPath`: a local CTranslate2 Whisper model directory used instead of
    `whisperModel`, with `HF_HUB_OFFLINE=1`, for hosts without Hugging Face access
    (and the VM test). `VOICEDM_WHISPER_MODEL` takes a model name or such a directory.
  - `parakeet.enable` (default true) and `parakeet.variant` (`fp32` or `int8`), as
    `VOICEDM_PARAKEET`. Parakeet is downloaded by the first call that uses it, into
    the state directory, so the sandbox needs nothing more (the unit can already
    reach the network, and onnxruntime already runs there for Silero).
  - `environment` for extra variables (the summary settings, default model and voice,
    TTS timeout, log level, and the OpenRouter address for a stand-in in tests)
  - systemd service with `DynamicUser`, `StateDirectory=voicedm` (database plus the
    Whisper model under `models/`), `CacheDirectory=voicedm` for any other library
    cache (`HF_HOME`, `XDG_CACHE_HOME`), `Restart=on-failure`, and hardening
    (`systemd-analyze security`: 1.1 "OK"). Two usual options are left off because
    they break the app: `MemoryDenyWriteExecute` (pyOpenSSL's DTLS verify callback is
    a cffi callback that needs write+execute memory) and `ProcSubset=pid`
    (onnxruntime reads `/proc/cpuinfo`). Address families: `AF_INET`, `AF_INET6`,
    `AF_UNIX`, and `AF_NETLINK` for listing the host's addresses for ICE.
  - Firewall: aiortc binds each call's media socket to a kernel-chosen ephemeral UDP
    port and has no setting to pin a range (aioice binds port 0). Rather than patch
    aioice internals, `openFirewall` opens the HTTP port and the Linux default
    ephemeral range, UDP 32768-60999; the option description says so, and how to
    open it on the LAN interface only instead. Without the UDP range a call does not
    connect through the NixOS firewall (checked in the VM test).
- **VM test** (`checks.<system>.vm-test`, `nix/vm-test.nix`): a server with the
  module, its firewall on and `openFirewall`, fake Ollama and Chatterbox
  (`nix/upstream_stub.py`; two Ollama servers with a model each, which refuse any
  other model and any chat or warm-up request without a context size or `keep_alive`,
  refuse `think: true` as for a model not listed as able to reason and reason first
  in a streamed chat without `think`, as one whose template reasons by default,
  unload their model for a generate request with `keep_alive` 0, the second of
  which loads its model with at most 8192 tokens, and a third configured one that is
  down), and a pinned `faster-whisper-tiny.en` model (about 75 MB,
  fetched as fixed-output derivations); a client machine checks `/api/health`, the
  model and voice lists, creating and reading a session, moving it to the second
  server's model with a 16k context size (and a refused size), the page, and makes one
  WebRTC call with `scripts/call_client.py` (a question synthesised with espeak-ng),
  which must be transcribed, answered (by the second server, streamed from its native
  chat API) and stored; every request to that server must carry `num_ctx=16384` and
  the session's `keep_alive` (8 hours, picked before the call), and the server must
  log that the model got only 8192. The call runs with reasoning on: the first reply's
  request must be refused for `think: true` and sent again without it, and no later
  request may ask again; the call client must get the counts of reasoned words (the
  first at once, the full count before the answer) and never the reasoning. Moving the session off the first server's model
  must unload it there, a refused keep-alive time is checked, `/api/memory` after
  the call must list the second server's model with its size, 8192 tokens and about
  8 hours left, the third server as unreachable, and the machine's total RAM and the
  service's own memory as `/proc` shows them from outside the sandbox, and "unload
  all" must then report the second server's model unloaded, its `/api/ps` empty, and
  the third server as unreachable.

  OpenRouter, against a fake one in the same stub (`openrouter`, under `/api/v1`)
  that speaks the real wire format (the model list with a model that does not reason,
  one with levels that can be turned off, one that must reason, a free one that no
  provider serves under the data policy and a batch-only one; `/key`; streamed chat
  with a comment line, reasoning in `delta.reasoning`, the two closing chunks with the
  usage and its cost in the second, and `[DONE]`; the 401s, the data policy's 404, the
  mandatory reasoning's 400, an unknown model's 400), and which logs each request with
  whether it had the key, never the key. The module starts with
  `openrouter.models` set, so the configured model is saved (by id) on the first
  start; nothing reaches OpenRouter while no one asks (start, health, model list).
  A key OpenRouter refuses (422) and one with a space (422) are not stored; the good
  one is (with the credit and expiry of the check), in a file 0600 with the
  database's owner, under `/var/lib/private` (0700, root). The catalogue leaves out the batch-only
  model; a model is saved (and the batch-only one refused), and `/api/models` lists
  the `openrouter` server. A second call, of typed messages, starts on the model
  with levels, moves mid-call to the first Ollama server's model and then to the
  model that does not reason: each reply is stored with its model, the client gets
  the reasoning count (never the text) and a `usage` message with the cost for each
  OpenRouter reply only, and each request to OpenRouter carries the key,
  `provider: {"data_collection": "deny", "sort": "latency"}` and no `reasoning`
  (Model default). Removing the key takes the `openrouter` server away and refuses a
  move to its models (422); a key stored again is still stored after a restart, the
  file still 0600, and the key is in no unit's journal and in no other file of the
  state directory (the database included).

  Other checks: the package, `pytest` and `ruff` from the locked environment,
  `module-ollama-url`, which evaluates a configuration that sets the old `ollamaUrl`,
  `module-parakeet`, and `module-openrouter`, which checks the environment the
  OpenRouter options and an empty `ollamaUrls` make.
- **Wiring:** the NixOS configuration that hosts the app adds this flake as an input,
  imports `nixosModules.default`, enables the service and sets the upstream URLs.
  The repository is public, so the input is `github:mantas6/voicedm`.

The app host can be CPU-only. Speech-to-text is the only model that runs in the voicedm
process. If faster-whisper is too slow on the target CPU, use a smaller model or move the
service to a faster host; only the URLs change.

## Milestones

1. **Scaffold.** `pyproject.toml`, `uv.lock`, flake dev shell, `ruff`, `pytest`, an empty
   FastAPI app with `/api/health`.
2. **Voice loop.** Pipeline with SmallWebRTC, Silero, faster-whisper, Ollama (model from
   config), the Chatterbox TTS service and warm-up. A bare page with Call / Hang up.
   *Done when:* a spoken question gets a spoken answer that starts before the reply is
   fully generated, and talking over the bot stops it.
3. **Sessions and settings.** SQLite storage, sessions API, model/voice/system-prompt
   controls, live transcript and history in the UI, mid-call setting changes.
4. **Memory.** Summary folding with the cache-friendly prompt layout, a budget that
   follows the session's context size.
5. **Hardening.** Error states in the UI (Ollama or TTS down, cold start), the
   one-call-at-a-time limit, per-turn latency logging, reconnect after a dropped call.
6. **Nix.** Package, NixOS module, a NixOS VM test that starts the service and checks
   `/api/health`.
7. **Deploy.** Wire it into the hosting NixOS configuration and test on a real phone.

## Testing

- **Unit:** storage and migrations, memory folding (budget edges, interrupted messages),
  the Chatterbox service (WAV parsing, errors, timeouts) against a fake HTTP server, the
  API routes with fake upstreams.
- **OpenRouter:** `tests/fakes.py` has a fake OpenRouter (an httpx transport, so
  nothing leaves the process) that speaks the format of real answers: the stream with its two closing
  chunks and the usage, reasoning chunks, the errors as OpenRouter writes them (401,
  the data policy's 404, an unknown model's 400, the refusal to turn reasoning off for
  a model that must reason), the catalogue from `tests/openrouter_models.json`, and
  `GET /key`. Tests store the key through `PUT /api/openrouter/key`, as the page does
  (the test of the background writes the key file before voicedm starts).
  `test_openrouter.py` covers the backend, the key file, the errors and the reasoning
  levels; `test_openrouter_api.py` the endpoints (with a test that the key never shows
  in an answer or a log, and one for the file's mode); `test_openrouter_call.py` calls
  on OpenRouter models through the pipeline; `test_openrouter_background.py` that
  nothing reaches OpenRouter while no call runs and no person asks.
- **Pipeline:** a Pipecat pipeline test with fake STT/LLM/TTS services to check turn
  persistence and interruption handling, by speech and by typed messages, and speech
  without words (asks nothing, lets a cut-off reply go on, waits for late words).
- **End to end (manual, recorded in the PR):** a call from a desktop browser and from a
  phone; time from end of speech to first audio, from the metrics log; barge-in;
  changing voice and model mid-call; a cold start of both upstreams.

## Risks

| Risk | Mitigation |
|---|---|
| CPU-only LLM is too slow for natural conversation | Model screen to try smaller or more quantised models; keep the prompt prefix cached; speak sentence by sentence. |
| faster-whisper too slow on a small CPU | Smaller model, or run the service on a faster host. |
| TTS server cold start (container stopped when idle) | Warm-up on call connect, long TTS timeout, "warming up" state in the UI. |
| Packaging binary Python wheels with Nix | uv2nix fix-ups; fallback to `uv sync` at service start. |
| Browser microphone needs HTTPS | HTTPS proxy or tunnel in front, or a browser flag for testing. |
| Echo from the phone speaker triggers barge-in | Browser echo cancellation; tune the VAD threshold and minimum speech length. |
