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
   ├─ Chatterbox TTS server (HTTP, one or more servers) ─ speech, per sentence
   └─ SQLite ─ sessions, messages, summaries, saved prompts
```

External services, all reached over HTTP and configured by URL:

| Service | API used | Notes |
|---|---|---|
| Ollama | `/api/chat` (streamed replies, and summaries), `/api/generate` (warm-up, unload), `/api/ps` (context size loaded, models to unload, which models are loaded), `/api/tags` (the models and their details) | Native API only: the OpenAI-compatible one ignores the context size. One or more servers (see Several Ollama servers). May run on CPU only; prompt prefix caching matters a lot (see Memory). |
| Chatterbox TTS Server | `/v1/audio/speech`, `/v1/audio/voices` | OpenAI-style endpoint, but returns `wav`/`mp3`/`opus`, not raw PCM. May stop when idle, so the first request can take tens of seconds. One or more servers (see Several Chatterbox servers). |

The voice server may be started on demand and stopped after a while without
connections (by a socket proxy in front of it), to free its memory. So voicedm leaves
it alone outside calls: every request to it asks it to close the connection once it
has answered (`Connection: close`), so no kept-alive connection stays open between
requests or after a call; and nothing asks it anything by itself. The health check
the page polls does not ask it (only `/api/health?chatterbox=true` does), and the page
asks for its voices only when Settings is opened, and then only the session's own voice
server when several are configured. What still reaches it outside a
call comes from a person: opening Settings, picking a voice (which is checked) or a
voice server (whose voices are then listed), and
the first session when no default voice is configured. Ollama unloads models on its
own timer whatever the connections, so its requests keep the usual kept-alive
connections.

Speech-to-text runs inside the voicedm process.

### Pipeline (Pipecat)

```
transport.input()  (RNNoise on the incoming audio, if the session asks for it)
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
  session's speech pause (see Speech pause); its confidence, least loudness and start
  time come from the session's detection level, "normal" being Pipecat's defaults
  (see Speech detection).
- **STT:** Pipecat `WhisperSTTService` (faster-whisper), English-only model, CPU, `int8`.
  The default model is `base.en`; `small.en` is configurable if the CPU keeps up. The
  model is loaded once at startup. A session can pick Parakeet instead (see Speech
  recognition).
- **LLM:** a small Pipecat LLM service of our own (`ollama_llm.py`) that streams from
  the native `/api/chat` endpoint of the session's Ollama server, over the app's shared
  `httpx` client. Pipecat's `OLLamaLLMService` uses the OpenAI-compatible endpoint,
  which ignores a context size. Ollama keeps one loaded copy of a model with one
  context size and reloads it (seconds to minutes) for a request that asks for another
  or for none, so every request of a call (turns, warm-up, summaries) sends the
  session's context size as `options.num_ctx` (for Max, the number it came to when
  the call resolved it; see Max context size). Each of them also sends the session's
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
  then rather than on the next turn. Moving the call to another Chatterbox server
  warms that server the same way (with only `chatterbox`), so one that is stopped
  starts at once and one that cannot be reached is named straight away.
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

### Taking over a call

One call runs at a time (see HTTP API). When a call runs in another tab or on another
device and the person presses Call, the page asks first, in a small dialog like the
others (a sheet from the bottom on a phone), naming the session that call is on: end
that call and start one here, or cancel. The page knows of the other call from the
health check, which can be out of date, so the server decides: an offer refused with
409 asks the same question (the microphone is let go while the person decides), and
a take-over that finds the call already ended by itself is an ordinary call.
Cancelling leaves everything as it was: no error, no microphone, the other call
running.

On confirmation the offer says `take_over: true`; without it a call elsewhere still
gets 409. The server then, whether the new call is on the same session or another:

- gives the slot to the new call at once (`CallSlot.hand_over`), so that no other
  offer gets in while the old call ends;
- ends the old call as a call is ended cleanly (`ActiveCall.end`): its page gets
  `call-ended` with reason `taken-over`, `retry: false` and the message "This call
  was ended because a call was started in another tab or on another device.", then
  the pipeline stops; a reply being spoken is kept as far as it was heard, as on a
  hang-up. A call that has not ended `END_TIMEOUT` (5 s) after being asked is
  cancelled;
- only then sets up the new call, which so reads a history with the old call's last
  turn in it.

The races:

- **Two take-overs at once** go one at a time (`CallSlot.turnover`, held while the
  old call ends), and the last one wins: the earlier one's call, still being set up,
  is ended in turn.
- **A take-over while the old call is being set up:** a call whose offer is still
  being answered never starts; its offer gets 409 with `taken_over: true` and the
  message above. A call whose pipeline is being built cannot say why yet and is
  cancelled; its page, finding the connection gone, tries to reconnect and is
  refused the same way (the server remembers the ids of the last 16 calls taken
  over).
- **The old call has ended by itself** by the time the take-over comes: nothing to
  end.
- **The old call does not end:** after `END_TIMEOUT` it is cancelled, which ends it.
  One that ignores even that keeps the slot until it does end, and the take-over gets
  503 "The call on “…” did not end. Try again in a moment.": two calls never run at
  once.

The page whose call was taken over shows that message as a notice (not an error) and
does not call again, whether it learns of it from `call-ended`, from the answer to
its own offer or from a reconnect.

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

### Photos

A photo taken during a call, with the camera in the page (below), is sent to the
server (`POST /api/sessions/{id}/photos`, `photos.py`) and becomes the user's turn as
a description of it. The model the user talks to usually cannot
see, so the photo goes, alone, to a model that can: the **photo model**, a setting of
the app (not of a session: it suits every session) on one of the Ollama servers.
Only a model whose capabilities have `vision` can be chosen (from `/api/tags`, or
`/api/show` for an Ollama that does not list them there). The request is one-off and
not streamed: the photo prompt and the picture (base64, in the message's `images`)
and nothing of the conversation, with `think` as the photo model's Reasoning setting
says (below; by default `false`), at most 600 tokens of reply (`num_predict`) and 180 s
to answer. The description, without any reasoning written into it, on one line and
with round brackets for square ones, then goes into the call the way a typed message
does (`UserTextInput`, see Typed messages, with the same rules for a bot that is
speaking, a user who is speaking, and no call: 409), wrapped in a wording so the chat
model knows it is not the user's words. The built-in one:

```
[The user sent a photo. Another model looked at it and described it; this description is not the user's words: {description}]
```

The user message that holds it is stored with `kind` `'photo'` (`TurnRecorder.expect`
names the text on its way; a photo sent while the user speaks joins their turn, and
that message is a photo). It is in the context, the summary and the folds as any user
message; a title made from it reads "Photo: <description>". While a photo is being
described, the silence timer waits (the user is waiting for it, not silent).

- **The wording is the owner's**, with Reset, as the photo prompt: one text for a
  photo sent and one for a photo taken by itself in continuous mode (see Continuous
  photos), each with `{description}` where the description goes, exactly once (422
  with the reason otherwise; other braces, brackets and lines are the owner's text, and
  go to the model as written). A change applies from the next photo. One text with a
  placeholder rather than a text before and one after: it reads as what the bot gets,
  and the description can go anywhere in it.
- **A message is stored in the built-in wording, whatever wording the model got.**
  `content` holds each photo as the built-in wording would have it, and `context_text`
  the text the model got (in the owner's wording). So the page, the titles and a
  summary written in a request of its own find the description by the built-in intros
  (`photos._WRAPPED`, `PHOTO_INTRO` in the page) for every photo, those sent before the
  wording was a setting included; the description itself is on one line with no square
  brackets, so the owner's brackets or lines cannot be mistaken for its end. And a
  later call starts from `context_text`, byte for byte what the model got, whatever the
  wording is by then (see Memory). During a call the server tells the page,
  before the text comes through the pipeline, how it is shown (`shown-as`), so the
  live transcript shows the same photo item as a stored message.

- **The photo prompt** is the owner's, with a built-in default (it asks for the main
  subject, the setting, people, colours, any writing word for word, plain sentences
  under 120 words) and Reset to go back to it; stored as null while it is the default,
  as the silence message is.
- **Limits:** a JPEG or PNG (told by its first bytes, whatever the request says), at
  most 10 MB: 415 or 413 with the reason otherwise. The page sends the camera's frame
  scaled to 1568 pixels on its long side as a JPEG at quality 0.85, which is enough for
  small writing and keeps it to a few hundred kilobytes.
- **Errors** are said in plain words on the page and the call goes on: the photo
  model's server cannot be reached or did not answer in time, the model is gone, or it
  "cannot see pictures" (Ollama's refusal of a model without `vision`): 502. With no
  photo model chosen: 409, and the page says so and leads to the setting.
- **Privacy:** the picture is held in memory for the one request, never stored, never
  logged (not even at debug level: the log has its size in KB and the time taken) and
  never put into the conversation; only the description is kept. The page keeps a
  preview of the last 20 photos for as long as it is open (see Continuous photos).

**What each choice costs on the model server.** Ollama keeps a model loaded with one
context size and its cache of what it has read last.

- **Another Ollama server than the chat model's:** nothing for the chat model. The
  photo model is loaded there with an 8192-token context (a picture takes a few
  hundred to a few thousand tokens by model) and kept loaded for the photo model's own
  time (below).
- **The same server, another model:** both must fit in its memory. If they do, the
  chat model is not touched. If not, loading the photo model pushes the chat model
  out, and the next reply waits for it to load again and to read the whole
  conversation again. The photo model's time then also bounds how long it takes the
  chat model's room (Ollama would unload it sooner, but only once the chat model is
  asked for, and that reply waits).
- **The chat model itself:** no second model, no reload: the request keeps the
  session's own context size and keep-alive time, as a summary does. On a server that
  keeps one cache per model it replaces the model's cache of the conversation with the
  photo, so the next reply reads the whole conversation again. An Ollama that answers
  several requests at once keeps a cache for each, and there the conversation stays
  read: on the test server, a conversation of about 3800 tokens took 0.3 s for its
  next reply right after a photo, and 21 s read afresh.

**How long the photo model stays loaded** after a description is a setting with it
(`keep_alive` in `photo_settings`): unloaded right after the description (Ollama's
`keep_alive` 0), 5 minutes (the default), 30 minutes, 2 hours, 8 hours or no limit,
the session's choices and "right after". A longer time makes the next photo faster
(no load) and holds the server's memory longer. It applies to a photo model other than
the call's own model on its server; that one keeps the session's own time, and the
Photos section of Settings says so for the session shown. Checked on the real server: after a photo
with 30 minutes, `/api/ps` gave the model 1797 s left; with "right after", it was no
longer loaded a moment after the description.

**Whether the photo model reasons** before it describes is a setting with it
(`reasoning` in `photo_settings`), in the words and choices of the chat model's
Reasoning: Off (the default, as before the setting: `think: false`), On (`think:
true`) or Model default (no `think`, so the model does as it does by default). A server
that refuses the option, such as for On with a model that cannot reason, is asked once
more without it instead of failing the photo. The reasoning comes apart from the
description (`message.thinking`) and is dropped, as is any written into the text, so
only the description reaches the call. Ollama counts the reasoning in `num_predict`:
with 600 tokens, a small model that sees and reasons (about 6 GB) spent 450 to 550 of
them reasoning, and its description of a bar chart was cut off after 14 words. So a
request that may be reasoned (On, or Model default, which for that model reasons too)
gets 2048 tokens and 300 s instead; there it took 40 to 45 s instead of about 15 s
with Off, and wrote 60 to 65 words. A description that comes back empty after
reasoning says that the model may have spent its whole answer reasoning and that Off
is the setting to change.

The Photos section says which of these applies to the session shown. Measured on a server
without a graphics card, with a small model that can see (about 6 GB): a description
took 18 to 27 s with the model loaded (about 375 tokens of prompt read in 12 s, 70 to
90 words written), 35 s with loading it; it named the shapes, colours, the writing on
a sign word for word and a bar chart's title and values, though once it called a bar
the shortest that was not. That model loaded beside a 4 GB chat model on the same
server did not push it out there. With the photo model as the chat model, the reply
after a photo read all 508 tokens of the conversation again (7 s) instead of only the
new turn.

### The camera

The Photo button opens a camera view in the page (`camera-dialog`): the live picture
from the device's camera (the one facing away first, `facingMode: "environment"`), a
shutter, a switch between cameras when there are several (on a phone the other way
round, elsewhere the next one), zoom (below), and Cancel; it fills the screen on a phone, with the
controls beside the picture when the phone is held sideways, and the camera facing
the person is shown as a mirror (the photo is not). One press on the shutter takes the
frame, closes the view and sends the photo: there is no confirm-or-retake step, as
the app is used hands-free and in a hurry, the transcript shows the photo while it is
looked at, and the next photo is one more press away. The first press on Photo asks
the browser for the camera; nothing asks before. No camera, a refused permission, a
camera in use by another app, or a page that is not secure (HTTPS or localhost) is
said in the view in plain words, and the call goes on.

The camera is on only while the view is open and the page is in sight: its tracks
stop on Cancel (or Escape), on the shutter, on hang-up and on `pagehide`, and while
the page is hidden (it opens again when the page is back with the view still open),
so the system's camera light goes off. A camera that opens after the view was closed
is let go at once.

**The call is not touched.** The camera is asked for in a request of its own, for
video alone (`audio: false`); the call's microphone track and its peer connection are
left as they are. What a second capture does on phones:

- Safari on iOS: a later `getUserMedia` that asks for a kind of media already
  captured mutes the earlier track for good ([WebKit bug
  179363](https://bugs.webkit.org/show_bug.cgi?id=179363), "expected behavior" in
  2018; [webrtcHacks' Safari guide](https://webrtchacks.com/guide-to-safari-webrtc/),
  section 3.4). Since [WebKit r291034](https://bugs.webkit.org/show_bug.cgi?id=237359)
  (2022) a new capture of the same camera runs beside the old one, and one of another
  camera stops the old one, as iOS cannot capture two cameras at once (bug 179363,
  comment 30). A recent test on Safari 26 found the same ([Samvyo, 2026](https://www.samvyo.com/blog/video-sdk-on-ios-safari-why-the-camera-goes-black-without-an-error)),
  and that iOS mutes the camera while the page is hidden. So the page never asks for
  audio again while the call has the microphone, asks for video alone, and lets the
  old camera go before it opens another.
- Safari on iOS 15 played a call's sound through the earpiece, or more quietly, once
  capture started, until the camera was stopped ([WebKit bug
  230902](https://bugs.webkit.org/show_bug.cgi?id=230902), fixed in part in 15.2 and
  15.4); later comments there find it gone. The camera's short life here keeps any such
  change short; it needs checking on a phone.
- Chrome on Android: no report was found of a video capture ending or muting a running
  microphone capture; Chrome ends a microphone track that delivers no audio for a while
  ([discuss-webrtc](https://groups.google.com/g/discuss-webrtc/c/uXgDFvSCi8s)), which
  the next point covers too.

Should a browser end the call's microphone track while the camera is open, or leave
it muted two seconds after the camera closed (with the page in sight), the page asks
for a new microphone as the call did and puts it in the call with
`RTCRtpSender.replaceTrack`, keeping the mute button's state, without connecting
again (`watchMic`, `recoverMic`); if that fails, a notice says so. A call's sound
paused when the camera started is played again.

**Switching cameras.** The switch, shown when the browser lists more than one camera,
says where it goes, for a screen reader and as its tooltip: "Switch to the front
camera" or "to the back camera" on a phone, whose cameras say which way they face, and
"Switch to the next camera (this is 2 of 3)" elsewhere, going round the list. A phone
with several back cameras (wide, main, tele) lists each as a camera, but they all face
away: the switch goes between the front camera and the one the browser gives for
`facingMode: "environment"` (on phones usually the main one), and does not step
through the back cameras. Zooming is the way closer: with the camera's own zoom
(below), a phone that joins its back cameras into one may move to the tele lens by
itself. Not checked on a phone.

**Zoom.** Where the camera track offers `zoom` (`getCapabilities()`, for a camera that can zoom in
a browser that gives the page its zoom), the view zooms the camera itself with
`applyConstraints({advanced: [{zoom}]})`, within the range and steps it gives, one
change at a time (a pinch asks for many: only the last waiting one is made). The
photo is then the whole frame. Where it does not (desktop cameras, and browsers that
do not offer it), the zoom is digital: the picture is scaled up about its middle, and
the photo is cut to the part the view shows, worked out from the view's size and the
frame's (`shownPart`: the view fits the whole frame in, so in a view taller than the
frame a little zoom cuts only the sides, as on the screen), and only then scaled to
1568 pixels on its longest side. A digital zoom goes up to 4×, and only as far as the
cut keeps at least 480 pixels on its longest side (2.6× for a camera that gives
1280 pixels), so the model is not sent a blur. The picture kept for the transcript's
photo dialog is the one sent, so it is the zoomed one. The controls, over the bottom
of the picture: − and + (to the next half step), a slider between them that the
arrow keys, Home and End move, and how far it is zoomed, as "2×" (the slider tells a
screen reader the same, `aria-valuetext`); two fingers on the picture zoom it too
(`touch-action: none` there, so the page itself does not zoom). Zoom starts at 1× with
each camera: when the view opens and when the camera is switched. Checked in headless
Chromium with a 1280 by 960 fake camera: at 2× the photo sent and kept was the
640 by 480 middle of the frame at 1280 pixels wide, and 640 by 960 (the sides cut) at
390 pixels wide, as the view showed; the model then described the sign as a close-up.
The camera's own zoom was checked against a track made to offer it (no fake camera
does): the slider took its range and steps and the photo was the whole frame.

### Continuous photos

A switch in the camera view, Continuous, makes the page take a photo by itself each
time the bot has finished a reply, with the view staying open, so the conversation
goes photo, description, reply, next photo. It starts off each time the view opens:
a mode that sends pictures by itself is one to choose each time, not to find on.

- **When.** "Finished" is the page's own signal that the bot went quiet: the moment
  the status goes back to Listening after a reply has been spoken to its end
  (`scheduleListening`), or a turn that ended without one (speech without words that
  cut off a reply with nothing to go on). A reply that ended while a photo was being
  described (one to what the person said meanwhile) is not followed by a photo: the
  reply to the photo is. So there is never a second photo while one is described, nor
  one taken over the bot's reply. The first photo is taken when the switch goes on,
  unless the bot is answering; then after that reply. The shutter still works: it
  takes the photo now (when none is being described) in place of the next one, and the
  one after comes after the reply to it.
- **Speech goes on as in any call.** The person can talk over the bot and can speak
  while a photo is described; their words and the description reach the chat in the
  order they arrive, as two typed or spoken messages do. A reply to speech starts the
  next photo when it ends, as any reply does.
- **What the chat model is told.** Told each time that "the user sent a photo", a
  small model described the same sign again every turn ("The picture is of a yellow
  sign on a gray post that says the bridge is closed…"). A photo taken by itself is
  wrapped instead as what the camera shows now, taken after the bot's last reply and
  maybe the same as before, with "say what is new or changed, briefly; if nothing is,
  say so in a few words or go on with the conversation" (`photos.CAMERA_INTRO`, sent
  with `?continuous=true`); the model then said "Still the same sign.", and "Now
  there is a bar chart showing apples sold." when the view changed. The first photo of
  a run, and one taken with the shutter, go as photos the user sent: before them there
  is nothing to compare. Both wordings are the owner's to change (see Photos above);
  the same description in the same wording is the same bytes, and a stored message
  keeps the text the model got.
- **Silence.** A remark after a silence is a reply too, and is followed by a photo:
  the person asked for a photo after each reply, and is often quiet because the camera
  is doing the showing. It rarely comes up: the silence timer waits while a photo is
  being described, and the next photo starts within a second of each reply.
- **Mute.** Photos go on while the microphone is muted, by the headset or on the
  page: mute is about what the microphone hears, and someone who mutes while the camera
  shows the way (in a noisy street, say) would not expect the pictures to stop.
- **Pauses.** It waits while the call reconnects, while the page is out of sight (the
  camera is off then, and opens again when the page is back), and while another dialog
  covers the view, and takes the photo that came due once that is over. The page keeps
  the screen on whenever it is in sight, call or not (see the wake lock), so nothing
  more is asked for while the mode is on.
- **Stops.** When the switch goes off, the view closes, the call ends (hanging up, or
  a take-over from another tab or device, which closes the view), when a photo is not
  described, and when the bot could not answer: the view then says "Continuous photos
  stopped:" and why, and the failed photo keeps its reason in the transcript. It is
  not tried again against a server that failed.
- **What the view shows.** A red dot and what it is doing now over the top of the
  picture: "Continuous · Taking a photo…", "Looking at the photo…", "Next photo after
  the reply", or what it waits for. The switch names that line as its description for
  a screen reader; the line itself is not read out at each change, as the transcript
  already says each photo and reply.
- **Memory.** Each photo becomes a compact item in the transcript, as any photo. The
  page keeps the pictures of the last 20 (`KEPT_PICTURES`, a few megabytes); an older
  one is let go (`URL.revokeObjectURL`), its item shows the camera sign, and its dialog
  the description with the line that says so.

Measured in headless Chromium with a fake camera (a sign, then shapes, then a chart)
and a fake microphone asking "What colour is it?" every 90 s, the small model on the
test server (without a graphics card) for both chat and photos, reasoning off, and the
stub voice server: 22 photos in 3.5 minutes, 9.2 s a round (6 to 14 s), of which about
5 s describing the photo and 1.5 to 2.5 s for the reply, before it is spoken (a real
voice speaks for longer than the stub). Never more than one photo at once; the
question, asked while a photo was being described, was answered between photos. With
the same model for chat and photos, the conversation was not read again each round:
that Ollama answers several requests at once and keeps a cache for each, so each reply
read about 1 s of prompt whatever the length of the conversation (up to about 2400
tokens). Read afresh, the same conversation at about 3800 tokens took 21 s; on a
server that keeps one cache per model every round would pay that, growing with the
conversation, so there a photo model other than the chat model is the better choice.

### Settings and mid-call changes

Each session stores its own model, context size, keep-alive time, speech pause and
detection level, voice and the Chatterbox server it is on,
system prompt, silence timer with the message it sends, whether actions are voiced as
sounds and whether the model is asked for sound tags, with the instruction for them
(below). The UI can
change them at any time:

- Between calls, the new values apply to the next call.
- During a call, the server pushes Pipecat update-settings frames (LLM model, system
  instruction, context size and keep-alive time, TTS voice) into the running
  pipeline (the TTS update carries the Chatterbox server with the voice, see Several
  Chatterbox servers), and a `VADParamsUpdateFrame` for the speech pause and detection level
  (both in one, see Speech detection). These take
  effect from the next turn. (The system prompt is the LLM service's `system_instruction` setting, not a
  message in the context: Pipecat deprecates system messages in `LLMContext`.)
  Voicing actions as sounds switches from the next sentence, and the silence timer
  at once; a new silence message is sent the next time the timer fires. A change to asking for sound tags, or to its instruction, goes to the LLM
  service as a new system instruction from the next turn (the TTS service cleans tags
  from the next sentence).
  The speech recogniser is the exception: it applies from the next call. Noise
  suppression switches at once (a `FilterEnableFrame`, see Noise suppression).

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
model is on, its context size, its keep-alive time, its speech pause and detection
level and its silence
timer and message. The very first session gets a context size of 4096, a keep-alive time of 2 hours,
a speech pause of 0.2 s, the "normal" detection level, no silence timer and `VOICEDM_DEFAULT_MODEL` (on the first server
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
That replaces all VAD values, so the frame carries the session's detection level too,
built by the same function as at call start. `set_params` also resets the analyzer's
speech state: a change that arrives while the user is mid-phrase may end that piece
early if it lands in a short pause; from the next phrase on, the new pause holds.

### Speech detection

How easily the VAD takes a sound for the user's speech is a session setting too
(`vad_level`), stored, copied and changed mid-call like the pause, in the same
`VADParamsUpdateFrame` (the call keeps both settings and sends both when one changes,
so a change of one never resets the other). Each level is Silero's `confidence`,
the least loudness (`min_volume`: Pipecat's BS.1770 loudness over 0.4 s, 0 for
−110 LUFS to 1 for −10 LUFS, smoothed) and `start_secs`:

| Level | Page | confidence | min_volume | start_secs |
|---|---|---|---|---|
| `normal` (default; Pipecat's values, so also every session from before) | Every voice it hears | 0.7 | 0.6 (−50 LUFS) | 0.2 |
| `lower` | Not voices far away | 0.8 | 0.65 (−45 LUFS) | 0.2 |
| `lowest` | Only a voice close by | 0.85 | 0.7 (−40 LUFS) | 0.2 |

The levels were chosen by measurement, through the same offline path as for Noise
suppression (Silero with the VAD controller's rules, the recogniser's buffer), with
the person's speech at −26 LUFS (a close microphone, after the browser's processing)
and other voices made distant by a room's reverb and a drop of 15 to 25 dB.

- Nothing but voices starts a turn, at any level: the generated wind, engine, garden
  tool, hammer blows, birds, a dog, coughs and knocks never got Silero above 0.52.
  So the levels are about other people.
- Other voices alone, 10 utterances each (filter off), how many reached the
  recogniser and became words for the model (Parakeet / Whisper), and how often a
  crowd or an announcement started a turn:

  | Level | 15 dB under | 20 dB under | 25 dB under | four talkers 10 dB under | announcement |
  |---|---|---|---|---|---|
  | normal | 10 / 10 | 10 / 10 | 8 / 3 | 10.7 turns/min | 8.7 turns/min |
  | lower | 10 / 10 | 6 / 5 | 0 / 0 | 11.3 turns/min | 6.0 turns/min |
  | lowest | 9 / 9 | 0 / 0 | 0 / 0 | about 16 turns/min | 2.0 turns/min |

  A crowd close by gets through at every level (at the strictest it is cut into more,
  shorter pieces); with noise suppression on as well, `lowest` let none of it or of
  the announcement through, but then lost 5 of 48 of the person's own sentences
  spoken over the crowd and cut the first word of 10 more.
- The person's own speech: no sentence was missed at any level, spoken at −26 or
  10 dB softer (−36 LUFS), and the only first word cut was 1 of 48 at `lowest` at
  −36. Words wrong at −26, `normal` / `lower` / `lowest`: Parakeet 3.9 / 2.9 / 2.2%,
  Whisper 11.0 / 11.0 / 12.4%. Spoken 16 dB softer (−42 LUFS), `lower` cut the
  first word of 2 of 48 sentences and `lowest` missed 44 of 48. Over four talkers
  10 dB under, Parakeet got 23.7 / 20.2 / 20.7% wrong but Whisper 29.5 / 29.3 /
  52.2%: at `lowest` the person's speech is cut into pieces where the crowd masks
  it, which Whisper copes with badly. One-word answers ("yes", "no", "stop", "okay",
  "thanks", "why?") are the weak spot, already at `normal`: of 30 at −26 LUFS, the
  VAD missed 2 / 4 / 6, and no words came of 6 / 6 / 7 with Parakeet (it drops some
  short ones) and 2 / 4 / 6 with Whisper; 10 dB softer, 9 / 15 / 25 and 7 / 13 / 24.
- A longer `start_secs` kept nothing more out (none of the noises reach the
  confidence anyway) and missed one-word answers: 7 of 30 at 0.3 s, 19 of 30 at
  0.4 s, against 2 at 0.2 s. So every level keeps 0.2 s, and no level adds delay.
- With the browser's automatic gain simulated (a distant voice brought up to the
  person's level), every level let all of the distant voices through: the levels work
  by loudness at the microphone, so they need the gain left alone and the microphone
  close to the mouth.

The levels are described on the page by what they ignore, and by what they miss.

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

### Noise suppression

Each session can have its calls take noise out of the caller's audio on the server
(`noise_filter`, off by default, also for sessions from before the setting), before
the VAD and the speech recogniser hear it. It is Pipecat's `RNNoiseFilter` as the
input transport's `audio_in_filter`, through `pyrnnoise` (the `rnnoise` extra of
`pipecat-ai`, a wheel that carries RNNoise as a library of its own; in the Nix
package, `soundfile`, which it imports through `audiolab`, is pointed at nixpkgs'
`libsndfile`). RNNoise reads 48 kHz in 10 ms frames, so the filter resamples the
call's 16 kHz audio up and back down.

- `noise.NoiseFilter` wraps it: it can start switched off, and a change during a call
  is a `FilterEnableFrame`, which passes RTVI and the input transport hands to its
  filter, from the next chunk of audio on. Switched off it passes the audio on
  untouched. Every call has one where the library is installed, so the setting can
  be turned on mid-call.
- Without `pyrnnoise` (`importlib.util.find_spec`), the server still starts:
  `/api/health` says `noise_filter: false`, the page shows the box off and not to be
  ticked, `PATCH` refuses turning it on (422), and calls run without a filter.
  Pipecat's filter module logs an error when imported without the library, so it is
  imported only when a filter is made.

Measured offline through the call's audio path (20 ms chunks → filter → Pipecat's
Silero analyzer with the VAD controller's start/stop rules → the segmented
recogniser's buffer, 1 s before speech, 0.5 s of silence after), on 48 sentences
synthesised locally with flite and espeak-ng (Harvard sentences and assistant-style
requests, five voices) at −26 LUFS, mixed with generated noise: wind (low-frequency
buffeting in gusts), a diesel engine at idle, a two-stroke garden tool, hammer blows
(peaks 6 dB above the speech), four talkers in a room, and a loudspeaker announcement
with a long echo. Share of words wrong, filter off → on (Whisper `base.en`; Parakeet
fp32):

| | Whisper | Parakeet |
|---|---|---|
| clean | 11.0% → 15.1% | 3.9% → 8.8% |
| wind, SNR 10 / 5 / 0 dB | 27.8 → 27.3 / 48.0 → 51.5 / 72.0 → 84.9% | 15.9 → 19.0 / 32.4 → 39.0 / 61.7 → 72.0% |
| engine, 10 / 5 dB | 20.5 → 15.9 / 32.9 → 21.5% | 5.6 → 8.0 / 11.5 → 12.2% |
| garden tool, 10 dB | 33.4 → 33.4% | 16.3 → 30.7% |
| hammer blows | 14.6 → 18.0% | 5.4 → 10.7% |
| other talkers, 10 dB | 29.3 → 57.3% | 21.2 → 56.6% |
| announcement, 5 dB | 29.8 → 37.8% | 21.0 → 28.3% |

The filter's artefacts cost words of clean speech with both recognisers, and it eats
into the speech of the person when other voices are close in level. What it does well
is keep other voices from starting a turn: with today's VAD settings, four talkers
10 dB under the person started 3.3 turns a minute instead of 10.7, an announcement
none instead of 8.7, and a voice 15 dB under the person (with reverb) 5 of 24
utterances instead of all. It cost 51 ms of CPU per second of audio on an otherwise
idle 12-thread laptop CPU (77 ms with other work running; Silero: 5 ms), on the
event loop, and delays the audio by about 27 ms. So
it is off by default, offered for places where other voices keep cutting in.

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
  (`Storage.update_message`, with the whole message as the context holds it for the
  next call) and is marked interrupted only if the rest is cut off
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

### Random messages

To make the replies less predictable, a line the owner wrote can go to the model with
what the user says, such as `[Something unexpected happens.]` in a role-play
(`random_messages.py`). The lines are in groups (`random_groups`), for every session
like the tools: a name (at most 100 characters, unique whatever its case), a chance in
whole percent from 0 to 100, one to 100 messages (at most 2000 characters each, kept
on one line as the silence message is) and a switch of its own. At most 50 groups. A
switch of the app as a whole (`app_settings.random_messages`, "Send random messages",
off by default) stops them all, and `app_settings.random_placement` says where a
message goes: `before` the user's (the default) or `after` it. They are settings of
the page only, as the tools' own switch is; there is nothing of them in the
environment or the NixOS module.

**The draw** (`draw`, `pick`), once for a message of the user:

1. Every group that is on and has a message is rolled by itself: it comes up when
   `random() × 100 < chance`, so 0 never does and 100 always does. If none comes up,
   nothing is sent.
2. Of several that came up one is picked, each as likely as the others.
3. One of its messages is picked, each as likely as the others.

So with two groups at 20% a message goes with 36% of what the user says, and never
more than one. The settings are read for each draw, so a change applies from the next
thing the user says, also during a call. Settings that cannot be read cost only the
random message (logged). The randomness is a `random.Random` given to `Bot`, which
tests replace.

**What draws:** a message with words of the user in it, spoken or typed, also with a
photo's description in the same message. Not a message of the silence timer (nothing
was said, and it is a nudge itself), a photo sent without words (the shutter or
continuous), speech without words, a reply that goes on after such a cut, the rounds
of a reply that uses tools, or words left over as the call ends, which get no reply.

**Where it goes:** `UnheardUserAggregator` (`unheard.py`), at the one point where the
user's message is put in the context: a `user` message of its own right before or
right after it, both in the same request, which gets one reply. The draw is done
first, and then both are added with nothing in between, so no request can go out with
one of them. A message after the user's is in the context before the context frame
goes to the LLM.

**What is kept:** `TurnRecorder` stores the two in one transaction, in the order of
the context. The random one is a `user` message with `kind` `'random'`, the text the
model got as `content`, and the name its group had then (`random_group`). It is part
of the conversation from then on: later turns, later calls (`build_context`) and the
fold send it as stored, in its place, so the start of the prompt stays as Ollama has
it cached. Neither the settings nor the groups are looked at for that, so a group
changed, renamed or removed later changes nothing of what was sent.

- A session's title, its message count, and what counts as an exchange when it is
  named leave it out, as they do a silence.
- The random message and the user's are never parted by a fold, which keeps or folds
  both (`cuttable`), and the kept messages do not start between them. With "keep 0"
  the two wait for their reply together. In a separate summary request it is a
  `User:` line, as a silence is: the model answered it as one.
- The page is told of it with `{"type": "random-message", "text", "group",
  "placement"}` once it is in the context, so it shows at once; the log has only its
  length.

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
model writes). Summaries are not spoken, so reasoning there only costs time: a
summary in a request of its own sends `think: false` when the setting is off and
nothing otherwise, never `true`. A summary written at the end of the chat sends what
the replies send, `true` included, as on some models the value changes how the
prompt is laid out and another one would lose the cache (see Memory). The warm-up
writes nothing and sends no `think`.

A call must never fail because of the setting:

- Ollama answers `think: true` for a model whose capabilities lack `thinking` with
  HTTP 400 and `"<model>" does not support thinking`; current versions take
  `think: false` for every model, but other versions may refuse it. A request
  refused with a 4xx whose message names the option (the model's quoted name aside)
  is sent once more without it, and the value is then left out for that model on that
  server (`ThinkOption` in `ollama_llm.py`), for replies and summaries alike, so no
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
what `InlineThinking` drops (`ReasoningCount` in `ollama_llm.py`; a word is a run
without white space that has a letter or digit, so bullets and dashes do not count,
and a word cut between pieces counts once). It sends the count as a server message
`{"type": "reasoning", "words": n}`, pushed down the pipeline so it comes in order with
the reply's text: the first as soon as reasoning starts (it may be 0), then at most
every half second while the count grows, the last one just before the answer's first
text, and one more at the end of the reply if it grew since (also when the reply
fails). An interrupted reply sends nothing more. A reply without reasoning sends
none. The count is shown only during the call: it is not stored (no migration), and
the history loaded after the call has no counts.

### Max context size

Besides the fixed sizes (4k to 128k), a session can choose Max: the largest context
its model was made for.

- **Where the number comes from:** Ollama's `/api/show` for the model, which gives
  the model's metadata in `model_info`; the context the model was trained for is
  under `<architecture>.context_length` (`general.architecture` names it, such as
  `llama.context_length`; failing that, the largest key
  ending in `.context_length` is taken). It is not rounded to the fixed sizes (models
  seen report 131072 and 262144). Ollama loads a model with no more than that,
  whatever is asked, as `/api/ps` then shows. Nothing else holds back a request that
  sends `num_ctx`: a model's own `num_ctx` parameter (Modelfile) and the server's
  default (`OLLAMA_CONTEXT_LENGTH`, by default chosen from the graphics memory) apply
  only to requests without one. What can make the effective context smaller is the
  loaded size, which the warm-up checks as for any size (see Warm-up): the memory
  budget then follows it and the page is told. With `OLLAMA_NUM_PARALLEL` above 1 the
  memory taken grows with it, not the context.
- **Stored as the choice:** `context_size` -1 (`config.CONTEXT_MAX`), in the same
  column, so no migration; older sessions keep their number, and a copied session
  copies the choice. Another model or server therefore gives another number by
  itself.
- **Resolved once, in one place** (`context.resolve`): a call resolves it when it
  starts and again when its model, server or choice changes, and keeps what it found
  for each model and server for the rest of the call, so every request of the call
  (replies, warm-up, summaries, the title after the call, a photo described by the
  call's own model) sends the same `num_ctx`, staying on Max never reloads the model,
  and a server that cannot be asked later on does not change it. A change that
  leaves the number as it was sends nothing to the LLM service and warms nothing up;
  a change to another number warms the model up with it, as for a fixed size. The
  call's number is kept on the running call (`ActiveCall.context_tokens`), which the
  photo request and `/api/sessions/{id}/context` use. A request without a call that
  uses the model (Compact now) resolves it once for both its summary request and its
  budget. `ollama_body` refuses anything but a positive number, so Max can never
  reach Ollama as -1.
- **The fallback:** when the limit cannot be found (the server cannot be asked, does
  not have the model, or reports none), Max uses 4096 tokens
  (`config.CONTEXT_FALLBACK`), the smallest size, which fits wherever the model
  fits, rather than a guess at a larger one; the call tells the page in a notice and
  the Model section says why and what is used.
- **Memory:** the context's cache is allocated when the model loads, whether the
  conversation fills it or not. Measured on a CPU-only Ollama (0.40) with a 4B model
  (Q4_K_M): 3.0 GB held at 4096 tokens, 7.0 GB at 32768 and
  39.6 GB at its Max of 262144, loaded in 1.8 s, 3.4 s and 16.4 s. A 7.5B model with
  mostly sliding-window attention (Q4_0) grows far less: 5.1 GB at
  4096, 5.3 GB at 32768 and 6.0 GB at its Max of 131072, loaded in 3.4 s, 3.8 s and
  4.3 s. On a server with a graphics card, whatever does not fit there runs on the
  CPU. An Ollama error that speaks of memory (it could not load the model, or
  allocate) gets a second sentence on the page: the context size may be too large,
  with where to choose a smaller one (`upstream.TOO_LARGE`).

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

### How full the context is

Ollama ends each reply with its token counts: `prompt_eval_count`, all the tokens the
model read (the cached ones too), and `eval_count`, those it wrote. Their sum is what
the page shows as used: what the reply left in the context, and what the next request
starts from. Two things make that sum not quite the next request's: the next user
message comes on top, and reasoning is counted as written but never sent again, so the
page says when the model reasoned. Nothing is estimated, and nothing of a request
changes for it.

- **What counts.** Every request of a reply that ends (`OllamaChatLLMService.on_counted`);
  in a reply that calls tools each round's, so the last one stays. Not a reply cut off
  before the model finished it, which gets no counts from Ollama, nor an answer without
  `prompt_eval_count`: the count before stays. Summaries, titles and photos are not the
  conversation and are not counted.
- **Stored** on the session as `context_usage`: `{"prompt", "reply", "reasoned", "model",
  "server", "asked": the `num_ctx` sent, "window": what the model was loaded with,
  "summary_upto": the last message in the summary that request sent, "at"}`. It does not
  count as using the session, a copy of the session starts without it, and it is written
  in the background, so no reply waits for it. The page is then told with
  `{"type": "context-usage", "usage": {...}}`.
- **The context it is measured against** (`window` of `/api/sessions/{id}/context`,
  `context.window_in_effect`) is the number the requests send (during a call the call's
  own, with Max resolved), or less where the model gets less: its own limit, or what a
  call saw it loaded with for the same model, server and size.
- **Compaction.** The budget that starts one is in characters of text, at a careful three
  to a token (see Memory), so it has no fixed place on a scale of real tokens: the page
  says "usually before three quarters are used" instead of marking one. If messages were
  folded since the count (`summary_upto` is another one now: `compacted`), it says that
  the next reply has less.

### Several Ollama servers

`VOICEDM_OLLAMA_URL` takes one URL or several, separated by commas (repeats and
trailing slashes are dropped). Each server is named by the host and port of its URL
(`gpu.example.lan:11434`, any user name and password left out); the name is what the
page shows and what a session stores. Two URLs with the same name are refused at
startup.

- `GET /api/models` lists the models grouped by server, in the configured order. A
  server that cannot be asked is listed with no models and the reason, so one server
  being down never hides the others' models. The servers are asked at the same time.
- A session stores its model and the server it was picked from (`ollama_server`). A
  session without one (from before this existed, or after a `PATCH` that sent a model
  alone) or whose server is no longer configured is resolved when it is used: the first
  server that lists its model, else the first server, whose "model not available"
  error then explains.
- A call's LLM requests, its warm-up and the summarising for memory all go to the
  session's server. Picking a model on another server mid-call moves the call there
  from the next turn: an `OllamaServerFrame` queued ahead of the model change points
  the LLM service at the new server. Being a frame, it is applied in order with the
  turns, between two requests, like the model change itself.
- Messages name the server ("the language model server (Ollama) at
  gpu.example.lan:11434") only when several are configured, so a single-server setup
  reads as before.

### Several Chatterbox servers

`VOICEDM_CHATTERBOX_URL` takes one URL or several, separated by commas, parsed,
named and checked as the Ollama list is (the same code): each server is named by the
host and port of its URL, two with the same name are refused at startup, and so is an
empty list.

- A session stores the Chatterbox server it speaks with (`chatterbox_server`), next
  to its voice, which is one of that server's. A first session gets the first server
  and its first voice (or the default voice); a new session copies the server its
  source speaks with. A session with none stored (from before this existed) or with
  one no longer configured speaks with the first server; the stored name stays, so
  the choice comes back with the server. The page says so when several are configured.
- `GET /api/voices?server=NAME` lists the voices of that one server (the first one
  without `server`). The page asks only for the session's server's voices, when
  Settings is opened and when another server is picked: every voice server asked
  would be started if it is stopped while nobody needs it (see the voice server under
  Architecture), so the others are not asked. A server is marked "not reachable" in
  the page once its voices could not be listed.
- `PATCH` with `chatterbox_server` alone keeps the voice if that server lists it,
  else gives the session the configured default voice if that server lists it, else
  its first voice (the answer has the voice; the page says it changed). A server
  that cannot be asked does not block the change (the voice stays, and the call
  names the server when it cannot speak); one that lists no voices does (422). A
  voice sent with a server is checked there, a voice alone on the session's server.
- A call speaks with the session's server. Another one picked mid-call goes to the
  TTS service as a settings update with the voice (`base_url` and `service`, how
  messages name it), so no sentence pairs the new server with the old voice. Being a
  frame queued behind the reply being written, it applies from the next reply: the
  sentences of the reply before it, and the one being spoken, are not cut or lost.
  The new server is warmed up at once.
- A server that is down is never replaced by another one: the warm-up at the start
  of the call, each sentence that fails and the message that ends a call whose speech
  stopped working name it ("the voice server (Chatterbox) at tts.example.lan:8004")
  when several are configured, so a single-server setup reads as before.
- `/api/health` names the servers (`chatterbox_servers`, in the configured order),
  each with null, or with whether it answers when asked with `?chatterbox=true`;
  `upstreams.chatterbox` is then true while any of them answers.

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

### Tools

The chat model can call tools: each one is a single HTTP request the server makes,
and the answer's text is given to the model (`tools.py`). They are set up in the page
(Settings, Tools), stored in SQLite and the same for every session.

A tool has:

- a **name** the model calls it by: letters, digits and `_`, at most 64 characters,
  unique regardless of letter case;
- a **description**, which the model reads to decide when to use it (at most 1000
  characters; may be empty, but a model rarely picks a tool it is not told about);
- a **method**: GET (the default), POST, PUT, PATCH or DELETE;
- a **URL**, http or https, with a host and no user name or password in it;
- **parameters** the model fills in (at most 20): each a name (as the tool's), a type
  (text, number or yes/no), a description, and whether it is required. A parameter
  named in the URL as `{name}` (only after the host) is put there, URL-encoded; it
  must be required. The others go in the query string for GET and DELETE (after any
  query the URL has), and in a JSON object body for the other methods, in the tool's
  order; one the model leaves out is left out, and nothing goes in a body when no
  argument is for it. A tool without parameters is fine;
- **headers** (optional, at most 20), name and value, for API keys and the like. The
  values are secrets: the API gives back only each header's name and whether it has a
  value, a header saved with a blank value keeps the stored one, and they are never
  logged. Host, Content-Length, Transfer-Encoding, Connection, TE, Upgrade and
  User-Agent are the server's own and cannot be set;
- a switch, **on** or off.

At most 50 tools. A switch of the app as a whole (`app_settings.tools`, "Use tools")
stops them all without changing each tool's own switch.

The request (`build_request`, `call_tool`) carries nothing but what the tool defines:
its URL with the arguments, its headers, a fixed User-Agent
(`voicedm/<version> (tool call)`) and, for a JSON body, `Content-Type:
application/json` unless the tool sets its own. Each request has a client of its own
that keeps no cookies and takes no proxy or `.netrc` credentials from the
environment. The arguments are checked against the parameters first: a required one
missing, or a value that is not a number or yes/no where one is wanted, is a result
("Not run: the parameter city is required.") and nothing is sent; numbers and yes/no
given as text are taken (`"4"`, `"yes"`), and arguments the tool does not have are
left out.

What the model gets of the answer, within fixed limits:

| Limit | Value |
|---|---|
| Time for the whole request, connecting included | 10 seconds |
| Bytes of the answer read | 16 KiB |
| Characters given to the model | 4000 (about 1000 tokens), then `[Cut here: the answer was longer than 4000 characters.]` |
| Characters of an error answer given with its status | 300, on one line |
| Redirects followed | 3, and only to the same scheme, host and port |

- A 2xx answer in a text type (`text/*`, JSON, XML, YAML, JavaScript and `+json`,
  `+xml` types) is given as its text; JSON is made compact (pretty printing only
  costs tokens). An answer without a content type is taken when it is UTF-8 without
  NUL bytes. An empty one is "The tool answered with no text (HTTP 204)."
- An answer of another type is not read: "The tool answered with image/png, which is
  not text, so it was not read."
- An HTTP error is "The tool answered with an error: HTTP 404 Not Found: …" with the
  start of its text; no connection, a host name not found or no answer in time are
  "The tool could not be reached: the connection was refused." and the like. None of
  these is an exception: the model gets the sentence and can tell the user.
- A redirect to another host (or scheme or port) is not followed: "The tool's address
  redirected to another host (…), which is not followed." Following one would send the
  tool's headers, API keys included, somewhere the owner did not name. A 301, 302 or
  303 after a POST, PUT, PATCH or DELETE becomes a GET without body, as browsers do.

The log has each call's tool name, method, status, time and bytes read; never the
URL with its arguments, the header values, the arguments or the answer.

Turning the whole feature off is `VOICEDM_TOOLS=off` (the NixOS option
`tools.enable`): the Tools section and its API are gone (404), and no tool is ever
sent to a model. It is on by default. With it on, whoever can open the page can have
the server send requests to any address the server can reach, including ones on its
own host and network that the browser cannot reach, and read the answers through the
model; v1 has no authentication, so that is everyone who can reach the page. Header
values are stored unencrypted in the database. A tool's answer is read by the model
like any other text, so an answer can steer the model (into calling another tool, for
one): a tool that changes things should only be on when that is wanted.

#### Tools in a call

Each reply asks for the tools at its start (`tools.tool_set`: the ones that are on,
unless "Use tools" is off), so a change in the page applies from the next reply; a
reply under way keeps what it started with. They are sent as Ollama's `tools` when
there are any and the session's model can take them: its capabilities (`/api/tags`,
asked once a call) list `tools`. A model whose capabilities are known and lack it gets
none, and the page gets a notice (`{"type": "notice", "key": "tools"}`) saying so,
once a call. When they cannot be told (an older Ollama), the tools are sent, and if
Ollama refuses them ("does not support tools", HTTP 400) the request goes again
without them and the model gets none for the rest of the call, as for a refused
`think` (both can be left out of one request in turn).

The tool loop is the LLM service's own (`OllamaChatLLMService._process_context`), not
Pipecat's function calling, so that every request of a reply is built from the same
messages the context will hold:

1. The model's answer streams in as usual; its words go to the voice, and
   `tool_calls` are gathered from every piece (a model may send several calls in
   separate pieces) as Ollama sent them.
2. With calls, the round is noted (`ToolRound`: where its words start and end in the
   reply's text, the calls, their results), and the voice is told to speak what it
   holds (`SpeakNowFrame`): Pipecat's sentence aggregator keeps the end of the text
   until it sees the next words, which would hold "Let me check." until the tool had
   answered.
3. The calls run one after the other. The page gets `{"type": "tool", "state":
   "running", "name", "arguments"}` before each and `{"type": "tool", "state": "done",
   "name", "id", "arguments", "outcome", "status", "ms", "result"}` after it, in order
   with the reply's text. A tool that does not exist gets "There is no tool called
   “x”.", the same call twice in a round runs once (both get its result), and more
   than four calls in a round get "Not run: at most 4 tools are run at a time." The
   model is told each of these as the call's result, and never anything invented.
4. The request goes again: the same messages, then for each round so far the model's
   answer (`{"role": "assistant", "content": its words, "tool_calls": the calls as
   they came}`) and a result for each call (`{"role": "tool", "content": the result,
   "tool_name", "tool_call_id"}`), as Ollama's documentation asks.
5. Until the model answers in words. Three rounds run tools; calls in a fourth get
   "Not run: this reply has used tools 3 times already. Answer with what you have."
   and the model is asked once more; calls in the answer to that are answered the
   same and the reply ends there, so a model that keeps calling never loops.

All rounds are one reply between `LLMFullResponseStartFrame` and
`LLMFullResponseEndFrame`: the page sees one reply, the bot's words before a call
are spoken at once, nothing is said while the tool runs (the page shows which tool
is running), and the words after it follow. The reasoning setting is sent with every
request of the reply; a model's reasoning is never kept, also not in a tool round.

When the reply ends, the assistant aggregator puts it into the context as several
messages (`WrittenReplyAggregator._add_rounds_to_context`): each round's answer with
the words of it that were heard and its calls, the results, and the words heard
after the last round. They are built by the same function as the requests
(`tools.round_messages`), so the context holds exactly what the requests sent: the
next reply's request starts with the same bytes, and Ollama reads only the new turn.
The recorder stores them in one transaction (`Storage.add_messages`): a reply that
only called tools is stored with empty text, a result as a message of the role
`tool` with its details (`tool`: name, call id, arguments, outcome, status, time).
`build_context` gives them back to the next call exactly as they were: the calls as
JSON in the order the model wrote the arguments, the results as they were capped.
In a reply that goes on with one cut off by speech without words, the first round
joins that message, as words would.

The definitions are sent the same way every time (sorted by name, fixed key order),
and they sit near the start of the prompt, before every message: any change to the
tools (one switched, added, removed or changed, or "Use tools" switched) makes the
next reply read the whole conversation again, once. The page says so next to the
switches.

Measured with a real model, a 7.5B model with tools on a GPU Ollama, one tool
(`weather`, a GET to a local test server), typed turns, `prompt_eval_count` with
`prompt_eval_cached_count` and `prompt_eval_duration`:

| request | prompt tokens | of them cached | read in |
| --- | --- | --- | --- |
| call 1, first turn, the model calls the tool (no words) | 91 | 0 | 558 ms |
| the same reply after the result | 125 | 86 | 279 ms |
| the next turn, after the tool round | 151 | 120 | 256 ms |
| the turn after that | 196 | 146 | 361 ms |
| the session's name (`asked_at_end`, with the tools) | 263 | 191 | 488 ms |
| call 2, its first turn (built from storage) | 253 | 190 | 433 ms |
| call 2, a summary in the chat (`asked_at_end`) | 304 | 248 | — |
| without tools: second turn of a session | 72 | 30 | 294 ms |
| without tools: third turn | 124 | 67 | 372 ms |

Every request after the first reads only what is new: the turn after a tool round
reads 31 tokens, as a turn without tools reads its new turn, and the second call
starts from the cache although its messages came from storage, so the stored calls
and results are the bytes that were sent. The name and the summary asked with the
tools read only their question and run no tool. A 4B reasoning model did the same
(the turn after the tool round: 462 tokens, 434 cached; call 2's first turn: 532,
518 cached), called the tool correctly, but answered at length.

**Cut off while a tool runs.** Speech, a typed message, a photo, a hang-up and a
call taken over all cut the reply off as they do any reply. A request already sent
is not stopped: it may have taken effect (a light switched on), and stopping it
halfway would leave that unknown too. It finishes in the background, within its 10
seconds, and its outcome is logged. The call gets "The call was interrupted before
its answer came: the request had been sent and may have taken effect." as its
result (or the real result, if it came just before), with the outcome
`interrupted`; calls not yet started get "Not run: the reply was cut off first.";
calls in a stream cut off before it ended are not run and not kept at all. Every
call that is kept has a result, so the stored conversation and the next request are
always valid. The words of a round are kept as far as they were heard, like any
reply's.

**The neighbouring features**, with tools:

- The silence timer counts from the end of a reply, and a reply that is using a tool
  has not ended, so it never fires while a tool runs.
- A typed message or a photo during a tool call interrupts the reply, as speech does
  (above), and the model answers it with the call and its "interrupted" result in
  view.
- Continuous photos wait for the end of a reply, so none is taken while a tool runs.
- A random message goes with what the user said, once; the rounds of the reply draw no
  other.
- Speech without words (a cough) cuts the reply off as speech does; a reply that was
  cut while its tool ran then goes on from the result, which says it was interrupted.
- Taking a call over, or hanging up, ends the reply as an interruption: the call is
  stored with its result.
- Reasoning on or off is sent with every request of the reply, and refused values are
  left out as for any request.
- Compaction: a fold never ends between a call and its result (`memory.cuttable`),
  so the folded and the kept messages are each whole; message sizes count the calls'
  JSON, and the budget counts the tool definitions. The separate summary's
  transcript has "Assistant used the tool weather with {"city":"Oslo"}" and "Tool
  weather answered: …", so the summary can mention what the tools said. A summary in
  the chat, and a session's name, are asked with the tools the last reply request
  sent (`tools_sent`, also for a summary without a call: the tools a call would send
  now), so their prompts start as the chat's did and Ollama reads only the question.
  A tool the model calls there instead of answering is never run: the answer is only
  its text, and an empty one means no summary or no name this time.

## Storage

SQLite in the service's state directory (`voicedm.db` in `VOICEDM_DATA_DIR`), WAL mode.
Queries run in a worker thread (`asyncio.to_thread`) so they never block the event loop.

```sql
sessions (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,  -- never reused after a delete
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL,
  model         TEXT NOT NULL,
  ollama_server TEXT,            -- name of the Ollama server of the model; NULL: find it
  voice         TEXT NOT NULL,
  chatterbox_server TEXT,        -- name of the Chatterbox server it speaks with; NULL: the first
  system_prompt TEXT NOT NULL,
  summary       TEXT NOT NULL DEFAULT '',
  summary_upto  INTEGER,         -- last message id folded into the summary
  expressions   INTEGER NOT NULL DEFAULT 0, -- voice actions such as *laughs* as sounds
  context_size  INTEGER NOT NULL DEFAULT 4096, -- tokens Ollama loads the model with; -1: Max
  keep_alive    INTEGER NOT NULL DEFAULT 7200, -- seconds Ollama keeps it loaded; -1: no limit
  vad_stop_ms   INTEGER NOT NULL DEFAULT 200,  -- silence that ends a piece of speech (VAD)
  vad_level     TEXT NOT NULL DEFAULT 'normal', -- how easily the VAD hears speech: normal, lower, lowest
  stt_engine    TEXT NOT NULL DEFAULT 'whisper', -- speech recogniser: whisper or parakeet
  noise_filter  INTEGER NOT NULL DEFAULT 0, -- RNNoise on the caller's audio
  silence_timeout INTEGER NOT NULL DEFAULT 0, -- seconds of silence the model is told of; 0: off
  reasoning     TEXT NOT NULL DEFAULT 'default', -- Ollama's think: default (not sent), on, off
  sound_tags    INTEGER NOT NULL DEFAULT 0, -- ask the model for sound tags, clean them
  sound_tag_prompt TEXT,         -- the session's instruction for them; NULL: built-in
  silence_message TEXT,          -- what a silence sends the model; NULL: built-in
  prompt_id     INTEGER REFERENCES prompts(id) ON DELETE SET NULL,
                                 -- saved prompt the text was picked from or saved as
  compaction    TEXT NOT NULL DEFAULT 'separate', -- how the summary is written: separate, chat
  compaction_keep INTEGER NOT NULL DEFAULT -1, -- messages a compaction keeps; -1: about half
  compaction_prompt TEXT,        -- what is asked at the end of the chat; NULL: built-in
  name          TEXT,            -- given by its model after a call, or typed; NULL: none
  context_usage TEXT             -- what its last finished reply took of the context, JSON
                                 -- (see How full the context is); NULL: no reply counted yet
)

messages (
  id          INTEGER PRIMARY KEY,
  session_id  INTEGER NOT NULL REFERENCES sessions(id),
  role        TEXT NOT NULL,     -- 'user' | 'assistant' | 'tool' (a tool's result)
  content     TEXT NOT NULL,
  model       TEXT,              -- model that produced an assistant message
  interrupted INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL,
  kind        TEXT,              -- 'silence': stood for the user saying nothing;
                                 -- 'random': went with the user's message (see Random
                                 -- messages);
                                 -- 'photo': holds a photo's description; else NULL
  context_text TEXT,             -- what the call's context held, if not content; else NULL
  tool_calls  TEXT,              -- a reply's tool calls, JSON as Ollama sent them; else NULL
  tool        TEXT,              -- a 'tool' message's details, JSON: name, id, arguments,
                                 -- outcome, status, ms (see Tools); else NULL
  random_group TEXT              -- a random message's group, as it was called; else NULL
)

photo_settings (                 -- the photo model, for every session; one row
  id     INTEGER PRIMARY KEY CHECK (id = 1),
  server TEXT,                   -- Ollama server of the photo model; NULL: none chosen
  model  TEXT,                   -- the photo model; NULL: photos cannot be sent
  prompt TEXT,                   -- the owner's photo prompt; NULL: built-in
  keep_alive INTEGER NOT NULL DEFAULT 300 -- seconds it stays loaded after a description,
                                 -- when it is not the call's own model; 0: unloaded at once
  reasoning TEXT NOT NULL DEFAULT 'off', -- whether it reasons first: 'default', 'on', 'off'
  wording TEXT,                  -- what the chat model gets with a photo's description,
                                 -- with {description} once; NULL: built-in
  camera_wording TEXT            -- the same for a photo taken by itself in continuous
                                 -- mode; NULL: built-in
)

app_settings (                   -- settings of the app as a whole, set in the page; one row
  id     INTEGER PRIMARY KEY CHECK (id = 1),
  name_sessions INTEGER NOT NULL DEFAULT 1, -- whether the model names sessions after a call
  tools  INTEGER NOT NULL DEFAULT 1, -- whether the tools that are on are used at all
  random_messages INTEGER NOT NULL DEFAULT 0, -- whether random messages are sent at all
  random_placement TEXT NOT NULL DEFAULT 'before' -- 'before' or 'after' the user's message
)

random_groups (                  -- groups of random messages; for every session
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
  chance     INTEGER NOT NULL,   -- percent, 0 to 100
  messages   TEXT NOT NULL,      -- JSON: ["...", ...]
  enabled    INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
)

tools (                          -- tools the chat model can call (see Tools); for every session
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
  description TEXT NOT NULL DEFAULT '',
  method      TEXT NOT NULL DEFAULT 'GET',
  url         TEXT NOT NULL,     -- with {parameter} placeholders
  parameters  TEXT NOT NULL DEFAULT '[]', -- JSON: [{"name", "type", "description", "required"}]
  headers     TEXT NOT NULL DEFAULT '[]', -- JSON: [{"name", "value"}]; values never given out
  enabled     INTEGER NOT NULL DEFAULT 1,
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL
)

prompts (                        -- saved system prompts, never pruned
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  name       TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (name <> ''),
  text       TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
)
```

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
  interrupted one.
- Each message is stored twice over where the two differ: `content` is the text shown,
  with runs of whitespace made one space (the page, the session title, the history and
  the summary's transcript use it); `context_text` is the text the call's context held
  for it, which the next call starts from (see Memory). For a reply that is the
  model's own text as far as it was heard (`WrittenReplyAggregator.kept_text`), for
  speech the user aggregator's text (the speech recogniser's pieces joined with
  spaces, each with its own leading space), for a typed message or a photo's
  description the text as sent. A photo in the owner's wording is shown in `content` in
  the built-in one (see Photos). A
  reply that goes on after it was cut off, or is started over, is stored in its final
  form in both. `context_text` is null when it is the same as `content`, and for
  messages stored before it was kept, which fall back to `content`. The API returns it
  with the messages; the page does not use it.
- Each assistant message stores the model that was set when its reply started.
- A session's title is its name (`name`), else its most recent message, from the user
  or the bot, cut to about 60 characters at a word; the last message is worked out each
  time sessions are read, so it cannot go stale. A session without messages or a name
  has none. The name is given by the session's model after a call (see "Naming
  sessions" under Memory), which does not count as using the session, or typed by the
  person (a PATCH, which does), and stays until the person changes or clears it. An
  earlier version stored a title column filled in once from the first message, which
  went stale; it was dropped, and older sessions start without a name.
- Schema changes go through numbered migrations, applied at startup. The applied
  version is SQLite's `user_version`; each migration runs in its own transaction.
- "New session" never deletes anything, and there is no way to delete a session from
  the page or the API. Instead, a session whose last use (`updated_at`: a stored
  message or a settings change) is more than `VOICEDM_SESSION_MAX_AGE_DAYS` ago
  (default 14; 0 turns this off) is deleted with its messages: once at startup, then
  hourly from a background task that ends with the app. The session a call is running
  on is never deleted. Neither is a long session: one with at least
  `VOICEDM_SESSION_KEEP_MESSAGES` messages (default 100; 0 turns this off, so that
  every unused session goes), however old it is. Its messages are counted as the
  session list counts them: the stored user and assistant messages, silences and
  random messages left out. The query that picks the sessions to delete counts them; nothing is loaded.
  The count is logged when any went.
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
- **Folding:** when the recent messages exceed the budget, the older ones (see "How
  many stay") are folded into the summary in one step: one non-streamed `/api/chat`
  request (see "How the summary is written") returns the new summary, which is stored
  with `summary_upto` = the id of the last folded message. Then the call switches to
  the new summary and drops the folded messages from its context. It is not done on
  every turn: after a fold about half the budget is left. If the messages are still
  over budget after a fold (a session reopened with a much smaller context size, the
  kept messages alone too long, a fold in the chat that took less), the next fold
  follows at once. Full messages always stay in the database.
- **How the summary is written** (the session's `compaction`, "How the summary is
  written" in Settings; a change mid-call applies from the next fold):
  - `separate` (the default, as before): a request of its own, the
    `VOICEDM_SUMMARY_PROMPT` instructions as the system message, then the previous
    summary and the messages being folded as a `User:` / `Assistant:` transcript
    (interrupted replies marked). Its prompt has nothing in common with the chat's, so
    the model reads all of it. Reasoning: asked for none when the session's reasoning
    is off, nothing asked otherwise.
  - `chat`: the call's own chat, exactly as its last reply request sent it (same
    model, server, context size, keep-alive, `think` value, and system instruction
    with the current summary), cut after the last folded message, with one more user
    message: the session's `compaction_prompt` (the built-in one unless changed; it
    tells the model firmly that the message is not from the user and to write a
    summary of the whole conversation so far, the earlier summary included, keeping
    to what was said, instead of replying in its role). The start of that request is
    what Ollama read for the replies (a prefix of a cached prompt is cached), so the
    model reads only the instruction and writes the summary, which replaces the old
    one (the old one is in the system instruction, so the new one covers it). The
    request is built from the call's live context, which keeps each reply as the
    model wrote it (see Storage), not from the stored messages. It asks for reasoning as the replies do, not as the
    separate request does: on some models the `think` value changes how the start of
    the prompt is laid out (see the measurements below), and reasoning comes apart
    from the summary (`message.thinking`, or `clean_summary` for inline tags) and is
    never kept. The summary is asked of the folded part only, not of the whole chat:
    it then covers exactly what leaves the context, the kept messages are not said
    twice (once summed up, once word for word), the request is shorter, and it hits
    the cache all the same.
  - Room in the window: a fold in the chat folds no more than fits in the budget next
    to its instruction (`budget − len(instruction) − 15`, see `fold_within`), cutting
    before a user message where it can; the rest goes in the next fold. The summary
    is written into the quarter of the window kept for a reply. A request that did not
    fit would be cut at the front by Ollama, losing the system prompt and the cache.
  - After the fold the system instruction holds the new summary, so the next reply
    reads its (now short) prompt afresh, with either way of writing it. A turn
    answered on the old context while the summary was being written may have to read
    its whole prompt again too, with either way: the summary request can take the
    place of the chat in Ollama's cache.
  - Measured on a CPU-only Ollama server with a small (4B) model that takes the
    reasoning setting, context size 8192, on a made-up conversation of 36 messages
    (about 3,450 tokens) of which the older 18 were folded; tokens read and the time
    to read them (`prompt_eval_count`, `prompt_eval_duration`), after a reply request
    on the whole conversation:

    | Request | Reasoning off | Reasoning on |
    |---|---|---|
    | In the chat, `think` as the replies | 1,986 tokens in 1.8 s | 2,003 tokens in 1.9 s |
    | In the chat, no `think` | 2,003 tokens in 2.0 s | 2,003 tokens in 4.2 s |
    | Separate request, read cold | 1,864 tokens in 18.5 s | — |
    | The whole conversation, read cold | 3,450 tokens in 20 s | 3,450 tokens in 20 s |

    `prompt_eval_count` counts the whole prompt, cached or not; only the time shows
    what was read, and it varied with the load of the server, which was shared. In
    the chat only the instruction was new (about 2 s). With reasoning on, leaving
    `think` out, as a separate summary does, lost part of the cache (4.2 s), as the
    model's template lays the prompt out differently, so the replies' value is used.
    Writing the summary took the same either way (60 to 80 s for 600 to 900 tokens
    there, reasoning included), so a summary in the chat saves the reading: about
    16 s of 80 there, more on a longer conversation. The summaries were usable both
    ways, with the same facts; the model also wrote a lone closing reasoning marker in
    the chat with `think: false`, which `clean_summary` cut away (and the call then
    stops sending it `think: false`; see Reasoning). A model tuned for role play
    sometimes kept to its role and added things of its own to the summary, written
    in the chat or not.
- **How many stay** (the session's `compaction_keep`, "Messages that stay word for
  word" in Settings): `-1` (automatic, the default) folds about the older half: the
  cut closest to half of the recent text that makes the recent window start with a
  user message; only if there is none may it start with a reply. A random message and
  the message it went with stay together, on either side of the cut. The newest message
  always stays. A number N (0, 2, 4, 6, 8, 10, 16 or 20) folds all but the newest N
  messages, keeping one or more extra so that the kept ones start with a user message
  where they can. N = 0 folds everything up to the last reply; a user message after
  it (whose reply may be under way) stays. If the newest N alone are over the budget,
  the older half goes instead when that folds more, so the prompt always gets back
  within the budget (over several folds if need be). It applies to both ways of
  writing the summary and to "Compact now".
- **Compact now:** the person can ask for a fold at once, whatever the budget
  (`POST /api/sessions/{id}/compact`, the button in Settings). It folds what the
  settings say (about the older half, or all but the newest N), but at least one
  exchange (two messages); with less there is "too little to compact". During a call
  the call's own fold starts, under the same rules as one that is due: in the
  background, switched in between two requests, never corrupting a turn under way;
  one already running is not started twice ("A compaction is running already.").
  Without a call the server writes the summary in the request, from the stored
  messages and the session's settings (for `chat`: the request a new call would start
  with, system instruction and the messages as the last call's context held them,
  cut after the last folded one, with the instruction; a model still loaded since
  that call may have all of it cached up to the instruction). One runs per session at a time, and an
  offer for that session stops it first and waits until it is over: before the
  summary is written nothing is stored, after it the store finishes, so the call
  starts from one summary or the other, never in between.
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
  ..., "summary_upto": id, "folded": n, "kept": n}` once the new summary is stored,
  or `{"type": "compaction", "state": "failed", "message": ...}` (why, in plain
  words), and `{"type": "compaction", "state": "switched"}` once the LLM
  service uses the new summary (a refused switch sends nothing). A fold cancelled
  with the call sends nothing more. These explain the slow turns around a fold: a turn
  waits behind the summary request, and the first turn after the switch is slow
  because the start of the prompt changed, so Ollama reads the conversation from the
  start again. The turn that waited is not read again: its prompt is unchanged, and
  Ollama was seen to keep what it had read of it across a separate summary request.
- **Failures** (Ollama down, timeout after `VOICEDM_SUMMARY_TIMEOUT`, empty summary)
  are logged and change nothing, neither the context nor the database; the fold is
  tried again after the next reply. The call carries on regardless; the page hears
  `failed`.
- Changing the system prompt or model also invalidates the cache. That is expected and
  only costs the next turn.
- A new call starts from the summary and the messages after `summary_upto`
  (`memory.build_context`), each as the last call's context held it (`context_text`),
  so its first request starts exactly as the last call's last request did, followed
  by the reply to it as far as it was heard, and Ollama reads only the new turn
  (as long as it still has the model and the conversation cached: see Keeping models
  loaded). After a fold the live context is the same as what a new call would start
  from. Before that text was kept, a new call started from the stored text with its
  whitespace tidied, so its prompt differed from the cache at the first paragraph
  break in a reply (or speech in several pieces, or a typed line break), and Ollama
  read everything from there again: in a measured call of four turns on a small model
  on CPU, the first request of the next call took 17.4 s to read its prompt
  (`prompt_eval_duration`) where the last request of the call before had taken 0.7 s.
  With it, the same scenario took 2.1 s: only the last reply and the new turn, as
  between two turns of a call (that model reasons, and Ollama's cache holds the
  reasoning in front of the reply). On a model asked not to reason, the first request
  of the next call took about 0.5 s, as any turn in the call did, also after a reply
  that was interrupted, cut off by the hang-up or answered a silence, and after a
  fold. Messages stored before that have only the tidied text: the first call after
  the change reads them again once, and later calls start from that same text.

### Naming sessions

A session without a name gets one from its own model after a call (`naming.py`),
asked for so that it costs the chat nothing of its prompt cache:

- **The request** is the call's chat exactly as a reply request on the context the
  call ended with would send it (same model, same server, the system instruction with
  the summary, the messages as the model wrote them, the same `num_ctx`, `keep_alive`
  and `think`), plus one more user message, `VOICEDM_TITLE_PROMPT`, which tells the
  model to write a title and not to answer in its role. Ollama has the start cached,
  so it reads only that message; the next request of the chat (a later call) shares
  the start too and is still read from the cache. Nothing of the exchange is stored as
  messages or goes into a later call's context.
- **Taken as the call ends:** the LLM service's context itself, with the system
  instruction and summary as its last request had them, not rebuilt from storage. Only while Ollama's cache is known to hold it
  (`chat_cached`): a reply request ended, and no summary request, summary switch, or
  change of model, server, context size, system prompt or reasoning came after it.
  The last reply's token counts and an estimate at 3 characters a token tell how much
  of the window the chat takes.
- **The same `think`:** some model families render the reasoning setting into the
  start of the prompt (one turns reasoning on with a token at the start of the system
  message), so the title request sends the replies' value even though a title needs
  no reasoning. Reasoning the model writes is dropped from the answer.
- **Skipped** (logged, tried again after a later call) when the session has a name,
  when it has fewer than two user messages and two replies (silences and random
  messages left out; a first
  exchange is often only a greeting), when the model is no longer loaded or is loaded
  with another context size than the call had (`/api/ps`; asking would load it just
  for a title), and when the chat, the instruction and 48 tokens for the title do not
  fit in the window (Ollama would cut the prompt at its start). What the request may
  write is capped (`num_predict`) to the room left, at most 48 tokens with reasoning off
  and 1024 when the model may reason first, so the window never shifts. A model that is
  unloaded between the check and the request is loaded by it; that is not guarded
  against.
- **Never in the way:** it runs in the background after the call has ended (hang-up,
  lost connection, ended by the server). A call that starts, on any session, stops it
  at once (the request is cancelled, which makes Ollama stop writing), and the session
  is named after a later call. "Compact now" without a call stops it the same way.
- **The answer** is cleaned: reasoning in the text, everything after the first line,
  markdown, a "Title:" label, quotes and a final full stop go; a title over about 60
  characters is cut at a word. An empty answer, or one of more than 12 words (the model
  answered in its role), names nothing.
- **Once:** a session is named once. The name is not renewed as the session grows (a
  name that changes under the person is harder to find in the list, and each renaming
  would cost a request); the person can rename it, and clearing the name lets the model
  name it again after the next call. A name the person typed is never replaced, also
  not when it is typed while the title is being written.
- Failures (Ollama down, a timeout of two minutes, an error) are only logged.
- **Off:** "Name sessions by themselves" in the Sessions section of Settings turns
  naming off for every session (`app_settings.name_sessions`, on by
  default); turning it off stops a title being written.

Measured with Ollama's `prompt_eval_duration` on a CPU-only server, on a chat of
about 1600 tokens (read from scratch in 9 to 16 seconds), two small models, each
order several times (the server was shared, so single readings vary):

| Model, reasoning | Next turn read, after the last reply | Title read, after the last reply | Next turn read, after the title / after nothing |
| --- | --- | --- | --- |
| A, off | 0.24 s | 0.57 to 0.61 s | 0.21 to 0.22 s / 0.22 s |
| A, on | 0.73 s | 0.57 to 0.95 s | 0.21 to 0.22 s / 0.22 s |
| B, reasons always | 1.96 s | 0.91 to 1.73 s | 0.54 to 0.55 s / 0.55 to 0.57 s |

The title request reads about as much as one more turn, and the turn after it is read
as quickly as without it. (Model B's template renders its last reply differently once
it is history, so the turn after a reply re-reads that reply; the title request does
that once, and the turn after it does not have to.) Sent with reasoning off after
replies with it on, one reading was slower (title 1.57 s, next turn 1.19 s against
0.75 s) and a repeat was not; the title request keeps the replies' setting anyway.
Writing the title took 0.6 s with reasoning off and 20 to 32 s when the model
reasoned first (370 to 430 tokens), all in the background. In the page, with the
real model, a call that started while the title was being written cancelled it, its
first reply was read as fast as the first call's, and the session was named after it.

`GET /api/sessions/{id}` returns `summary` and `summary_upto`; the page shows the
summary as a collapsed "Earlier conversation summary" block above the history. During
a call the block is replaced in place (kept open if it was) or added when a fold's
`done` message brings a new summary; the folded messages stay listed below it.

The instructions of the separate request are a config value
(`VOICEDM_SUMMARY_PROMPT`); the instruction in the chat and how many messages stay
are settings of each session; the budget follows each session's context size.

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Page (static files; the browser re-checks them on every load, so an update shows up at once) |
| `GET` | `/api/models` | Installed models of each Ollama server: `[{"server": name, "models": [{"name", "size", "parameter_size", "quantization_level", "family", "capabilities", "loaded", "reasoned"}], "error": null or reason}]` (`size` in bytes, null when unknown, as are the three texts; `capabilities` a list, empty when unknown; see "Settings and mid-call changes") |
| `GET` | `/api/voices` | Voices of one Chatterbox server (`?server=NAME`; by default the first; 404 for a server not configured) |
| `GET` | `/api/sessions` | List sessions, each with `message_count`, `in_call` and `kept` (long enough never to be deleted for not being used; false while no session is deleted for that) |
| `POST` | `/api/sessions` | New session (copies the current settings; body `{"copy_from": id}` optional) |
| `GET` | `/api/sessions/{id}` | Session with settings and messages |
| `GET` | `/api/sessions/{id}/context` | What the session's context size comes to: `{"context_size": choice (-1 for Max), "tokens": what its requests send (during a call on it, the call's own number), "limit": the model's largest context or null, "problem": why it could not be found or null, "window": what they really get, "usage": the session's `context_usage` with `compacted`, or null before a reply was counted}` (asks the model's server `/api/show`, loads nothing; see Max context size and How full the context is) |
| `GET` | `/api/memory` | Memory in use: `{"servers": [{"server": name, "models": [{"name", "size", "vram", "context", "expires_in"}], "error": null or reason}], "host": {"total", "available", "process"}}` (bytes; see "Memory in use") |
| `POST` | `/api/models/unload` | Unload every model each Ollama server has loaded (its `/api/ps`), also those other programs loaded: `[{"server": name, "unloaded": [...], "error": null or reason}]` |
| `PATCH` | `/api/sessions/{id}` | Change model (with its `ollama_server`), `chatterbox_server` (see Several Chatterbox servers), `context_size`, `keep_alive`, `vad_stop_ms`, `vad_level` (`normal`, `lower` or `lowest`), `stt_engine` (from the next call), `noise_filter` (a boolean; at once), `silence_timeout`, `reasoning`, voice, system prompt, `expressions`, `sound_tags`, `sound_tag_prompt` (at most 2000 characters; null, empty or the built-in text is stored as null, the built-in one), `silence_message` (the same rules), `prompt_id` (the saved prompt the text belongs to; null for none, and a deleted one is stored as null) or `name` (at most 100 characters, whitespace tidied; null or empty clears it). Sessions come with `name` and `title` (the name, else the last message), `sound_tag_prompt_effective` (the instruction in use) and `sound_tag_prompt_default`, and `silence_message_effective` and `silence_message_default`; `compaction` (`separate` or `chat`), `compaction_keep` (-1, 0, 2, 4, 6, 8, 10, 16 or 20) and `compaction_prompt` (the rules of `sound_tag_prompt`), with `compaction_prompt_effective` and `compaction_prompt_default`, and `compacting` (a compaction asked for without a call runs on it) |
| `GET` | `/api/prompts` | Saved prompts, by name: `[{"id", "name", "text", "created_at", "updated_at"}]` |
| `POST` | `/api/prompts` | Save a prompt: `{"name": ..., "text": ...}`; 201 with the prompt, 409 if the name is taken |
| `PATCH` | `/api/prompts/{id}` | Change a saved prompt's `name` and/or `text`; 409 if the name is taken |
| `DELETE` | `/api/prompts/{id}` | Delete a saved prompt (204) |
| `POST` | `/api/sessions/{id}/compact` | Compact now (see Memory): during a call 202 `{"state": "started"}`, and the call tells how it goes; without one 200 `{"state": "done", "summary", "summary_upto", "folded", "kept"}` once stored; 409 with a plain-words `detail` for too little to compact, one running already, the call still starting, or a call that started meanwhile; 502 when the model failed |
| `POST` | `/api/sessions/{id}/messages` | A message typed during a call: `{"text": ...}` goes to the call running on the session as the user's turn (see Typed messages); 204, 409 if no call runs on it, 422 for text that is empty after trimming or over 2000 characters |
| `POST` | `/api/sessions/{id}/photos` | A photo sent during a call (the body: a JPEG or PNG, at most 10 MB): the photo model describes it and the call takes the description as the user's turn (see Photos); `{"description": ...}`, 409 if no call runs on it or no photo model is chosen, 413, 415, 502 when it could not be described. `?continuous=true`: taken by itself in continuous mode, and wrapped as the camera's view now (see Continuous photos) |
| `GET` | `/api/app-settings` | Settings of the app as a whole: `{"name_sessions": true or false, "tools": true or false, "random_messages": true or false, "random_placement": "before" or "after"}` |
| `PATCH` | `/api/app-settings` | Change them: `name_sessions`, `tools` and `random_messages` (booleans, else 422) and `random_placement` (`before` or `after`, else 422); turning `name_sessions` off stops a title being written |
| `GET` | `/api/tools` | The tools, by name: `[{"id", "name", "description", "method", "url", "parameters": [{"name", "type", "description", "required"}], "headers": [{"name", "set"}], "enabled"}]`; a header's value is never given (see Tools) |
| `POST` | `/api/tools` | Add a tool: those fields, `headers` as `[{"name", "value"}]`; 201 with the tool, 422 with a plain-words `detail` for one that cannot be saved, 409 for a name in use or 50 tools already |
| `PATCH` | `/api/tools/{id}` | Change some of its fields; in `headers`, a header without a value (or a blank one) keeps the stored value, and one left out is removed. 422, 409 as above, 404 |
| `DELETE` | `/api/tools/{id}` | Remove a tool (204) |
| `POST` | `/api/tools/try` | Try a tool as it stands in the page, saved or not: `{"tool": {...}, "id": optional, "arguments": {...}}`; with `id`, blank header values are the saved ones. The server makes the real request and answers `{"outcome", "status", "ms", "result", "cut", "method", "url"}`: `result` is the text the model would get, `outcome` one of `ok`, `error`, `failed`, `refused`, `not-run` |
| `GET` | `/api/random-groups` | The groups of random messages, by name: `[{"id", "name", "chance", "messages": ["..."], "enabled"}]` (see Random messages) |
| `POST` | `/api/random-groups` | Add a group: `name`, `chance` (a whole number from 0 to 100), `messages` (at least one that is not blank; blank ones are dropped) and `enabled` (true if left out); 201 with the group, 422 with a plain-words `detail` for one that cannot be saved, 409 for a name in use or 50 groups already |
| `PATCH` | `/api/random-groups/{id}` | Change some of its fields; 422, 409 as above, 404 |
| `DELETE` | `/api/random-groups/{id}` | Remove a group (204); messages already sent stay |
| `GET` | `/api/photo-settings` | `{"model", "server", "prompt", "prompt_effective", "prompt_default", "keep_alive", "keep_alives", "reasoning", "wording", "wording_effective", "wording_default", "camera_wording", "camera_wording_effective", "camera_wording_default", "max_bytes"}` (model and server null for none, prompt and wordings null for the built-in one; `keep_alives` the times that can be chosen) |
| `PATCH` | `/api/photo-settings` | Choose the photo model (`model` with its `server`; a model without `vision` is refused with 422, as is an unknown server or model; `model: null` for none), the `prompt` (at most 2000 characters; null, empty or the built-in text is stored as null), `keep_alive` (one of 0, 300, 1800, 7200, 28800 and -1, else 422), `reasoning` (`default`, `on` or `off`, else 422), and `wording` and `camera_wording` (each with `{description}` exactly once, else 422 with the reason; at most 2000 characters; null, empty or the built-in text is stored as null). A refused field leaves all of the change unsaved |
| `POST` | `/api/offer` | WebRTC offer/answer for a call on a session (`session_id` in the body) |
| `GET` | `/api/health` | Liveness, plus reachability of Ollama and of each Ollama server, the running call (`call`), the session being named after a call (`naming`: `{"session_id": ...}` or null), the speech recognisers offered (`stt_engines`) and whether noise suppression is (`noise_filter`); `chatterbox_servers` names each Chatterbox server, and with `?chatterbox=true` says whether each answers (and `upstreams.chatterbox` whether any does; else null) |

Only one call runs at a time. A second offer while a call is active gets HTTP 409 with
`{"detail": {"message": ..., "session_id": ..., "title": ...}}` (the title of the
session that call is on); the slot is claimed atomically and released however the
call ends (including setup failures and offers that fail). An offer may name the call
it `replaces` (the page's own dropped call), which is ended first, or say
`take_over: true` to end whatever call runs and start this one (see Taking over a
call); an offer or reconnect whose call was taken over gets 409 with `taken_over:
true`. Sessions carry `in_call` while a call runs on them, and `/api/health` reports
`call` (`{"session_id": ...}` or null). `/api/health` also has `upstreams.ollama`,
true while at least one Ollama server answers, and `ollama_servers` with each server's
answer by name (the page warns about the one its session uses), and `tools`, whether
the server offers tools at all (`VOICEDM_TOOLS`; with it off every `/api/tools` route
answers 404). `PATCH` validates its
fields (422 for unknown fields, nulls, an empty model or voice, a `context_size` that
is not one of 4096, 8192, 16384, 32768, 65536, 131072 and -1 (Max), a `keep_alive` that is not
one of 300, 1800, 7200, 28800 and -1, a `vad_stop_ms` that is not one of 200, 400,
600, 800 and 1000, a `vad_level` that is not one of `normal`, `lower` and `lowest`, a `silence_timeout` that is not one of 0, 15, 30, 60, 120 and 300,
a `reasoning` that is not one of `default`, `on` and `off`,
an `stt_engine` that the server does not offer, `noise_filter: true` on a server
without RNNoise, an `ollama_server` or `chatterbox_server` that is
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

- Start: the page asks for the models, the saved prompts, the server's health and the
  photo settings at the same time, then for the sessions, then for one of them.
  Until each is there, the session list says "Loading sessions…", the transcript
  "Loading the conversation…" and the state "Loading…"; all three are in
  `index.html`, so they show before the script runs. They appear only after 0.3
  seconds, so a quick start does not flash them. Call, Settings, New session and the
  title cannot be pressed until a session is there. After 15 seconds the transcript
  says that the server is slow to answer, with "Reload the page". If the sessions
  cannot be loaded, the list says "Not loaded", a notice gives the reason, and the
  transcript has a "Try again" button that does the whole start again; if the script
  itself does not arrive, the page says so and offers a reload.
- Later loading: a session opened from the list (or a new one) that takes longer than
  0.3 seconds shows "Loading…" as the state, and the last conversation stays until it
  is there. In Settings, the saved prompts, the voices, the tools and the
  groups of random messages say that they are
  loading, or why they could not be, instead of looking empty, and "Name sessions by
  themselves" and "Send random messages" cannot be switched before their setting is
  known.
- Session list, new session. The session's title (its name, else its last message,
  silences and random messages left out) shows in the top bar, "Untitled session" while it has neither.
  During a call the server sends `{"type": "saved"}` after storing each message, and the
  page reloads the session list and the title from it.
  Each entry in the list says how many messages it has and when it was last used,
  "kept" when it is long enough never to be deleted for not being used (`kept` from
  the API; its tooltip says why), and "in a call" while one runs on it. When the
  session shown has been deleted for not being used, a notice says so and the page
  moves on to another.
- Pressing the title renames the session: it turns into a text field with the name (or
  the title as a hint); Enter or leaving the field saves it, Escape leaves it as it
  was, and an empty name clears it. A failure shows as a notice.
- A name the model gives after a call reaches the page without a reload: when a call
  of its own ends on a session without a name, the page checks `/api/health` every two
  seconds (instead of every thirty) while the server still shows that call or names
  that session (`naming`), then reloads the session list and the title once. A name
  given to a session called from another device shows with the next reload of the list.
- "Name sessions by themselves", in the Sessions section of Settings, turns naming
  on or off for the whole app (`/api/app-settings`), read again
  each time Settings opens.
- The Tools section of Settings (see Tools; for every session, and read again each
  time Settings opens): "Use tools" at the top, a switch (`role="switch"`) for all of
  them that leaves each tool's own switch as it is; under it, in the warning colour,
  "This session's model, …, cannot use tools: it is given none." when the session's
  model lists its capabilities without `tools`. Then the list: a row per tool, sorted
  by name, with its name, a line with its method and host ("GET · example.com"), and
  its own switch; a switch applies at once and the note under the heading says so
  ("Saved: get_weather off from the next reply."). With "Use tools" off the rows are
  dimmed but can still be switched. "Add a tool" comes after the list; an empty list
  says in two lines what a tool is instead. Two notes end the section: a change makes
  the next reply read the whole conversation again once, and the model reads a tool's
  answer like anything else it is told, so only tools whose answers can be trusted
  belong there. A server with `VOICEDM_TOOLS=off` shows only that tools are off there.

  Each row has the tool's name, its description on one line and "GET · host". While
  there is no tool, "Add a tool" is the primary button.

  A row (or "Add a tool") opens the tool's screen in place of the list, inside the
  section, with its own Back ("‹ Tools") and the tool's name as its heading (the focus
  moves to it); on a phone the top Back of the sheet is hidden meanwhile, so there is
  one Back at a time. (A new tool on a wider screen starts in its name field.) The
  screen has the name (spaces become underscores), "What it does" (the description),
  the method and the address, Parameters (a row each: name, type Text / Number / Yes
  or no, "What it is, for the model", where its value goes in the request, Required,
  Remove; "Add a parameter"), Headers (a row each: name, a value typed hidden, Remove;
  a header with a saved value shows "Saved; blank keeps it" and an empty field, as the
  API never gives a value back), the tool's own switch, Try it and "Remove this tool".
  A parameter in the URL is always required, so its box is ticked and cannot be
  changed. A row added and left empty does not count.

  What is wrong with a field shows under it once the field is left, and follows what
  is typed; a name in braces in the URL that is not a parameter yet comes with a
  button that adds it. The page checks what a person runs into; the server has the
  last word, and its reason shows above Save. Enter goes to the next field (in Try it,
  it tries), Ctrl+Enter or Cmd+Enter saves.

  Save is in a bar that stays at the bottom of the section however long the screen
  is, with "Changes not saved" above it while there are any. Pressed with something
  wrong it shows every problem and goes to the first; otherwise it stores the tool
  and goes back to the list, the focus on the tool's row (tinted for a moment), and
  the line at the top says whether the model can use the tool now ("Use tools" or the
  tool itself may be off). What was typed while it was being saved keeps the screen
  open. Remove asks first ("Remove “get_weather”?", Keep it / Remove).

  A tool is stored only by Save, so no way out drops changes without asking "Leave
  without saving?" (Keep editing / Discard changes): Back, Escape, and closing
  Settings with Done or a tap beside it, also from another section, where "Keep
  editing" shows the tool again. A browser lets a page hold a dialog open only so
  many times; when it closes Settings all the same, the question comes after, and
  "Keep editing" opens Settings on the tool. Showing another section keeps the screen
  as it was typed, and leaving the page asks the browser's own question. The
  questions are a small dialog of their own over Settings (a sheet on a phone), its
  Cancel button focused.

  Try it has a field for each parameter of the tool as it stands on the screen (a
  select for yes or no), saved or not, and makes the request from the server as the
  model would (`POST /api/tools/try`, with the tool's id so that its saved headers
  are used): it shows how it went ("Answered · HTTP 200 · 0.21 s", in green, or the
  outcome in red), the method and URL asked, and what the model would get (JSON
  indented, to be read), kept whole in a box that scrolls when long, with a line when it was cut short.
- The Random messages section of Settings (see Random messages; for every session, and
  read again each time Settings opens) is built as the Tools section is, with the same
  code (`sectionEditor`, `listRow`): "Send random messages", a switch for all of them;
  "Where it goes" (right before what you say, or right after), also at once; a row per
  group with its name, its first message, its chance and number of messages ("10% · 3
  messages") and its own switch; and "Add a group". A row opens the group's screen:
  the name, the chance, a field per message (Remove on each, "Add a message"), the
  group's switch and "Remove this group". Everything said of a tool's screen above
  goes for it: the problem under its field (a name, a chance from 0 to 100, at least
  one message, nothing left blank), Save in sight with "Changes not saved" above it,
  Enter and Ctrl+Enter (Enter in a message is a line break, sent as a space), and no
  way out that drops changes without asking. Saving says whether the group can come up
  now (the group or the whole feature may be off, or its chance 0).
- A random message in the transcript: on the user's side, as it went to the model as
  theirs, but quiet, with a dashed outline and "Random message · Surprises" above it.
  It shows as soon as the server tells of it, right before or after the bubble with
  the user's words, and at the same place after a reload.
- A tool call in the transcript: a small item on the bot's side between the bot's
  words before the call and after it (the bubble is split there), with a wrench, the
  tool's name and how it went ("Asking…", pulsing, while it runs; "Answered", "No
  answer", "Interrupted"…, in the warning colour when it did not answer). It is a
  button (`aria-haspopup="dialog"`, named "Tool get_weather: Answered") that opens
  a dialog with how it went, what it was asked with (the arguments as indented JSON)
  and what the model got. During a call the items come from the server's `tool`
  messages, in order with the reply's text; after a reload, from the stored
  messages, the same way. While the reply waits for a tool the status says "Using
  get_weather…" (or "Speaking (using get_weather)" while the words before it are
  still being spoken), and the bubble after the item shows the dots of a reply to
  come. A reply cut off while its tool runs marks the item "Interrupted", as it is
  stored; such a reply does not go on in place after a cough, as one without a tool
  does: what the model says next is a new bubble.
- Model, voice, context size, system prompt, "voice actions as sounds" and "ask the
  model for sound tags" controls for
  the current session, in a Settings panel over the chat (a modal `<dialog>`): a
  button in the top bar opens it (with the model and voice as its summary on wider
  screens), and Done, Escape or a tap beside it closes it. On a phone it is a sheet
  from the bottom; on a wider screen a centred dialog. It is closed when the page
  loads and can be used during a call. Its controls are in sections:

  | Section | What is in it |
  |---|---|
  | Prompt | the system prompt and the saved prompts |
  | Model | the model and its server ("Change"), context size, keep-alive, reasoning |
  | Photos | for every session: the photo model, how long it stays loaded, the photo prompt, the words the bot gets a description in |
  | Voice | the voice, "voice actions as sounds", "ask the model for sound tags" with its instruction in a text field under it |
  | Listening | speech recognition, noise suppression (shown off and not to be ticked where the server has no RNNoise), the pause that ends what you said, the voices it listens to (the speech detection level, with a hint for the level picked), "Automatic microphone level" (of the browser: see Automatic microphone level), "Headset button mutes the microphone" (a setting of the browser, not the session: see Headset button) |
  | Silence | "When you say nothing", and under it "Said to the model for you", the message a silence sends |
  | Random messages | for every session: "Send random messages", where one goes, the list of groups with a switch each, and a group's screen (see above) |
  | Compaction | the earlier conversation's compaction (see below) |
  | Sessions | for every session: "Name sessions by themselves" |
  | Tools | for every session: "Use tools", the list of tools with a switch each, and a tool's screen (see below) |
  | Server memory | the unload button, how full the session's context is and the memory in use |

  A section that mixes settings of different reach says so (Photos: "For every
  session, not only this one"; naming sessions: "For every session"; the headset
  setting: "Set for this browser only").

  On a wider screen (over 720 px) the list of sections runs down the left side of the
  dialog and the section shown is beside it; the dialog keeps one size whichever is
  shown (56 rem wide at most, 42 rem high, less on a smaller window), and the list
  and the section each scroll by themselves. The list is a proper vertical tab list
  (`tablist` with `aria-orientation="vertical"`, `tab`, `tabpanel`): Up and Down move
  between the sections (round the ends), Home and End go to the first and last, and
  only the selected tab is in the Tab order; the one shown has a tint and a mark in
  the accent colour. Each section has a small icon before its name, in the list on
  both layouts and in a section's heading on a phone: inline SVG drawn as the page's
  other icons are (24 units, a round stroke of 2 in `currentColor`, shown at 20 px),
  so it takes the name's colour in every state and theme, and hidden from screen
  readers (`aria-hidden`, not focusable), so the names are unchanged. Prompt a page
  of text, Model a chip, Photos a picture, Voice a speaker, Listening a microphone,
  Silence an hourglass, Random messages a die, Compaction arrows pressing inwards, Sessions two speech
  bubbles, Tools a wrench, Server memory a server rack.

  On a phone (720 px or narrower) Settings opens on the list of sections, the
  "main settings": a row per section with its name and, under it, one muted line on
  its state where there is something worth showing: the saved prompt's name (else the
  first line of the prompt, or "None"), the model's short name and context size
  ("stub-model · 8k context", "stub-model · Max context (32k)"), the photo model or "None", the voice, the speech
  recognition and pause ("Whisper · 0.2 s pause", with "· not far voices" or "· close voice
  only" for a detection level other than normal and "· noise filter" when noise
  suppression is on), "Off" or "After 30 seconds" for
  the silence timer, how the summary is written ("Compacting…" while one runs),
  whether sessions are named by themselves, and how many tools and groups of random
  messages are on ("2 on", "None on", "None", "Off", or, for the tools, "Off on this
  server"); nothing for Server memory, whose figures are read only while it is shown. A row
  opens its section in the whole sheet, with Back at the top left and the section's
  name as the heading, the focus on that heading; Back, and Escape, go back to the
  list with the focus on the section's row, and from the list Escape closes Settings.
  Chrome on Android (120 and later) sends the system's back gesture to an open dialog
  as Escape, so there it goes back to the list and then closes Settings; the page adds
  no history entries for it (other browsers leave the back gesture as it was: it
  leaves the page or does nothing for the dialog). A browser stops letting a page
  keep a dialog open this way after a few in a row with no press or key in between
  (Chromium: the third), and Settings then closes. On the phone the rows are plain buttons described by
  their state line, and a section plain content under its heading: the tab roles are
  only set on a wider screen, where the list and the section are seen together.

  Settings opens on the section used last, remembered in `localStorage` (the key the
  tabs used, `voicedm-settings-tab`; the former Speech and Sounds tabs open Voice; if
  storage is blocked, only until the page is loaded again); on a phone it opens on
  the list instead, as the list shows each section's state and every section is one
  press away, but the section used last is still the one a wider screen shows. A
  page that changes layout while Settings is open (a phone turned, a window resized)
  keeps a section that has the focus in sight. Other parts of the page open Settings
  at a section (`openSettingsAt`): the notice that no photo model is chosen opens
  Photos, on a phone too, with the focus on the photo model. The outcome note shows
  under the heading, across the dialog. Every control applies at once; the system prompt is
  stored when the field loses focus, its section is left or the panel closes, if it
  changed, and so are the sound tag instruction and the silence message. Those two
  fields share their code and look: each stays editable while its setting is off (the
  checkbox, or the timer at "Wait for me"), shown dashed and dimmed with a line under
  it saying whether it is the default or the session's own text and whether it is
  used; Reset to default is offered while it is not the default. Text that could not be stored stays in the field, with the reason, and is
  tried again the next time. With several Ollama servers the server comes first in the
  settings summary: `server · model · voice`. The server is shown by its host without
  the port (`gpu.example.lan`), or as host and port for servers that share a host;
  warnings use the full name. With one server the summary has no server label.
- The model, at the top of the Model section: a row with the session's model (the name,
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
  heading says "Saved." or why not), and the screen closes with the focus back on Change.
  Rows are at least 44 pixels tall, 52 on a phone.
- The context size is a select (4k to 128k, then Max) under the model, with a hint that larger sizes need
  more memory and are slower and that a change reloads the model; on a wider screen
  the hint sits beside the select. Max shows the number it comes to for the session's
  model ("Max (32,768 tokens)", or "Max (not found, 4k used)"), asked of
  `/api/sessions/{id}/context` whenever the session, its model or server, its choice
  or a call on it changes, and each time the Model section comes into sight. Chosen,
  its hint says what Max is, the number for this model, why it could not be found if
  so, and in plain words that a large context takes memory whether it is used or not,
  that a model's largest is often more than fits on the graphics card, and that the
  server then runs part of it on the CPU and replies get much slower, or it does not
  load at all. A fixed size larger than the model's limit says that the model gets no
  more. Under the select, in the warning colour, a line shows when the session's model
  (on its server) is loaded now and not wholly on the graphics card, whatever the
  size: "Loaded now with 32,768 tokens of context: 2.3 GB, only 40% of it on the
  graphics card (0.9 GB on the graphics card, 1.4 GB in RAM)…", or all in RAM; it
  comes from the readings of Server memory (`/api/memory`), which are taken while
  Model is in sight too, every 10 seconds. Under it, "Keep the model loaded" (5 minutes, 30
  minutes, 2 hours, 8 hours, no limit) with the note that the model and its cache stay
  in the server's memory for this long after the last reply. In Server memory, an
  "Unload all models" button with a one-line note on what it does (no confirmation). The button is
  disabled while its request runs; the outcome shows under it in plain words (what was
  unloaded, and from which server when there are several; "Nothing was loaded."; or
  why a server failed, in red), and during a call that the next reply loads the model
  again.
- The earlier conversation, in the Compaction section: "Compact now" with a
  one-line note on what it does, and under it a note in plain words: "Compacting…"
  while one runs (in the call, asked for here, or without a call from another page),
  then what it did ("Compacted: 6 messages went into the summary, and the newest 4
  stay word for word."), why there was nothing to do (not in red), or "Could not
  compact:" and why (in red). The button is disabled while one runs. The note also
  tells of folds the call makes by itself. Then "How the summary is written" ("In a
  request of its own" or "At the end of the chat", with one sentence on what each
  does and costs beside it), "Messages that stay word for word" ("About the newer
  half", "None", "The last 2" … "The last 20") and "Asked at the end of the chat",
  the instruction for a summary in the chat, a text field that works as the sound
  tag instruction and the silence message do (stored on leaving it, the section or
  Settings; dimmed while the summary is written in a request of its own; Reset to
  default).
- How full the session's context is, the first box under "Memory in use" in Server
  memory: the share used ("23%"), a meter, "1,888 of 8,192 tokens used", and what that
  is and as of when: "As of the last finished reply (just now): 1,830 tokens read and 58
  written…", or "Last known, from the last finished reply" without a call. It adds when
  the conversation was compacted since, when another model counted it, and when the
  context had another size then. The meter (`role="meter"`, with its value in words) does
  not move by itself, and takes the warning colour from 90%. Before a reply was counted
  it says so, with the size of the context; "Checking…" until the first answer, and in
  red why it could not be checked. It is read with the memory in use (below) and shown
  anew after each reply of the call. Only the session shown has one: the counts of others
  say nothing of the memory in use.
- Memory in use, in Server memory under the heading "Models in memory" and the unload
  button, with a Refresh button: a box per Ollama
  server (labelled "Ollama", or "Ollama on" and the server label when there are
  several), listing each loaded model with the memory it holds, whether it is on the
  graphics card, in RAM or split between them, its context size and how long until it
  is unloaded, and the server's total; "Nothing loaded." or the server's error in red
  otherwise. Then a box for the machine voicedm runs on (RAM free of total, and
  voicedm's own memory), and a note that Ollama does not report its own machine's RAM.
  Sizes are in GB (1024³ bytes, as system monitors show RAM) with one decimal. It is
  read only while Server memory is in sight: when it is shown (Settings opening on it
  on a wider screen, or a switch to it), on Refresh, every 10 seconds (not while the page is hidden, and
  not after a switch to another section, going back to the list on a phone, or closing), and right after "Unload all models"
  and again 2 seconds later, as Ollama can take a moment to let a model go. A new
  reading waits while a press in the panel is held, like the note under the heading, so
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
  "Saved." note under the heading would push the buttons down between press and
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
- Mute toggle. With "Headset button mutes the microphone" on, a headset's play/pause
  button (or a media key) toggles it too: see Headset button.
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
- Photo: a button beside Type, there only during a call, opens the camera view (see
  The camera), with zoom and, with Continuous switched on, a photo taken by itself
  after each reply (see Continuous photos); there is no file picker. With no photo model chosen it says so in a
  notice whose link opens Settings at the choice. The shutter sends the photo; the
  transcript shows it as one small item, never the description itself: the picture's
  thumbnail while the page still has it (a camera sign otherwise, as after a reload),
  "Photo" and a short state. While it is looked at the state reads "Looking at the
  photo…" and the item cannot be pressed; once described it reads "Read the
  description" and the item is a button (named "Photo: read the description" for a
  screen reader) that opens a dialog with the picture, larger, and the description
  (the description alone, not the sentence the call wraps it in). Close, Escape and a
  press beside the dialog close it, and the focus goes back to the item; on a phone it
  is a sheet from the bottom that scrolls when the description is long. A stored photo,
  or one older than the last 20, has no picture: the dialog then shows the
  description with a line saying the page keeps only the last 20 pictures, and only
  while it is open. A photo that could not be described stays an
  item that cannot be pressed, with "Not described:" and the reason under it in the
  transcript. A photo taken while the bot speaks leaves its reply going: the reply ends
  when the description arrives, as one the user talks over, and the photo comes after
  it. The title made from a photo is unchanged ("Photo: " and the start of the
  description, cut to about 60 characters at a word as any title). Settings has a
  Photos section, for every session: the photo model (the models that can see, by
  server, or none), what that choice costs on the model server for the session shown,
  whether the photo model reasons first (Model default, On or Off, as for the chat
  model), how long it stays loaded, the photo prompt, and what the bot is told with
  each photo and with each photo taken by itself, each with Reset and a hint that says
  it goes to the bot (not the photo model), where the description goes, and that a
  change applies from the next photo.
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
  runs elsewhere (another tab or device; the check is then every 5 s, so the notice
  goes soon after that call ends, such as the page's own call before a reload, which
  the server lets go of only after a moment; pressing Call asks whether to take that
  call over, see Taking over a call), explains a missing or denied microphone, and
  says when the model got less context than the session asks for, and when a call's
  Max had to use the fallback (`{"type": "notice", "key": "context-max"}`).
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
which is what makes barge-in work on a phone speaker. The server's own noise
suppression (see Noise suppression) is a separate setting, after these.

### Automatic microphone level

"Automatic microphone level" (Settings, Listening; on by default) is the browser's
`autoGainControl` on the mic track. It is a matter of the browser and the microphone,
not of the conversation, so like the headset button it is kept per browser in
`localStorage` (`voicedm-auto-gain`, stored only as `off`; on where nothing is
stored or storage fails). Every place that opens the microphone asks for it through
`micAudio()`: the call (`call`) and a microphone taken again after the camera
(`recoverMic`); muting only switches the track's `enabled` and leaves it alone.

Automatic gain brings a quiet, distant voice up towards the level of a close one. That
undoes the stricter speech detection levels, which tell voices apart by loudness at
the microphone: with it simulated, every level let all distant voices through (see
Speech detection). So their hints say they work best with it off and the microphone
close to the mouth, and its own hint says to turn it off when voices around keep
cutting in. On stays the default: it is what every call had, and it keeps a quiet
or distant microphone usable at the normal level.

A change during a call goes to the running track with `applyConstraints(micAudio())`.
Whether a browser can change automatic gain on a running microphone differs; the page
reads `getSettings().autoGainControl` afterwards and says "applies now" when it took
and "applies from the next call" when it did not (or the browser does not report it).

### Headset button

"Headset button mutes the microphone" (Settings, Listening): during a call, a press of a
headset's play/pause button mutes the microphone, and the next one unmutes it, the
same mute as the Mute button and shown on it. A web page cannot read a headset's
button; what it can get is the browser's media controls through the Media Session
API, and only while the browser counts the page as the media playing. So it works
where the phone passes the button to the browser as play/pause and the browser
passes that to the page, which depends on the phone, the browser and the headset
(below). The text under the checkbox says so in one sentence.

- Off by default, kept per browser in `localStorage` (`voicedm-headset-mute`), like
  the Settings section last shown: it is about this phone and headset, not the conversation. Off,
  because while it is on, a call makes the page a media player for the system: in
  Chrome a media notification and lock-screen player for the call, the media keys of
  a desktop keyboard go to the page instead of another player, and other media apps
  lose the button. Without it nothing of this happens; a call is as before.
- During a call with it on, the page sets handlers for `play`, `pause` and
  `togglemicrophone`. `play` and `pause` both toggle, as a browser may send either
  for the one button: Chrome sends `pause` for every press, as its playback state
  comes from its players, not from the page's `playbackState`.
  `togglemicrophone` with `isActivating` (Safari passes it when it mutes or unmutes
  the capture itself) follows it; without it, it toggles.
- Each press gives a short sound, as the person is not looking at the screen: two
  falling notes (660, 440 Hz) for muted, two rising (440, 660 Hz) for unmuted, each
  80 ms, from a Web Audio `AudioContext` (the page had no sounds of its own before).
  The microphone is muted before the "muted" sound and unmuted only once the
  "unmuted" sound has left the browser (its end, plus the context's output latency,
  plus 100 ms), so the call hears neither and the server cannot take it for speech or
  barge-in. Echo cancellation is not relied on. The context is made while the press
  on Call (or on the setting during a call) is handled, as Safari asks, and is
  suspended 2 seconds after each sound and closed at the end of the call. A sound
  that cannot start within half a second is left out; the mute still happens.
- The system (lock screen, media notification, desktop media controls) shows only
  "voicedm" as the title, "Microphone muted" under it while muted (nothing while
  not), and the page's icon (`icon.svg`, which Chrome on Linux was seen to take),
  and `playbackState` "paused" while muted. Nothing of the session or the
  conversation is in it: the session's title is its last message, and a lock screen
  is seen by anyone near the phone.
- Chrome leaves a call's own audio out: the `<audio>` playing the WebRTC stream is a
  "one-shot" player there, which the media keys and notification do not control
  (seen in a check here: a call with the setting off is not offered to the system's
  media controls at all). So in Chrome, Firefox and any browser other than Safari, a
  silent WAV (10 seconds, 8 kHz, 8-bit, made in the page, about 80 KB) plays in a
  loop while the call lasts. Chrome counts a media element longer than 5 seconds as
  controllable. Its cost: the media notification and lock-screen player, an extra
  audio output stream (silence, so nothing for echo cancellation to remove), and the
  battery of a stream playing zeros. Safari counts a WebRTC stream in an `<audio>`
  as media (since 16.2) and gets no silent sound; every browser on iOS is WebKit and
  is told apart by `navigator.vendor`.
- The call's audio keeps playing whatever a browser does with a press: with handlers
  set, Chrome sends the action to the page and pauses nothing, and should the call's
  `<audio>` or the silence be paused anyway, the page plays it again.
- Everything goes at the end of the call (any end: hang-up, server end, a failed
  reconnect) or when the setting is turned off: the handlers are removed, metadata
  and playback state cleared, the silent element stopped and emptied, the
  `AudioContext` closed. A press handled after that does nothing.

What reaches the page, by platform (from documentation and the browsers' and
Android's source; not tried on a phone here):

- Chrome on Android, wired headset (3.5 mm or USB with a button): likely works. The
  button is `KEYCODE_HEADSETHOOK`; Android gives it to the media session of the app
  that played audio last ([MediaSessionService], [AudioPlayerStateMonitor]), which
  during a call is Chrome, and Chrome gives it to the page's handler once the page's
  session is controllable (the silent sound) ([media_session_impl.cc]). A double
  press may be taken as "next track" (nothing here), and a long press starts the
  voice assistant. With the screen on and Chrome in front, Android hands
  the key to Chrome's window first, and what Chrome does with it there is not
  documented.
- Chrome on Android, Bluetooth headset: does not work, and nothing in a page can
  change it. A page that opens the microphone with echo cancellation (as this one
  must, for barge-in on a speaker) makes Chrome put Android in communication mode
  ([audio_manager_android.cc]), which moves a Bluetooth headset to its call profile
  (HFP, through Android's "virtual call", [BtHelper.java]), and Android then tells the
  headset a call is active ([HeadsetStateMachine.java], `+CIND` call=1). A headset's
  button in a call sends hang-up (`AT+CHUP`), and Android ends the virtual call: it
  closes the headset's call audio ([HeadsetSystemInterface.java]). No media key is
  sent, so the page never hears of it, and the headset's audio may drop to the phone
  until the next call. Others report the same ("while SCO is up, the Bluetooth stack
  drops the headset's media buttons", [Flashcards #120]). Some headsets send a media
  key instead; then it works as for a wired one.
- Safari on iOS (and every iOS browser), AirPods, EarPods or another headset: may
  work, unconfirmed. Safari counts the call's audio as Now Playing and passes remote
  commands to the page's handlers. While the microphone is open, iOS (17 and later)
  can treat an AirPods press as the system's mute gesture; WebKit listens for it
  ([CoreAudioCaptureUnit.mm], `AVAudioApplication`), mutes the capture itself and
  calls the page's `togglemicrophone` with `isActivating` ([Document.cpp],
  [WebPageProxy.cpp]), which the page follows. But WebKit only listens when its
  embedder turns on `UseMicrophoneMuteStatusAPI` (off by default,
  [UnifiedWebPreferences.yaml]); a WebKit change says Safari on macOS does
  ([WebKit 289600@main]); for iOS nothing public says. So on an iPhone a press is
  either play/pause (handled), the mute gesture with `togglemicrophone` (handled), or
  nothing at all. Taking AirPods out may send pause, which then mutes.
- Firefox on Android: it has the Media Session API and gets the silent sound as
  Chrome does. Not looked into further.
- Desktop: with the setting on, a keyboard's play/pause key or the desktop's media
  controls toggle the mute (checked in Chromium on Linux).
- `togglemicrophone` is not the headset button on most systems. Chrome sends it from
  the microphone button of its video-conferencing controls (Picture-in-Picture)
  ([Chrome intent to ship]); Safari sends it when it mutes or unmutes the capture
  itself (its own mute control, the AirPods gesture where enabled). The page does
  not call `setMicrophoneActive`: in Safari that mutes the capture at the browser's
  level, and unmuting that way can need a tap.
- An option not taken: opening the microphone without echo cancellation and noise
  suppression keeps Chrome out of communication mode, so a Bluetooth headset stays in
  its media profile (and sends play/pause) and better sound. It would use the phone's
  microphone rather than the headset's and lose echo cancellation on a speaker.

Checked here, in Chromium 159 against a local server with fake upstreams and a fake
pipeline sending a tone: with the setting off a call sets no handlers and plays no
silence, and is not offered to the system's media controls; on, the three handlers
are set, the silence loops, and the metadata and playback state are as above; a
handler call mutes at once (button "Unmute"), the falling notes play with the
microphone already off, the next press plays the rising notes with the microphone
off until they have ended, then unmutes; `togglemicrophone` follows `isActivating`;
the call's audio keeps playing (and is played again if paused); hang-up removes the
handlers, metadata, silence and `AudioContext`, and a late press does nothing;
turning the setting off or on during a call takes effect at once. In a headful
Chromium on Linux, presses sent through the desktop's media controls (MPRIS over
D-Bus: PlayPause, Pause, Play) went the browser's own way to the page and toggled the
mute as above, with the call's audio playing on. A media key sent through the
DevTools protocol reaches the page as a key event, not the media session, so it does
nothing (as on a desktop: real media keys go through the browser). Not checked: any
phone, any headset, Safari, Firefox.

How to try it on a phone:

1. In Settings, Listening, turn on "Headset button mutes the microphone" (in each
   browser you use: it is kept per browser).
2. Connect the headset, start a call, and once the bot listens, press the headset's
   play/pause button once (a short press; a double press or a long one does something
   else). You should hear two falling notes, and the button on screen reads Unmute.
   Press again: two rising notes, and the bot hears you again.
3. With the screen off, do the same; then look at the lock screen or the
   notifications: a player titled "voicedm", with "Microphone muted" under it while
   muted.
4. If nothing happens: on Android, try a wired headset (Bluetooth headsets send
   "hang up" in a call: see above); check that the media notification shows during
   the call (if not, the browser does not count the page as playing; pressing its
   button should mute too); on an iPhone, try the play/pause on the lock screen. If
   the press reaches the page but no sound plays, the mute still applies (the screen
   shows it).
5. If the headset's sound moves to the phone after a press (Bluetooth on Android),
   that is Android ending its call link to the headset; turning the setting off does
   not prevent it, as it happens before the browser.

[MediaSessionService]: https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/services/core/java/com/android/server/media/MediaSessionService.java
[AudioPlayerStateMonitor]: https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/services/core/java/com/android/server/media/AudioPlayerStateMonitor.java
[media_session_impl.cc]: https://chromium.googlesource.com/chromium/src/+/refs/heads/main/content/browser/media/session/media_session_impl.cc
[audio_manager_android.cc]: https://chromium.googlesource.com/chromium/src/+/refs/heads/main/media/audio/android/audio_manager_android.cc
[BtHelper.java]: https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/services/core/java/com/android/server/audio/BtHelper.java
[HeadsetStateMachine.java]: https://android.googlesource.com/platform/packages/modules/Bluetooth/+/refs/heads/main/android/app/src/com/android/bluetooth/hfp/HeadsetStateMachine.java
[HeadsetSystemInterface.java]: https://android.googlesource.com/platform/packages/modules/Bluetooth/+/refs/heads/main/android/app/src/com/android/bluetooth/hfp/HeadsetSystemInterface.java
[Flashcards #120]: https://github.com/rmakowiecki/Flashcards/pull/120
[CoreAudioCaptureUnit.mm]: https://github.com/WebKit/WebKit/blob/main/Source/WebCore/platform/mediastream/cocoa/CoreAudioCaptureUnit.mm
[Document.cpp]: https://github.com/WebKit/WebKit/blob/main/Source/WebCore/dom/Document.cpp
[WebPageProxy.cpp]: https://github.com/WebKit/WebKit/blob/main/Source/WebKit/UIProcess/WebPageProxy.cpp
[UnifiedWebPreferences.yaml]: https://github.com/WebKit/WebKit/blob/main/Source/WTF/Scripts/Preferences/UnifiedWebPreferences.yaml
[WebKit 289600@main]: https://commits.webkit.org/289600@main
[Chrome intent to ship]: https://groups.google.com/a/chromium.org/g/blink-dev/c/sXhlwO_R9To

Other sources: the Media Session specification (https://www.w3.org/TR/mediasession/:
a headset button is a joint play/pause command; `togglemicrophone`, `isActivating`),
MDN on `setActionHandler`
(https://developer.mozilla.org/en-US/docs/Web/API/MediaSession/setActionHandler),
the discussion of WebRTC streams and media keys
(https://github.com/w3c/mediasession/issues/261: Chrome's bug closed as won't fix,
working in Safari), Safari 16.2's notes
(https://webkit.org/blog/13591/webkit-features-in-safari-16-2/), Chromium's
`web_media_player_ms.cc` (WebRTC players are one-shot) and `media_content_type.cc`
(more than 5 seconds), and Apple's AirPods mute gesture for apps
(https://developer.apple.com/videos/play/wwdc2023/10233). Reports from other projects
that a silent looping element is what makes the button reach a voice page in a phone
browser (https://github.com/hundredfoldhq/hundredfold/pull/525) were checked against
the browser's source, not taken as they are.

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
| `VOICEDM_OLLAMA_URL` | `http://localhost:11434` | Ollama base URL, or several separated by commas |
| `VOICEDM_CHATTERBOX_URL` | `http://localhost:8004` | Chatterbox TTS server base URL, or several separated by commas |
| `VOICEDM_WHISPER_MODEL` | `base.en` | faster-whisper model name, or a directory holding a converted model |
| `VOICEDM_PARAKEET` | `fp32` | Parakeet build to offer (`fp32` or `int8`), or `off` |
| `VOICEDM_DEFAULT_MODEL` | first installed model | Model for new sessions |
| `VOICEDM_DEFAULT_VOICE` | first listed voice | Voice for new sessions |
| `VOICEDM_STUN_URL` | unset | Optional STUN server |
| `VOICEDM_TTS_TIMEOUT` | `120` | Seconds; allows for a TTS cold start |
| `VOICEDM_SUMMARY_PROMPT` | built in | Instructions for writing the summary in a request of its own (the instruction in the chat is a session setting) |
| `VOICEDM_SUMMARY_TIMEOUT` | `300` | Seconds for one summarisation request |
| `VOICEDM_TITLE_PROMPT` | built in | What the model is asked, at the end of the chat, for a session's name |
| `VOICEDM_SESSION_MAX_AGE_DAYS` | `14` | Sessions not used for this many days are deleted; `0` keeps them all |
| `VOICEDM_SESSION_KEEP_MESSAGES` | `100` | Sessions with at least this many messages (silences and random messages not counted) are never deleted for their age; `0` lets them go too |
| `VOICEDM_TOOLS` | `on` | `off` turns tools off for the whole server: no Tools section, no `/api/tools`, no tool sent to a model (see Tools for what `on` lets the page do) |
| `VOICEDM_LOG_LEVEL` | `INFO` | Log level; `DEBUG` adds Pipecat's per-frame detail, including conversation text |

The summary settings and the title prompt have no dedicated NixOS module options; set
them through the module's `environment` option. The context size is a setting of each session, not of
the server.

## Repository layout

```
flake.nix                  package, NixOS module, checks, dev shell
nix/package.nix            uv2nix build
nix/module.nix             services.voicedm
nix/vm-test.nix            NixOS VM test
nix/upstream_stub.py       fake Ollama and Chatterbox for the VM test
pyproject.toml, uv.lock
src/voicedm/
  __main__.py              entry point (uvicorn)
  config.py
  app.py                   FastAPI routes, static files
  bot.py                   Pipecat pipeline per call
  stt.py                   speech to text: shared Whisper, Parakeet loaded on first use
  ollama_llm.py            the call's LLM service on Ollama's native streaming chat
  tts_chatterbox.py
  expressions.py           actions such as *laughs* to Chatterbox sound tags
  sound_tags.py            the instruction asking for sound tags, and their cleaning
  silence.py               the silence timer and the message it sends
  random_messages.py       random messages: the groups, their checking and the draw
  photos.py                photos sent in a call: described by a model that can see
  tools.py                 tools the model can call: checking, the request, the answer
  storage.py               SQLite access and migrations
  memory.py                prompt layout, summary folding
  naming.py                naming a session after a call, at the end of its chat
  upstream.py              Ollama and Chatterbox listing, health, warm-up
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
    `mkChangedOptionModule`, with a warning), `chatterboxUrls` (a list; the old
    `chatterboxUrl` works the same way), `whisperModel`, `stunUrl`
  - `whisperModelPath`: a local CTranslate2 Whisper model directory used instead of
    `whisperModel`, with `HF_HUB_OFFLINE=1`, for hosts without Hugging Face access
    (and the VM test). `VOICEDM_WHISPER_MODEL` takes a model name or such a directory.
  - `sessionMaxAgeDays` (default 14) and `sessionKeepMessages` (default 100), as
    `VOICEDM_SESSION_MAX_AGE_DAYS` and `VOICEDM_SESSION_KEEP_MESSAGES`
  - `parakeet.enable` (default true) and `parakeet.variant` (`fp32` or `int8`), as
    `VOICEDM_PARAKEET`. Parakeet is downloaded by the first call that uses it, into
    the state directory, so the sandbox needs nothing more (the unit can already
    reach the network, and onnxruntime already runs there for Silero).
  - `environment` for extra variables (the summary settings, default model and voice,
    TTS timeout, log level)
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
  down; two Chatterbox servers with a voice each, which speak with no other voice),
  and a pinned `faster-whisper-tiny.en` model (about 75 MB,
  fetched as fixed-output derivations); a client machine checks `/api/health`, the
  model and voice lists (of each voice server), creating and reading a session,
  moving it to the second voice server (which gives it its own voice; the call must
  speak only there) and to the second server's model with a 16k context size (and a refused size), the page, and makes one
  WebRTC call with `scripts/call_client.py` (a question synthesised with espeak-ng),
  which must be transcribed, answered (by the second server, streamed from its native
  chat API) and stored; every request to that server must carry `num_ctx=16384` and
  the session's `keep_alive` (8 hours, picked before the call), and the server must
  log that the model got only 8192. The call runs with reasoning on: the first reply's
  request must be refused for `think: true` and sent again without it, and no later
  request may ask again; the call client must get the counts of reasoned words (the
  first at once, the full count before the answer) and never the reasoning. Moving the session off the first server's model
  must unload it there, a refused keep-alive time is checked, Max on the second
  server's model must come to its 8192 tokens (`/api/sessions/{id}/context`, from the
  fake `/api/show`, loading nothing), `/api/memory` after
  the call must list the second server's model with its size, 8192 tokens and about
  8 hours left, the third server as unreachable, and the machine's total RAM and the
  service's own memory as `/proc` shows them from outside the sandbox, and "unload
  all" must then report the second server's model unloaded, its `/api/ps` empty, and
  the third server as unreachable. With the second voice server stopped, the health
  must report it down and its voices must fail with its name. Other checks:
  the package, `pytest` and `ruff` from the locked environment, and
  `module-ollama-url` and `module-chatterbox-url`, which evaluate a configuration
  that sets the old `ollamaUrl` or `chatterboxUrl`.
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
  API routes with fake upstreams. The one-call slot is driven with concurrent offers on
  one event loop (`test_offer.py`): reconnects, take-overs on the same or another
  session, two at once, of a call still being set up, of one already ended, and of one
  that does not end in time or at all.
- **Pipeline:** a Pipecat pipeline test with fake STT/LLM/TTS services to check turn
  persistence and interruption handling, by speech, by typed messages and by photos'
  descriptions, and speech without words (asks nothing, lets a cut-off reply go on, waits for late words).
  Random messages with the randomness given: what draws one, where it goes, what is
  stored, and that later requests start with the earlier ones byte for byte.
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
