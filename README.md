<img src="assets/icon.svg" width="64" height="64" alt="">

# voicedm

Created in [T3 Code](https://t3.codes).

Self-hosted, hands-free voice conversation with a local LLM, in the browser. See
[docs/plan.md](docs/plan.md) for the design.

## Running without cloning (Nix)

With Nix and flakes enabled, this builds and starts the server straight from GitHub.
It needs a running [Ollama](https://ollama.com) with at least one model and a
[Chatterbox TTS Server](https://github.com/devnen/Chatterbox-TTS-Server):

```sh
VOICEDM_OLLAMA_URL=http://localhost:11434 \
VOICEDM_CHATTERBOX_URL=http://localhost:8004 \
VOICEDM_DATA_DIR=~/.local/share/voicedm \
nix run github:mantas6/voicedm
```

Then open <http://localhost:8780>, press **Call**, allow the microphone and talk.

- The first build takes a few minutes; the first start downloads the Whisper model
  (`base.en`, about 140 MB) into `VOICEDM_DATA_DIR`, which also holds the database.
  Without `VOICEDM_DATA_DIR` it uses `./data` in the current directory.
- `localhost` counts as a secure origin, so the microphone works there over plain
  HTTP. From a phone or another computer it needs HTTPS in front, and the host's
  firewall must let the call's UDP audio in; both are covered under
  [Installing on NixOS](#installing-on-nixos).
- All settings are `VOICEDM_*` environment variables, listed in the Configuration
  section of the [plan](docs/plan.md). Check the upstreams with
  `curl 'http://localhost:8780/api/health?chatterbox=true'` (without
  `?chatterbox=true` the voice server is not asked: see below).
- voicedm leaves the voice server alone outside calls: it keeps no connection open to
  it and asks it nothing by itself (the page asks for its voices only when Settings is
  opened). A voice server that is started on demand and stopped after a while without
  connections can then stop once nobody is in a call, even with the page left open.
- Several Ollama servers can be listed, separated by commas
  (`VOICEDM_OLLAMA_URL=http://gpu.example.lan:11434,http://localhost:11434`). The model
  screen then shows the models of one server or of all of them (servers are named by
  host and port), and each session uses its model on the server it was picked from.
- Several Chatterbox servers can be listed the same way
  (`VOICEDM_CHATTERBOX_URL=http://tts.example.lan:8004,http://gpu.example.lan:8004`).
  Settings, Voice then has a Server choice above the voice (servers named by host),
  and each session speaks with the one it picked; a new session, or one whose server
  was removed from the list, speaks with the first (the page says so for a removed
  one). Voices belong to a server: the list shows the picked server's voices, and
  only that server is asked for them, so the other voice servers are left alone. A
  server that does not have the session's voice gives it its own first voice (the
  default voice if it has that), and the page says which. During a call the change
  applies from the next reply, and the new server is warmed up at once. A server
  that is down is not replaced by another: its name is in the error, and it is
  marked "not reachable" once its voices could not be listed. With one server
  nothing changes.
- The model is chosen on its own screen: Settings, Model, **Change**. It lists the
  models of the server picked at the top (with several servers), each with its
  parameter size, quantisation and size on disk, and marked when the server has it
  loaded now or when it reasons. Choosing one applies it at once.
- Each session picks the context size Ollama loads its model with (4k to 128k
  tokens) in Settings; older parts of a conversation are summarised to stay within
  it. Larger sizes need more memory on the Ollama host and are slower. **Max** takes
  the largest context the session's model was made for, as its Ollama server reports
  it, and follows the model: Settings shows the number for the session's model, such
  as "Max (131,072 tokens)". When the server cannot say, Max uses 4k and the page
  says why. A large context takes memory whether the conversation fills it or not
  (a 4B model held 3 GB at 4k and 40 GB at its Max of 256k), and a model's largest
  is often more than fits on the graphics card: the server then runs part of it on
  the CPU and replies get much slower, or it does not load. Settings, Model shows when
  the session's model is loaded and not wholly on the graphics card, with how much
  is, and a load that fails for lack of memory says the context size may be too
  large.
- Each session also picks how long Ollama keeps its model loaded after the last
  reply (5 minutes to no limit; 2 hours by default), so a pause does not cost a full
  re-read of the conversation. Switching a session to another model unloads the one
  it left, and Settings has a button that unloads every model on every configured
  Ollama server, also models other programs loaded.
- Each session picks whether its model reasons before it answers (Settings, Model,
  "Reasoning"): Model default (the default; the model does as Ollama does for it),
  On or Off. Reasoning is never spoken, but it makes the answer start later, often by
  many seconds; Off gives the fastest spoken reply. Some models reason whatever is
  asked. Summaries are asked not to reason only when it is Off. When the server does
  not take the setting for a model, the request goes again without it and the model
  does what it does by default, and the page says so; some such models reason by
  default, and once a reply shows that, the page says that too. A change applies
  from the next reply. During a call, a reply the model reasons for shows how many
  words it has reasoned, counting up, then "Reasoned 212 words" above the reply (only
  for that call; the count is not stored). A reply that goes on after a cough or a
  knock counts on from there, so the count is for the whole reply.
- Settings is a dialog in sections: Prompt, Model, Photos, Voice, Listening, Silence,
  Random messages, Compaction, Sessions, Tools and Server memory. On a wider screen the sections are listed
  down the left and the one picked is shown beside them; Settings opens on the
  section used last. On a phone it opens on the list, each section with its state in
  a line under its name, and a section opens full width with a Back button.
- The Server memory section of Settings shows the memory in use: each Ollama server's loaded
  models (memory held, how much of it on the graphics card, context size, time until
  unloaded) with a total, and the RAM of the machine voicedm runs on and of voicedm
  itself. Ollama does not report its own machine's RAM, so none is shown for it.
  Above them it shows how full the session's context is: a meter with the tokens used
  of the context its requests really get, as Ollama counted them for the last finished
  reply. It follows each reply during a call, and stays as the last known value after
  the call and a reload.
- Each session picks the pause that ends what you said (0.2 to 1 second; 0.2 by
  default): how long you must be quiet before your speech is transcribed. When
  background voices or a distant microphone cause misheard words, 0.6 to 0.8 seconds
  helps; the bot then starts answering later by the time added.
- Each session picks which voices count as you speaking (Settings, Listening, "Voices
  it listens to"): every voice it hears (the default, as before), not voices far away,
  or only a voice close by. The stricter levels keep someone across the room or a
  television from cutting in on the bot, at the cost of missing a softly said
  one-word answer more often; noise without voices (wind, engines, bangs) does not
  cut in at any level. A change applies from the next thing you say, also
  during a call. How the levels were chosen is in [docs/plan.md](docs/plan.md)
  (Speech detection).
- The browser's automatic microphone level can be turned off (Settings, Listening;
  on by default, set per browser). Off, distant voices stay quiet, which the stricter
  levels above need to tell them from yours: keep the microphone close to your mouth.
  During a call the change applies at once where the browser can change it, else from
  the next call.
- Each session can have the server clean the sound from the microphone before speech
  is detected and recognised (Settings, Listening, "Noise suppression"; off by
  default), with [RNNoise](https://github.com/xiph/rnnoise). Voices and announcements
  nearby then cut in on the bot far less often, but it changes your own voice too and
  more of your words are misheard, also in quiet: on synthetic test speech Parakeet got
  9% of the words wrong with it against 4% without, Whisper 15% against 11%. Only an
  engine's noise went better, and only with Whisper. It costs the server about 5% of a
  CPU core during a call and adds about 30 ms before speech is heard. It switches at
  once, also during a call. Where the `pyrnnoise` library is missing, the setting shows
  as not available.
- Each session picks its speech recognition in Settings: Whisper (the default) or
  NVIDIA's [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2),
  run on the CPU through [onnx-asr](https://github.com/istupakov/onnx-asr). Parakeet
  gets far more words right with background noise or a distant microphone, at about
  the speed of Whisper `small.en`, but understands **English only**. It is loaded the
  first time a call uses it (the first such call downloads its model, 2.5 GB, into
  `VOICEDM_DATA_DIR`; the page says so while it does) and then stays in memory (about
  2.5 GB) until the server stops. `VOICEDM_PARAKEET=int8` picks the quantised build
  instead (0.7 GB, about 1.2 GB of memory, slightly faster, somewhat more words
  wrong), `off` hides it. If it cannot be loaded, the call uses Whisper and the page
  says why. A change applies from the next call. Unlike Whisper, Parakeet has no
  "no speech" filter: when loud background voices alone (a TV) are taken for speech,
  it writes down what they say, where Whisper mostly drops them. The model is
  published by NVIDIA under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/);
  the ONNX export used is `istupakov/parakeet-tdt-0.6b-v2-onnx` at a fixed revision.
- While the page is shown it keeps the screen from dimming or locking (the Screen
  Wake Lock API), call or not. Like the microphone it needs HTTPS or `localhost`.
  It works in current Chrome (also on Android), Firefox and Safari (iOS/iPadOS 16.4
  and later; from a home-screen icon only from iOS 18.4). Where it is missing or
  refused (some battery savers), the screen turns off as usual.
- Each session can let the bot go on when you say nothing (Settings, Silence,
  "When you say nothing"; off by default): 15 seconds to 5 minutes after the bot has
  finished speaking, a message goes to the model as if you had said it, and the model
  answers that. By default it says you said nothing for a while; under "Said to the
  model for you" each session can write its own, such as "Go on with the story" (with
  Reset to default). The transcript shows it as a quiet note, and it never becomes the
  session's title. After three in a row it waits until you speak again. A new time
  applies at once, a new text the next time the time is up; messages already sent
  keep their text. A sound that is not understood as words (a cough, a knock) starts
  the count again from nothing.
- To make the replies less predictable, lines you wrote can go to the model with what
  you say (Settings, Random messages; off by default), such as "[Something unexpected
  happens.]" in a role-play. They are in groups: each has a name, one or more
  messages, a chance from 0 to 100% and a switch of its own. Each time you say, type
  or ask something about a photo, every group that is on is rolled with its chance; if
  one comes up, one of its messages, picked at random, goes to the model right before
  your words, or right after them if you choose so, and the model answers both at
  once. If several groups come up, one of them is picked, so at most one message goes
  with what you say. A silence, a photo sent without words and a cough roll nothing.
  The transcript shows the message and its group apart from what you said, also after
  a reload; it never becomes the session's title and is not counted. The groups are
  the same for every session, a change applies from the next thing you say, and
  messages already sent stay as they were when a group is changed or removed.
- A sound the speech recognition finds no words in, such as a cough or a knock, stops
  the bot's voice as speech does, but nothing goes to the model and nothing is stored.
  If it cut off a reply, the reply goes on from the start of the sentence that was cut
  and stays one message; otherwise the status says "(not understood)". Words that are
  still being recognised are waited for, so speaking over the bot still works.
- Two separate settings in the Voice section of Settings let the bot make sounds such as a laugh or
  a sigh with Chatterbox's Turbo model, which performs nine tags such as `[laugh]`
  and reads any other bracket text aloud. "Voice actions as sounds" turns actions the
  model writes unasked, like `*laughs*`, into those tags. "Ask the model for sound
  tags" adds an instruction listing the tags to the end of the system prompt (the
  text is shown under the checkbox and can be changed per session, with Reset to
  default), and before speaking fixes near misses (`[Laughs]`, `[clears throat]`)
  and leaves out other short tags (`[shrug]`). Either, both or neither can be on.
  The transcript and history keep what the model wrote; a change applies from the
  next reply.
- The model can use tools you set up in Settings, Tools: each tool is one web request
  (GET, POST, PUT, PATCH or DELETE to an http or https URL) that the model can make
  while you talk, and it gets the answer as text. A tool has a name, a description
  the model reads to decide when to use it, parameters the model fills in (text,
  number or yes/no; `{name}` in the URL is filled from that parameter, the others go
  in the query string or a JSON body) and headers such as an API key, whose values
  are never shown again once saved. The list has a switch for each tool and "Use
  tools" for all of them; a tool opens on a screen of its own, with Save, Remove,
  and **Try it**, which makes the request from the server and shows what the model
  would get. The tools are the same for every session. In a call, the bot says
  its first words, the tool runs (the status says "Using …"), and it goes on with
  the answer; the transcript shows the call as a small item between the bot's words,
  which opens what the tool was asked and answered, also after a reload. Limits: 10
  seconds a request, the first 4000 characters of an answer, three rounds of tools
  and four calls a round per reply. A model whose server says it cannot use tools
  gets none, and Settings says so. Any change to the tools makes the next reply read
  the whole conversation again once, as a change of the system prompt does. The
  model reads an answer like anything else it is told, so add only tools whose
  answers you trust; `VOICEDM_TOOLS=off` turns tools off on the server.
- To run it as a service instead, use the NixOS module below.

## Development

Enter the dev shell (Python, `uv`, `ffmpeg`, `ruff`), or use your own `uv`:

```sh
nix develop
uv sync
```

Run the server (settings come from `VOICEDM_*` environment variables, see the
Configuration section of the plan):

```sh
VOICEDM_OLLAMA_URL=http://localhost:11434 \
VOICEDM_CHATTERBOX_URL=http://localhost:8004 \
uv run voicedm            # or: uv run python -m voicedm
curl 'http://localhost:8780/api/health?chatterbox=true'
```

Open the page, press **Call** and talk. During a call, **Type** sends a typed message
to the model instead, as if you had said it; the bot answers by voice. **Photo** opens the
camera in the page (zoom with two fingers or the − and + below the picture); the
shutter sends the picture, a model that can see (chosen in Settings,
under Photos, where you also choose whether it reasons first: Off, the fastest, by
default) describes it, and the bot answers the description. What the bot is told with
the description can be changed there too, with `{description}` where it goes. The picture itself is
never stored, and the camera is on only while that view is open. With **Continuous**
switched on in that view, it takes a photo by itself each time the bot has answered. The first start downloads the Whisper model
into `VOICEDM_DATA_DIR`. Outside the dev shell, the binary wheels in uv's `.venv` need
`libstdc++` and `zlib` on `LD_LIBRARY_PATH` (the Nix package below does not).

A headless test call (speaks WAV files, can talk over the bot, can send typed messages
with `--type` and `--type-barge-in`, records the reply, then prints the session's
stored messages; without `--session` it starts a new one):

```sh
uv run python scripts/call_client.py --url http://localhost:8780 --session 1 \
    --say question.wav --barge-in interrupt.wav --record reply.wav --duration 60
```

Sessions and their messages are kept in `voicedm.db` in `VOICEDM_DATA_DIR`. A session
not used for two weeks is deleted with its messages (`VOICEDM_SESSION_MAX_AGE_DAYS`, `0`
keeps them all), unless it has at least 100 messages, silences and random messages
not counted (`VOICEDM_SESSION_KEEP_MESSAGES`, `0` lets long sessions go too): the
session list marks such a session "kept". System prompts worth keeping can be saved by name in
Settings; saved prompts are never deleted automatically, and picking one copies its
text into the session. The session remembers the saved prompt its text came from, so
edits can be saved back over it later with Update. A reply that is talked over is
stored as far as it was spoken, marked interrupted. During the call the model keeps
its own words for that part, line breaks included, so Ollama does not read them again
on the next turn.

A session is listed under its last message until it has a name. After a call that
left at least two exchanges in it, the session's own model names it in the
background, with a few words asked for at the end of the call's chat: Ollama has that
chat cached, so the model reads only the question, and the next call reads no more
than it would have. The name shows on the page when it is ready. Pressing the title
at the top renames the session; a name typed there is never replaced, and clearing it
lets the model name the session again. Naming can be turned off under Sessions in
Settings, and `VOICEDM_TITLE_PROMPT` changes what the model is asked.

Test and lint:

```sh
uv run pytest
uv run ruff check
uv run ruff format --check
```

Nix checks (package build, `pytest` and `ruff` from the locked environment, and a NixOS
VM test that makes a WebRTC call to the hardened service against fake upstreams):

```sh
nix flake check -L
nix run . # the packaged server, configured by the same VOICEDM_* variables
```

## Installing on NixOS

The flake provides the package (built from `uv.lock` with uv2nix) and a NixOS module.
Add the flake as an input of your system flake and import the module:

```nix
{
  inputs.voicedm.url = "github:mantas6/voicedm";

  outputs = { nixpkgs, voicedm, ... }: {
    nixosConfigurations.myhost = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        voicedm.nixosModules.default
        {
          services.voicedm = {
            enable = true;
            ollamaUrls = [ "http://ollama.example.lan:11434" ]; # one or more
            chatterboxUrls = [ "http://tts.example.lan:8004" ]; # one or more
            openFirewall = true;
            # whisperModel = "small.en";
            # sessionMaxAgeDays = 30;
            # sessionKeepMessages = 500;
            # environment.VOICEDM_SUMMARY_TIMEOUT = 600;
          };
        }
      ];
    };
  };
}
```

The service listens on port 8780 and keeps its database and the Whisper model in
`/var/lib/voicedm`. It downloads the model from Hugging Face on first start and checks
for a newer revision on each start; for a host without that access, point
`whisperModelPath` at a model directory instead. Parakeet (on by default; see
`parakeet.enable` and `parakeet.variant`) is downloaded into the same directory by
the first call that uses it, so it needs Hugging Face access then, and 2.5 GB of disk
(0.7 GB for `int8`). With `whisperModelPath` set the service stays offline, and
Parakeet calls fall back to Whisper unless its model is already there. All options
are in
[nix/module.nix](nix/module.nix).

- **Microphone and HTTPS:** browsers only allow the microphone on a secure origin, so
  for use from a phone or another computer put an HTTPS reverse proxy in front of the
  HTTP port (see "HTTPS and the microphone" in the [plan](docs/plan.md)). v1 has no
  authentication: keep it on a trusted network or add access control in the proxy.
- **Tools:** with `tools.enable` (on by default) the page can set up tools the
  model calls: HTTP requests the service makes itself, to any address it can reach
  (also on its own host and network), with headers such as API keys stored
  unencrypted in `/var/lib/voicedm`. Without authentication that is open to anyone
  who can reach the page; set `tools.enable = false` where that is not wanted.
- **Firewall:** the call audio goes straight from the browser to the host over UDP,
  not through the proxy. WebRTC (aiortc) uses a kernel-chosen ephemeral UDP port per
  call and cannot be pinned to a range, so `openFirewall` opens TCP 8780 and the whole
  default ephemeral range, UDP 32768-60999. To limit that to the LAN, leave
  `openFirewall` off and open the same ports with
  `networking.firewall.interfaces.<lan>.allowedUDPPortRanges`.

## License

[MIT](LICENSE)
