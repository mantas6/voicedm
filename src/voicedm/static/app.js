"use strict";

// voicedm page: sessions, their settings, and a call over one RTCPeerConnection.
// Server events arrive as RTVI messages on the WebRTC data channel.

const $ = (id) => document.getElementById(id);
const els = {
  sidebar: $("sidebar"),
  scrim: $("scrim"),
  menu: $("menu"),
  sessions: $("sessions"),
  newSession: $("new-session"),
  title: $("title"),
  titleInput: $("title-input"),
  settings: $("settings"),
  openSettings: $("open-settings"),
  closeSettings: $("close-settings"),
  settingsSummary: $("settings-summary"),
  settingsTabs: $("settings-tabs"),
  settingsHeading: $("settings-heading"),
  settingsBack: $("settings-back"),
  modelName: $("model-name"),
  modelWhere: $("model-where"),
  changeModel: $("change-model"),
  modelDialog: $("model-dialog"),
  closeModels: $("close-models"),
  modelFilter: $("model-filter"),
  modelServer: $("model-server"),
  modelStatus: $("model-status"),
  modelProblems: $("model-problems"),
  modelList: $("model-list"),
  contextSize: $("context-size"),
  contextHint: $("context-hint"),
  contextMemory: $("context-memory"),
  keepAlive: $("keep-alive"),
  vadStop: $("vad-stop"),
  vadLevel: $("vad-level"),
  vadLevelHint: $("vad-level-hint"),
  sttEngine: $("stt-engine"),
  sttHint: $("stt-engine-hint"),
  noiseFilter: $("noise-filter"),
  noiseHint: $("noise-filter-hint"),
  silenceTimeout: $("silence-timeout"),
  unloadModels: $("unload-models"),
  nameSessions: $("name-sessions"),
  unloadNote: $("unload-note"),
  compactNow: $("compact-now"),
  compactNote: $("compact-note"),
  compaction: $("compaction"),
  compactionHint: $("compaction-hint"),
  compactionKeep: $("compaction-keep"),
  compactionPromptField: $("compaction-prompt-field"),
  compactionPrompt: $("compaction-prompt"),
  resetCompactionPrompt: $("reset-compaction-prompt"),
  compactionPromptState: $("compaction-prompt-state"),
  memory: $("memory"),
  refreshMemory: $("refresh-memory"),
  contextUsage: $("context-usage"),
  voice: $("voice"),
  voiceNote: $("voice-note"),
  voiceServerField: $("voice-server-field"),
  voiceServer: $("voice-server"),
  voiceServerNote: $("voice-server-note"),
  expressions: $("expressions"),
  soundTags: $("sound-tags"),
  soundTagField: $("sound-tag-field"),
  soundTagPrompt: $("sound-tag-prompt"),
  resetSoundTags: $("reset-sound-tags"),
  soundTagState: $("sound-tag-state"),
  silenceMessageField: $("silence-message-field"),
  silenceMessage: $("silence-message"),
  resetSilenceMessage: $("reset-silence-message"),
  silenceMessageState: $("silence-message-state"),
  reasoning: $("reasoning"),
  prompt: $("system-prompt"),
  savedPrompt: $("saved-prompt"),
  promptActions: $("prompt-actions"),
  updatePrompt: $("update-prompt"),
  saveNewPrompt: $("save-new-prompt"),
  renamePrompt: $("rename-prompt"),
  deletePrompt: $("delete-prompt"),
  nameForm: $("name-form"),
  promptName: $("prompt-name"),
  cancelName: $("cancel-name"),
  nameSave: $("save-name"),
  promptNote: $("prompt-note"),
  settingsNote: $("settings-note"),
  transcript: $("transcript"),
  status: $("status"),
  dot: $("state-dot"),
  mute: $("mute"),
  headsetMute: $("headset-mute"),
  autoGain: $("auto-gain"),
  call: $("call"),
  remote: $("remote"),
  notices: $("notices"),
  openMessage: $("open-message"),
  messageDialog: $("message-dialog"),
  messageForm: $("message-form"),
  messageText: $("message-text"),
  messageNote: $("message-note"),
  sendMessage: $("send-message"),
  closeMessage: $("close-message"),
  sendPhoto: $("send-photo"),
  photoDialog: $("photo-dialog"),
  photoDialogImage: $("photo-dialog-image"),
  photoDialogNote: $("photo-dialog-note"),
  photoDialogText: $("photo-dialog-text"),
  closePhoto: $("close-photo"),
  cameraDialog: $("camera-dialog"),
  cameraVideo: $("camera-video"),
  cameraNote: $("camera-note"),
  cameraView: $("camera-view"),
  continuousPhotos: $("continuous-photos"),
  continuousState: $("continuous-state"),
  cameraZoom: $("camera-zoom"),
  zoomLevel: $("zoom-level"),
  zoomOut: $("zoom-out"),
  zoomIn: $("zoom-in"),
  zoomFactor: $("zoom-factor"),
  closeCamera: $("close-camera"),
  takePhoto: $("take-photo"),
  switchCamera: $("switch-camera"),
  photoModel: $("photo-model"),
  photoModelHint: $("photo-model-hint"),
  photoReasoningField: $("photo-reasoning-field"),
  photoReasoning: $("photo-reasoning"),
  photoKeepAliveField: $("photo-keep-alive-field"),
  photoKeepAlive: $("photo-keep-alive"),
  photoKeepAliveHint: $("photo-keep-alive-hint"),
  photoPromptField: $("photo-prompt-field"),
  photoPrompt: $("photo-prompt"),
  resetPhotoPrompt: $("reset-photo-prompt"),
  photoPromptState: $("photo-prompt-state"),
  photoWordingField: $("photo-wording-field"),
  photoWording: $("photo-wording"),
  resetPhotoWording: $("reset-photo-wording"),
  photoWordingState: $("photo-wording-state"),
  cameraWordingField: $("camera-wording-field"),
  cameraWording: $("camera-wording"),
  resetCameraWording: $("reset-camera-wording"),
  cameraWordingState: $("camera-wording-state"),
  takeOverDialog: $("take-over-dialog"),
  takeOverText: $("take-over-text"),
  cancelTakeOver: $("cancel-take-over"),
  randomOn: $("random-on"),
  randomPlacement: $("random-placement"),
  randomNote: $("random-note"),
  randomListView: $("random-list-view"),
  groupList: $("group-list"),
  groupsLoading: $("groups-loading"),
  groupsEmpty: $("groups-empty"),
  addGroup: $("add-group"),
  groupEditor: $("group-editor"),
  groupBack: $("group-back"),
  groupEditorHeading: $("group-editor-heading"),
  groupName: $("group-name"),
  groupChance: $("group-chance"),
  groupMessages: $("group-messages"),
  addMessage: $("add-message"),
  groupEnabled: $("group-enabled"),
  groupNote: $("group-note"),
  saveGroup: $("save-group"),
  removeGroup: $("remove-group"),
  toolsUnavailable: $("tools-unavailable"),
  toolsListView: $("tools-list-view"),
  toolsOn: $("tools-on"),
  toolsModelNote: $("tools-model-note"),
  toolList: $("tool-list"),
  toolsLoading: $("tools-loading"),
  toolsEmpty: $("tools-empty"),
  addTool: $("add-tool"),
  toolEditor: $("tool-editor"),
  toolBack: $("tool-back"),
  toolEditorHeading: $("tool-editor-heading"),
  toolName: $("tool-name"),
  toolDescription: $("tool-description"),
  toolMethod: $("tool-method"),
  toolUrl: $("tool-url"),
  toolParameters: $("tool-parameters"),
  addParameter: $("add-parameter"),
  toolHeaders: $("tool-headers"),
  addHeader: $("add-header"),
  toolEnabled: $("tool-enabled"),
  toolTryArguments: $("tool-try-arguments"),
  tryTool: $("try-tool"),
  toolTryResult: $("tool-try-result"),
  toolNote: $("tool-note"),
  saveTool: $("save-tool"),
  removeTool: $("remove-tool"),
  toolDialog: $("tool-dialog"),
  toolDialogHeading: $("tool-dialog-heading"),
  toolDialogState: $("tool-dialog-state"),
  toolDialogArguments: $("tool-dialog-arguments"),
  toolDialogResult: $("tool-dialog-result"),
  closeTool: $("close-tool"),
  confirmDialog: $("confirm-dialog"),
  confirmHeading: $("confirm-heading"),
  confirmText: $("confirm-text"),
  confirmCancel: $("confirm-cancel"),
  confirmOk: $("confirm-ok"),
};

// Pause after "bot stopped speaking" before showing "Listening": the server reports
// a stop between sentences whenever speech synthesis is slower than playback.
const LISTEN_DELAY_MS = 700;
// Time for the server to save the last turn after a hang-up before reloading.
const RELOAD_DELAY_MS = 1200;
// After the connection reports "disconnected", how long to wait for it to recover
// on its own before treating the call as dropped.
const DISCONNECT_GRACE_MS = 3000;
// Pauses before each reconnect attempt after a dropped call.
const RECONNECT_DELAYS_MS = [1000, 2000, 4000, 8000, 15000];
// How often to check the upstreams while not in a call (and when the page regains
// focus); more often while the language model server is down, and while a call runs
// elsewhere, so that the notice goes soon after that call ends (such as this page's
// own call before a reload, which the server notices only after a moment).
const HEALTH_POLL_MS = 30000;
const HEALTH_POLL_DOWN_MS = 10000;
const HEALTH_POLL_ELSEWHERE_MS = 5000;
// A session opened from the list is said to be loading only when it takes this long;
// a quicker one just appears. The same as `.late` in style.css.
const LOADING_DELAY_MS = 300;
// How long the start may take before the page says that the server is slow to answer.
// Longer than the server waits for an Ollama server to list its models.
const START_SLOW_MS = 15000;

// How often to check while the server is still ending the call that ended here, or
// naming its session.
const NAMING_POLL_MS = 2000;

const state = {
  session: null, // current session, with messages
  // How the start goes while there is no session to show: "loading", "slow" (still
  // loading, for long) or "failed". index.html has the page as "loading" shows it.
  start: "loading",
  sessions: [],
  // The models of each Ollama server: [{ server, models, error }], in the configured
  // order; a server that cannot be asked has no models and an `error`. Each model is
  // { name, size, parameter_size, quantization_level, family, capabilities, loaded,
  // reasoned }.
  models: [],
  modelsRequest: 0, // the number of the latest /api/models request
  modelsLoading: false, // that request is on its way
  modelsError: null, // why the list could not be had at all
  // The server shown in the model screen; "" for all of them.
  modelFilter: "",
  // A model picked in the model screen and being saved: { sessionId, server, model }.
  modelPick: null,
  // The voices the session's Chatterbox server offers; null until Settings is first
  // opened. They are not asked for before: a voice server stopped while it is not
  // needed would be started again just by opening the page. Only that one server is
  // asked, for the same reason; with several, `voicesServer` is the one they are of.
  voices: null,
  voicesServer: null,
  voicesRequest: 0, // the number of the latest /api/voices request
  voicesLoading: false, // that request is on its way
  voicesError: null, // why the voices could not be listed, shown under the voice
  // The Chatterbox servers whose voices could not be listed the last time they were
  // asked, marked as not reachable in the server choice.
  voiceServersDown: new Set(),
  // What changed with the voice server last picked: { sessionId, text }.
  voiceServerNote: null,
  pc: null,
  mic: null,
  muted: false,
  callState: "loading",
  listenTimer: null,
  // Speech that gave no words: the user turns of the call so far, the last of them
  // that ended without words, and whether the status says so.
  userTurns: 0,
  unheardTurn: null,
  unheard: false,
  live: null, // the live transcript of the current call
  // The current call: { pc, channel, pcId, sessionId, ended }. `pc` is also kept in
  // state.pc; while reconnecting after a drop, state.pc is null and state.call stays.
  call: null,
  reconnect: null, // { attempt, timer } while reconnecting after a dropped call
  warming: null, // { since, pending: [...] } while upstreams warm up
  warmTimer: null,
  // Compaction: the server folds older messages into the summary while the call goes
  // on. A reply asked for meanwhile waits for it, and the first reply after the switch
  // is slow, as the model reads the conversation again from its changed beginning.
  compacting: false, // a fold is running
  compactionsEnded: 0, // folds of this page's calls that ended, done or failed
  rereading: false, // the reply being waited for is slow because of a fold
  rereadNext: false, // the next reply asked for will be
  health: null, // last /api/health answer
  healthTimer: null,
  // The session of the call that ended here, while it has no name: the server may
  // name it now. Cleared once the server is done with it.
  awaitingName: null,
  notices: new Map(), // key -> { kind, text }
  // What became of the last settings change, shown in the panel: { text, error }.
  settingsNote: null,
  // System prompt text typed but not stored yet: { sessionId, text }. It is kept in
  // the field even when the session is shown again, so a failed save loses nothing.
  promptDraft: null,
  promptSaving: null, // the prompt changes being sent to the server, as JSON
  prompts: [], // the saved prompts, by name: [{ id, name, text, ... }]
  promptsLoaded: false, // whether `prompts` came from the server
  promptsFailed: false, // whether the last request for them failed
  // The saved prompt the session's text belongs to: { sessionId, id }, id null for
  // none. It starts as the one the session remembers (its prompt_id) and stays
  // selected while the text is edited, so the edits can be saved over it.
  promptChoice: null,
  promptBusy: false, // a change to the saved prompts is being sent
  unloading: false, // an "Unload all models" request is on its way
  // "Compact now": its request is on its way; what became of the last compaction, for
  // the note under the button ({ text, error }).
  compactRequest: false,
  compactNote: null,
  // The last answer of /api/memory, or { error } if it could not be had; the number
  // of the latest request, so an older answer that comes late is dropped; and the
  // timer that asks again while Server memory is shown in Settings.
  memory: null,
  memoryRequest: 0,
  memoryTimer: null,
  // What the session's context size comes to (/api/sessions/{id}/context): { key,
  // info } or { key, error }, for the session, model, server, choice and call state
  // in `key` (see contextKey); and the number of the latest request.
  context: null,
  contextRequest: 0,
  // The last such answer, { sessionId, info }: how full the context is stays shown
  // while it is asked again for another key.
  contextLast: null,
  // The Settings section shown (or, on a phone, last opened), and whether a phone
  // shows the list of sections instead of it.
  settingsSection: "prompt",
  settingsList: true,
  // Whether sessions are named by themselves (of the app), once known.
  nameSessions: null,
  naming: null, // "new" or "rename" while the name field is shown
  // A press (mouse button or finger) in the settings panel is held. The note at the
  // top of the panel waits for it to end: showing it moves everything below down,
  // and a button that moves away between press and release gets no click. Leaving
  // the prompt field for one of its buttons saves the prompt, and shows "Saved.".
  pressing: false,
  sending: false, // a typed message is on its way to the server
  // The photo settings of the app: { model, server, prompt, prompt_effective,
  // prompt_default, max_bytes }; null until loaded.
  photo: null,
  describing: false, // a photo is on its way to be described
  // The camera view while it is open: { stream (null while the camera is off),
  // facing ("user", "environment" or null), deviceId, devices (the cameras' ids),
  // request (counts the camera's openings, so a late one is let go) }.
  camera: null,
  // The call's microphone track while the camera is open and for a moment after:
  // { track, stop } (see `watchMic`).
  micWatch: null,
  recoveringMic: false, // a new microphone is being asked for (`recoverMic`)
  // Each photo's preview, by its description, for as long as the page is open.
  photoPreviews: new Map(),
  // The object URLs of the pictures kept, oldest first (see `keepPicture`).
  photoPictures: [],
  // The tools (of the app): as /api/tools lists them, null until loaded; why they
  // could not be had; and whether "Use tools" is on (null until known).
  tools: null,
  toolsError: null,
  toolsOn: null,
  // The random messages (of the app): their groups as /api/random-groups lists them,
  // null until loaded; why they could not be had; and whether they are on, and where
  // one goes ("before" or "after" what the user says), null until known.
  groups: null,
  groupsError: null,
  randomOn: null,
  randomPlacement: null,
  toolTryRequest: 0, // the number of the latest "Try it"
  // The tool the reply under way is waiting for, by name, for the status line.
  toolRunning: null,
  botSpeaking: false, // between the bot's "started" and "stopped speaking"
};

// -- helpers --

async function api(method, path, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail;
    const message = Array.isArray(detail) ? detail[0]?.msg : (detail?.message ?? detail);
    const err = new Error(message ?? `HTTP ${response.status}`);
    err.status = response.status;
    err.detail = detail;
    throw err;
  }
  return data;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function shortModel(name) {
  // "registry.example/org/some-model:tag" -> "some-model:tag"
  return name.split("/").pop();
}

function shortVoice(name) {
  return name.replace(/\.(wav|mp3|flac|ogg)$/i, "");
}

function relativeTime(iso) {
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

// In a call: connected, connecting, or reconnecting after a drop.
function inCall() {
  return state.call !== null;
}

// -- status --

const STATUS_TEXT = {
  loading: "Loading…",
  idle: "Idle",
  connecting: "Connecting…",
  warming: "Warming up…",
  listening: "Listening",
  thinking: "Thinking…",
  speaking: "Speaking",
  reconnecting: "Reconnecting…",
};

const UPSTREAM_NAMES = {
  ollama: "the language model",
  chatterbox: "the voice",
  stt: "speech recognition",
  "stt-download": "speech recognition (downloading Parakeet, first time only)",
};

// The speech recognisers, as the Settings dialog names them.
const STT_NAMES = { whisper: "Whisper (default)", parakeet: "Parakeet (better in noise)" };
// The hint under the select as the page has it, for a server that offers Parakeet.
const STT_HINT = els.sttHint.textContent;
// The hint under noise suppression as the page has it, for a server that has it.
const NOISE_HINT = els.noiseHint.textContent;
// What each speech detection level ignores, and what it costs (see docs/plan.md,
// Speech detection).
const VAD_LEVEL_HINTS = {
  normal:
    "Takes any voice it hears clearly for yours, also someone across the room or a " +
    "television, so they can cut in on the bot. Steady noise such as wind, an engine " +
    "or traffic, and knocks and bangs, do not count as speech at any level.",
  lower:
    "Ignores voices much quieter than yours, such as someone at the far end of a large " +
    "room or in the next room; someone across an ordinary room still cuts in about " +
    "half the time, and a crowd talking near you always. A one-word answer such as " +
    "\"yes\" said softly is missed more often. Works best with Automatic microphone " +
    "level off and the microphone close to your mouth.",
  lowest:
    "Ignores voices from across the room and most announcements; someone a few steps " +
    "away, or a crowd near you, can still cut in. Speak at your normal level, close to " +
    "the microphone: a one-word answer said softly is usually missed, and with Whisper " +
    "what you say over a crowd is misheard more. Works best with Automatic microphone " +
    "level off.",
};
const VAD_LEVEL_NAMES = { normal: "", lower: " · not far voices", lowest: " · close voice only" };

function setCallState(name, text) {
  clearTimeout(state.listenTimer);
  state.listenTimer = null;
  // "Re-reading" belongs to one thinking phase: any change of state ends it.
  if (name !== "thinking" || state.callState !== "thinking") state.rereading = false;
  state.unheard = false;
  state.callState = name;
  state.statusText = text ?? null;
  els.dot.dataset.state = name;
  renderStatus();
  renderMessageControls();
  continuousTick();
}

// The status line; while upstreams warm up (which can take tens of seconds on a cold
// start), it says what is still loading and for how long.
function renderStatus() {
  const name = state.callState;
  let text = state.statusText ?? STATUS_TEXT[name] ?? name;
  // Compaction is added to the state, never shown instead of it.
  let note = null;
  // A tool the reply waits for is said instead of "Thinking…", beside "Speaking".
  const tool = state.live?.bot ? state.toolRunning : null;
  if (!state.statusText && tool && name === "thinking") text = `Using ${tool}…`;
  if (!state.statusText && ["listening", "thinking", "speaking"].includes(name)) {
    if (tool && name === "speaking") note = `(using ${tool})`;
    else if (state.compacting) note = "(compacting)";
    else if (name === "thinking" && state.rereading) note = "(re-reading)";
    else if (name === "listening" && state.unheard) note = "(not understood)";
  }
  const warming = state.warming;
  if (warming && ["warming", "listening", "thinking"].includes(name)) {
    const seconds = Math.round((Date.now() - warming.since) / 1000);
    const what = warming.pending.map((p) => UPSTREAM_NAMES[p] ?? p).join(" and ");
    if (name === "warming") text = `Warming up ${what}… ${seconds}s`;
    else text += ` · warming up ${what} (${seconds}s)`;
  }
  els.status.textContent = text;
  // On a phone it goes on a line of its own, so the state itself is never cut off.
  if (note) els.status.append(el("span", "status-note", ` ${note}`));
}

function setWarming(pending) {
  if (pending.length) {
    state.warming = { since: state.warming?.since ?? Date.now(), pending };
    state.warmTimer ??= setInterval(renderStatus, 1000);
  } else {
    state.warming = null;
    clearInterval(state.warmTimer);
    state.warmTimer = null;
  }
  renderStatus();
}

// -- notices: upstream problems and call errors, shown above the call controls --

// `action`, if any, is a button in the notice: { label, run }.
function setNotice(key, kind, text, action = null) {
  if (text) state.notices.set(key, { kind, text, action });
  else state.notices.delete(key);
  renderNotices();
}

// Notices that say less than another one shown at the same time.
const COVERED_BY = {
  models: ["ollama"],
  busy: ["call"],
};

function renderNotices() {
  els.notices.replaceChildren();
  const shown = new Set();
  for (const [key, { kind, text, action }] of state.notices) {
    const covered = (COVERED_BY[key] ?? []).some((other) => state.notices.has(other));
    if (covered || shown.has(text)) continue;
    shown.add(text);
    const item = el("li", `notice ${kind}`);
    const close = el("button", null, "×");
    close.type = "button";
    close.setAttribute("aria-label", "Dismiss");
    close.addEventListener("click", () => setNotice(key));
    const words = el("p", null, text);
    if (action) {
      const button = el("button", "link-button", action.label);
      button.type = "button";
      button.addEventListener("click", action.run);
      words.append(" ", button);
    }
    item.append(words, close);
    els.notices.append(item);
  }
}

// -- sessions --

function messageCount(session) {
  return session.message_count === 1 ? "1 message" : `${session.message_count} messages`;
}

function renderSessions() {
  els.sessions.replaceChildren();
  // There is always a session once the page has started, so an empty list is one that
  // is not known yet.
  const known = state.sessions.length > 0;
  const failed = state.start === "failed";
  els.sessions.setAttribute("aria-busy", String(!known && !failed));
  if (!known) {
    const text = failed ? "Not loaded" : "Loading sessions…";
    els.sessions.append(el("li", `sessions-note${failed ? "" : " late"}`, text));
  }
  for (const session of state.sessions) {
    const button = el("button");
    button.type = "button";
    // A long session is never deleted for not being used: say it is kept.
    const parts = [messageCount(session), relativeTime(session.updated_at)];
    if (session.kept) parts.push("kept");
    if (session.in_call) parts.push("in a call");
    const meta = el("span", "session-meta", parts.join(" · "));
    if (session.kept) meta.title = "Long enough to be kept however long it is not used";
    button.append(el("span", "session-title", session.title || "Untitled session"), meta);
    const current = state.session?.id === session.id;
    button.setAttribute("aria-current", String(current));
    button.disabled = inCall() && !current;
    button.addEventListener("click", () => {
      closeDrawer();
      if (!current) whileLoading(selectSession(session.id)).catch(showLoadError);
    });
    const item = el("li");
    item.append(button);
    els.sessions.append(item);
  }
  els.newSession.disabled = inCall() || !state.session;
}

function sessionTitle(id) {
  const session = state.sessions.find((s) => s.id === id);
  return session?.title || "an untitled session";
}

async function loadSessions() {
  state.sessions = await api("GET", "/api/sessions");
  renderSessions();
}

// Say that something is loading in the status line, if it takes a while: a session
// opened from the list, whose place the last one keeps until it is there.
async function whileLoading(work) {
  const timer = setTimeout(() => {
    if (!inCall()) setCallState("loading");
  }, LOADING_DELAY_MS);
  try {
    return await work;
  } finally {
    clearTimeout(timer);
    if (state.session && state.callState === "loading") setCallState("idle");
  }
}

async function selectSession(id) {
  const session = await api("GET", `/api/sessions/${id}`);
  // The first session: the page has started, also when it took a second try.
  if (!state.session) {
    setNotice("sessions");
    setCallState("idle");
  }
  state.session = session;
  state.promptChoice = { sessionId: session.id, id: session.prompt_id };
  history.replaceState(null, "", `#${session.id}`);
  renderSession();
  renderSessions();
}

// Show session `wanted` if it still exists, else the most recently used one, else a
// new one: on first start, and when sessions were deleted for not being used.
async function openSession(wanted) {
  await loadSessions();
  if (!state.sessions.length) {
    await api("POST", "/api/sessions");
    await loadSessions();
  }
  const id = state.sessions.some((s) => s.id === wanted) ? wanted : state.sessions[0].id;
  await selectSession(id);
}

// The server answered "not found" for the session shown: it was deleted for not being
// used. Say so and move on to another one.
function sessionGone(err) {
  if (err.status !== 404) return false;
  setNotice("sessions", "info", "That session was deleted because it was not used for a while.");
  openSession().catch((e) => setNotice("sessions", "error", `Cannot load sessions: ${e.message}`));
  return true;
}

function showLoadError(err) {
  if (!sessionGone(err)) setCallState("error", err.message);
}

async function newSession() {
  try {
    const body = state.session ? { copy_from: state.session.id } : {};
    // The session shown may have been deleted meanwhile: then the latest one is copied.
    const create = async () => {
      const session = await api("POST", "/api/sessions", body).catch((err) => {
        if (err.status === 404) return api("POST", "/api/sessions");
        throw err;
      });
      await loadSessions();
      await selectSession(session.id);
    };
    await whileLoading(create());
    closeDrawer();
  } catch (err) {
    setCallState("error", `New session failed: ${err.message}`);
  }
}

// -- settings --

// The Ollama servers as /api/models listed them.
function servers() {
  return state.models.map((entry) => entry.server);
}

function manyServers() {
  return state.models.length > 1;
}

function modelsOf(server) {
  return state.models.find((entry) => entry.server === server) ?? null;
}

// Whether a server's listing has the model called `name`.
function hasModel(listing, name) {
  return listing.models.some((m) => m.name === name);
}

// The server a session's model runs on, as the server works it out: the stored one
// while it is configured, else the first server listing the model, else the first.
function sessionServer(session) {
  const names = servers();
  if (names.includes(session.ollama_server)) return session.ollama_server;
  const listing = state.models.find((entry) => hasModel(entry, session.model));
  return listing?.server ?? names[0] ?? session.ollama_server ?? null;
}

// A server name ("host:port", "[::1]:11434" or a bare host) split into host and port.
// IPv6 hosts keep their brackets, so a label still reads as an address.
function splitServer(name) {
  const match = /^(\[[^\]]*\]|[^:]*)(?::(.*))?$/.exec(name);
  return match ? { host: match[1], port: match[2] ?? "" } : { host: name, port: "" };
}

// The short name a server is shown under among `names`: its host, as the port is the
// same on most setups and only takes room. Servers on the same host keep their port
// so the labels stay apart.
function hostLabel(name, names) {
  const host = splitServer(name).host;
  const same = (other) => splitServer(other).host.toLowerCase() === host.toLowerCase();
  return names.filter(same).length > 1 ? name : host;
}

// The short name an Ollama server is shown under next to its models. With one server
// there is nothing to tell apart, so there is no label.
function serverLabel(name) {
  if (!manyServers() || !name) return null;
  return hostLabel(name, servers());
}

// The Chatterbox servers, in the configured order (from the health check, which
// names them without asking them anything).
function voiceServers() {
  return Object.keys(state.health?.chatterbox_servers ?? {});
}

function manyVoiceServers() {
  return voiceServers().length > 1;
}

// The Chatterbox server a session speaks with, as the server works it out: the
// stored one while it is configured, else the first (the default).
function sessionVoiceServer(session) {
  const names = voiceServers();
  if (names.includes(session.chatterbox_server)) return session.chatterbox_server;
  return names[0] ?? session.chatterbox_server ?? null;
}

// The short name of a Chatterbox server, as `serverLabel`; none with one server.
function voiceServerLabel(name) {
  if (!manyVoiceServers() || !name) return null;
  return hostLabel(name, voiceServers());
}

// The session's voice as the page names it, with its server's label ahead of it when
// there are several.
function voiceLabel(session) {
  const label = voiceServerLabel(sessionVoiceServer(session));
  return label ? `${label} · ${shortVoice(session.voice)}` : shortVoice(session.voice);
}

// Whether `state.voices` are those of the session's server (with one server, they
// always are).
function voicesOfSession(session) {
  if (state.voices === null) return false;
  return !manyVoiceServers() || state.voicesServer === sessionVoiceServer(session);
}

// A model as the page names it, with its server's label ahead of it when there are several.
function modelLabel(server, model) {
  const label = serverLabel(server);
  return label ? `${label} · ${shortModel(model)}` : shortModel(model);
}

// A model option's value: its server and name, as the same model can be on several.
function modelKey(server, model) {
  return JSON.stringify([server, model]);
}

function fillSelect(select, values, current, label) {
  select.replaceChildren();
  const all = values.includes(current) ? values : [current, ...values];
  for (const value of all) {
    const option = el("option", "", label(value));
    option.value = value;
    if (!values.includes(value)) option.textContent += " (not available)";
    select.append(option);
  }
  select.value = current;
}

// -- the model: its row in the Model section, and the model screen --

// A model's full name, its source ("registry.example/org/") quieter than the rest.
function modelNameNodes(name) {
  const short = shortModel(name);
  const source = name.slice(0, name.length - short.length);
  return source ? [el("span", "model-source", source), short] : [short];
}

// What helps to choose a model, in short parts ("12B", "Q4_K_M", "7.3 GB"); what the
// server did not say is left out.
function modelFacts(model) {
  if (!model) return [];
  const size = model.size ? gigabytes(model.size) : null;
  return [model.parameter_size, model.quantization_level, size].filter(Boolean);
}

// The model and server the Model section shows: a model picked in the model screen while
// it is being saved, else the session's.
function shownModel(s) {
  const pick = state.modelPick?.sessionId === s.id ? state.modelPick : null;
  return pick ? { server: pick.server, name: pick.model } : { server: sessionServer(s), name: s.model };
}

// The session's model in the Model section: its name, its server and details, and
// whether its server still lists it and can be reached.
function renderModels(s) {
  const { server, name } = shownModel(s);
  const listing = modelsOf(server);
  const model = listing?.models.find((m) => m.name === name) ?? null;
  els.modelName.replaceChildren(...modelNameNodes(name));
  const parts = [server ? (serverLabel(server) ?? server) : null, ...modelFacts(model)];
  if (model?.loaded) parts.push("loaded");
  els.modelWhere.replaceChildren(parts.filter(Boolean).join(" · "));
  let problem = null;
  if (listing?.error) problem = "Its server cannot be reached right now.";
  else if (listing && !model) {
    problem = `Not available ${manyServers() ? `on ${server}` : "in Ollama"}. Pick another.`;
  }
  if (problem) els.modelWhere.append(el("span", "model-missing", problem));
  if (els.modelDialog.open) renderModelScreen();
}

// The model screen: a dialog over Settings listing the models of one server or of all
// of them, as a list box. The session's model is the selected option; arrow keys,
// Home, End and the first letters of a name move through the list, and Enter, Space,
// a click or a tap choose a model, which is saved at once and closes the screen.
function openModels() {
  if (!state.session) return;
  state.modelFilter = manyServers() ? (sessionServer(state.session) ?? "") : "";
  renderModelScreen({ reveal: true });
  els.modelDialog.showModal();
  const option = activeOption();
  if (option) {
    option.focus({ preventScroll: true });
    revealOption(selectedOption() ?? option, "center");
  }
  // Models come and go and are loaded and unloaded: ask again, showing the last
  // list until the answer comes.
  loadModels();
}

function modelOptions() {
  return [...els.modelList.querySelectorAll('[role="option"]')];
}

function activeOption() {
  return els.modelList.querySelector('[role="option"][tabindex="0"]');
}

function selectedOption() {
  return els.modelList.querySelector('[role="option"][aria-selected="true"]');
}

// Only one option is in the Tab order: the one last moved to.
function activateOption(option) {
  for (const other of modelOptions()) other.tabIndex = other === option ? 0 : -1;
}

function focusOption(option) {
  activateOption(option);
  option.focus({ preventScroll: true });
  revealOption(option, "nearest");
}

function revealOption(option, block) {
  option.scrollIntoView({ block });
}

function modelsByName(models) {
  const order = (a, b) =>
    shortModel(a.name).localeCompare(shortModel(b.name), undefined, { numeric: true });
  return [...models].sort(order);
}

const CHECK_ICON =
  '<svg viewBox="0 0 24 24" width="18" height="18"><path d="M5 12.5l4.5 4.5L19 7.5" ' +
  'fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" ' +
  'stroke-linejoin="round"/></svg>';

function modelOption(server, model, current, withServer) {
  const option = el("li", "model-option");
  option.setAttribute("role", "option");
  option.setAttribute("aria-selected", String(current));
  option.tabIndex = -1;
  option.dataset.key = modelKey(server, model.name);
  const check = el("span", "model-check");
  check.setAttribute("aria-hidden", "true");
  check.innerHTML = CHECK_ICON;
  const facts = [withServer ? serverLabel(server) : null, ...modelFacts(model)].filter(Boolean);
  const marks = [];
  if (current) marks.push(["current", "current"]);
  if (model.loaded) marks.push(["loaded", "loaded"]);
  // Its server lists it as able to reason, or a call saw it reason all the same.
  if (model.capabilities.includes("thinking") || model.reasoned) {
    marks.push(["reasoning", "reasoning"]);
  }
  const name = el("span", "model-name");
  name.append(...modelNameNodes(model.name));
  const text = el("span", "model-text");
  text.append(name);
  if (facts.length || marks.length) {
    const line = el("span", "model-facts");
    if (facts.length) line.append(el("span", null, facts.join(" · ")));
    for (const [kind, label] of marks) line.append(el("span", `model-mark ${kind}`, label));
    text.append(line);
  }
  option.append(check, text);
  // Read as one line, with pauses between the parts.
  option.setAttribute("aria-label", [model.name, ...facts, ...marks.map((m) => m[1])].join(", "));
  return option;
}

// What the list area says instead of models: a server that cannot be asked, one
// without models, or no answer at all.
function modelProblems(shown, many) {
  const problems = [];
  if (!state.models.length) {
    const text = state.modelsError
      ? `Cannot list the models: ${state.modelsError}`
      : "Checking the servers…";
    problems.push(el("p", `model-problem${state.modelsError ? " error" : ""}`, text));
  }
  for (const { server, models, error } of shown) {
    if (error) {
      problems.push(el("p", "model-problem error", error));
    } else if (!models.length) {
      const text = many ? `${serverLabel(server)} has no models installed.` : "Ollama has no models installed.";
      problems.push(el("p", "model-problem", text));
    }
  }
  return problems;
}

// Draw the filter and the list again. The option moved to, the focus and the
// scroll position stay where they were, unless `reveal` asks to show the session's
// model (when the screen opens or another server is picked).
function renderModelScreen({ reveal = false } = {}) {
  const s = state.session;
  if (!s) return;
  const many = manyServers();
  if (!many || !modelsOf(state.modelFilter)) state.modelFilter = "";
  els.modelFilter.hidden = !many;
  els.modelServer.replaceChildren(
    new Option("All servers", ""),
    ...state.models.map(({ server, error }) => {
      const label = serverLabel(server) ?? server;
      return new Option(error ? `${label} (not reachable)` : label, server);
    }),
  );
  els.modelServer.value = state.modelFilter;
  const shown = state.modelFilter ? [modelsOf(state.modelFilter)] : state.models;
  els.modelProblems.replaceChildren(...modelProblems(shown, many));

  const scroller = els.modelList.parentElement;
  const top = scroller.scrollTop;
  const focused = els.modelList.contains(document.activeElement)
    ? document.activeElement.dataset.key
    : null;
  const before = focused ?? activeOption()?.dataset.key;
  const { server, name } = shownModel(s);
  const current = modelKey(server, name);
  const options = shown.flatMap((entry) =>
    modelsByName(entry.models).map((model) => {
      const key = modelKey(entry.server, model.name);
      return modelOption(entry.server, model, key === current, many && !state.modelFilter);
    }),
  );
  els.modelList.replaceChildren(...options);
  els.modelList.hidden = !options.length;
  const byKey = (key) => options.find((option) => option.dataset.key === key);
  const next = (reveal ? null : byKey(before)) ?? byKey(current) ?? options[0];
  if (next) next.tabIndex = 0;
  if (focused && next) next.focus({ preventScroll: true });
  scroller.scrollTop = reveal ? 0 : top;
  if (reveal && next && els.modelDialog.open) revealOption(next, "center");
  renderModelStatus();
}

function renderModelStatus() {
  els.modelStatus.textContent = state.modelsLoading && els.modelDialog.open ? "Checking…" : "";
}

// Typed letters go to the next model whose name starts with them.
const typeahead = { text: "", timer: null };

function modelListKey(event) {
  const option = event.target.closest('[role="option"]');
  if (!option) return;
  const options = modelOptions();
  const at = options.indexOf(option);
  const last = options.length - 1;
  const moves = {
    ArrowDown: at + 1,
    ArrowUp: at - 1,
    Home: 0,
    End: last,
    PageDown: at + 10,
    PageUp: at - 10,
  };
  const to = moves[event.key];
  if (to !== undefined) {
    event.preventDefault();
    focusOption(options[Math.max(0, Math.min(last, to))]);
  } else if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    pickModel(option);
  } else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) {
    clearTimeout(typeahead.timer);
    typeahead.text += event.key.toLowerCase();
    typeahead.timer = setTimeout(() => (typeahead.text = ""), 700);
    // A first letter looks from the next model on, so pressing it again goes on.
    const from = typeahead.text.length === 1 ? at + 1 : at;
    const match = [...options.slice(from), ...options.slice(0, from)].find((o) =>
      shortModel(JSON.parse(o.dataset.key)[1]).toLowerCase().startsWith(typeahead.text),
    );
    if (match) {
      event.preventDefault();
      focusOption(match);
    }
  }
}

// A model chosen in the screen: saved at once, as any other setting. The Model section
// shows it while it is being saved, and the session's model again if that fails.
async function pickModel(option) {
  const [server, model] = JSON.parse(option.dataset.key);
  const s = state.session;
  els.modelDialog.close();
  if (!s) return;
  const shown = shownModel(s);
  if (server === shown.server && model === shown.name) return;
  const pick = { sessionId: s.id, server, model };
  state.modelPick = pick;
  renderModels(s);
  await patchSession({ model, ollama_server: server });
  if (state.modelPick === pick) state.modelPick = null;
  if (state.session) renderModels(state.session);
}

function renderSettings() {
  const s = state.session;
  renderModels(s);
  // Before the voices of its server are listed, the session's own stands alone, not
  // marked as gone.
  const listed = voicesOfSession(s);
  fillSelect(els.voice, listed ? state.voices : [s.voice], s.voice, shortVoice);
  renderVoiceNote(s);
  renderVoiceServer(s);
  els.contextSize.value = String(s.context_size);
  renderContext();
  renderContextMemory();
  refreshContext();
  renderPhotoSettings();
  els.keepAlive.value = String(s.keep_alive);
  els.vadStop.value = String(s.vad_stop_ms);
  els.vadLevel.value = s.vad_level;
  els.vadLevelHint.textContent =
    `${VAD_LEVEL_HINTS[s.vad_level] ?? ""} Applies from the next thing you say, ` +
    "also during a call.";
  renderSttEngine(s);
  renderNoiseFilter(s);
  els.silenceTimeout.value = String(s.silence_timeout);
  els.reasoning.value = s.reasoning;
  els.expressions.checked = s.expressions;
  els.soundTags.checked = s.sound_tags;
  soundTagText.show(s);
  silenceText.show(s);
  renderCompaction(s);
  renderToolsModelNote();
  if (document.activeElement !== els.prompt) els.prompt.value = promptText(s);
  renderSavedPrompts();
  const model = modelLabel(sessionServer(s), s.model);
  els.settingsSummary.textContent = `${model} · ${voiceLabel(s)}`;
  els.openSettings.title = `Settings: ${els.settingsSummary.textContent}`;
  renderSettingsNote();
  renderSettingsNotice();
  renderSectionStates();
  // The session's Ollama server decides whether a call can start; it changes with
  // the session, the model picked, and once the model lists are known.
  renderAvailability();
}

// Beside the voice: why the voices could not be listed, or that they are being asked
// for, which takes a while when it starts the voice server.
function renderVoiceNote(s) {
  const forThisServer = !manyVoiceServers() || state.voicesServer === sessionVoiceServer(s);
  if (state.voicesLoading && !voicesOfSession(s)) {
    if (!els.voiceNote.querySelector(".late")) {
      els.voiceNote.replaceChildren(el("span", "muted late", "Loading the voices…"));
    }
  } else {
    els.voiceNote.textContent = forThisServer ? (state.voicesError ?? "") : "";
  }
}

// The Chatterbox server the session speaks with, shown only when several are
// configured: each named by its host, marked when its voices could not be listed. A
// session whose server is no longer configured speaks with the first, and says so.
function renderVoiceServer(s) {
  const names = voiceServers();
  els.voiceServerField.hidden = names.length < 2;
  if (names.length < 2) return;
  const current = sessionVoiceServer(s);
  const down = (name) =>
    state.voiceServersDown.has(name) || state.health?.chatterbox_servers?.[name] === false;
  els.voiceServer.replaceChildren(
    ...names.map((name) => {
      const label = voiceServerLabel(name);
      return new Option(down(name) ? `${label} (not reachable)` : label, name);
    }),
  );
  els.voiceServer.value = current;
  const notes = [];
  if (s.chatterbox_server && !names.includes(s.chatterbox_server)) {
    notes.push(
      `${s.chatterbox_server}, the server this session spoke with, is no longer configured, so it speaks with ${voiceServerLabel(current)}.`,
    );
  }
  if (state.voiceServerNote?.sessionId === s.id) notes.push(state.voiceServerNote.text);
  els.voiceServerNote.textContent = notes.join(" ");
}

// Another Chatterbox server picked: the voice stays if that server has it, else the
// server gives the session one it has, and the page says which. Its voices are then
// listed (only that server is asked).
async function chooseVoiceServer(server) {
  const s = state.session;
  if (!s || server === sessionVoiceServer(s)) return;
  const before = s.voice;
  state.voiceServerNote = null;
  if (!(await patchSession({ chatterbox_server: server }))) return;
  if (state.session?.id !== s.id) return;
  if (state.session.voice !== before) {
    state.voiceServerNote = {
      sessionId: s.id,
      text: `${voiceServerLabel(server)} has no voice “${shortVoice(before)}”, so this session now speaks with “${shortVoice(state.session.voice)}”.`,
    };
    renderSettings();
  }
  await loadVoices();
}

// The speech recognisers this server runs (from the health check); the session's own
// is shown even when the server no longer runs it, marked so.
function renderSttEngine(s) {
  const engines = state.health?.stt_engines ?? [s.stt_engine];
  els.sttEngine.replaceChildren();
  for (const name of engines.includes(s.stt_engine) ? engines : [...engines, s.stt_engine]) {
    const label = engines.includes(name)
      ? (STT_NAMES[name] ?? name)
      : `${name[0].toUpperCase()}${name.slice(1)} (not available on this server)`;
    const option = el("option", "", label);
    option.value = name;
    els.sttEngine.append(option);
  }
  els.sttEngine.value = s.stt_engine;
  els.sttHint.textContent = engines.includes("parakeet")
    ? STT_HINT
    : "This server runs Whisper only (Parakeet is switched off or not installed).";
}

// Noise suppression, where the server has it (from the health check; taken to be
// there until the check says otherwise). Elsewhere the box is off and cannot be
// ticked, and says why; the session keeps its setting for a server that has it.
function renderNoiseFilter(s) {
  const available = state.health?.noise_filter ?? true;
  els.noiseFilter.disabled = !available;
  els.noiseFilter.checked = available && s.noise_filter;
  els.noiseHint.textContent = available
    ? NOISE_HINT
    : "Not available on this server: its noise suppression library is not installed.";
}

// The text for the prompt field: what was typed and not stored yet, else the session's.
function promptText(session) {
  const draft = state.promptDraft;
  return draft?.sessionId === session.id ? draft.text : session.system_prompt;
}

// A session text with a built-in default, in a field of its own: the session has
// `key` (its own text, null for the built-in one), `key_effective` (the text in use)
// and `key_default`. The field shows what was typed and not stored yet, else the text
// in use. It can be read and edited while the setting that uses it is off (`active`),
// but looks inactive and says so (`describe`); Reset is offered while the text is not
// the built-in one. `tidy` makes typed text what the server would use of it.
//
// The text is stored as for the system prompt: when the field loses focus, its
// section is left or the panel closes, if it differs from the text in use. Empty text,
// or the built-in one, is stored as "use the built-in one".
function defaultText({ key, field, box, reset, status, active, describe, tidy }) {
  const text = {
    draft: null, // typed and not stored yet: { sessionId, text }
    saving: null, // the text being sent

    unsaved(session) {
      return text.draft !== null && text.draft.sessionId === session?.id;
    },

    show(session) {
      if (document.activeElement !== field) {
        field.value = text.unsaved(session) ? text.draft.text : session[`${key}_effective`];
      }
      text.render();
    },

    render() {
      const s = state.session;
      const on = active(s);
      const own = tidy(field.value) !== s[`${key}_default`];
      box.classList.toggle("inactive", !on);
      reset.disabled = !own;
      status.textContent = describe(own ? "Your own text" : "The default text", on);
    },

    async save() {
      const session = state.session;
      if (!session) return;
      const typed = field.value;
      if (tidy(typed) === session[`${key}_effective`]) {
        if (text.unsaved(session)) text.draft = null;
        return;
      }
      if (typed === text.saving) return;
      text.draft = { sessionId: session.id, text: typed };
      text.saving = typed;
      const saved = await patchSession({ [key]: typed });
      text.saving = null;
      if (saved && text.draft?.text === typed) {
        text.draft = null;
        renderSettings();
      } else if (!saved && text.draft?.text === typed) {
        setSettingsNote(
          `${els.settingsNote.textContent.replace(/[.\s]*$/, ".")} Your text is kept and saved when you leave the field or close Settings.`,
          true,
        );
      }
    },

    reset() {
      field.value = state.session[`${key}_default`];
      text.render();
      text.save();
    },
  };
  field.addEventListener("input", () => {
    if (state.session) {
      text.draft = { sessionId: state.session.id, text: field.value };
      text.render();
    }
  });
  field.addEventListener("blur", text.save);
  field.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) text.save();
  });
  reset.addEventListener("click", text.reset);
  return text;
}

// The instruction added for sound tags, under its checkbox.
const soundTagText = defaultText({
  key: "sound_tag_prompt",
  field: els.soundTagPrompt,
  box: els.soundTagField,
  reset: els.resetSoundTags,
  status: els.soundTagState,
  active: (s) => s.sound_tags,
  describe: (which, on) =>
    on ? `${which}; used from the next reply.` : `${which}; not used while the option is off.`,
  tidy: (typed) => typed.trim(),
});

// What the model gets when you say nothing for a while, under the timer. The server
// sends it on one line, as it is stored.
const silenceText = defaultText({
  key: "silence_message",
  field: els.silenceMessage,
  box: els.silenceMessageField,
  reset: els.resetSilenceMessage,
  status: els.silenceMessageState,
  active: (s) => s.silence_timeout > 0,
  describe: (which, on) =>
    on
      ? `${which}; used the next time the time is up.`
      : `${which}; not used while the timer is set to “Wait for me”.`,
  tidy: (typed) => typed.trim().replace(/\s+/g, " "),
});

// What the model is asked at the end of the chat for a summary there.
const compactionText = defaultText({
  key: "compaction_prompt",
  field: els.compactionPrompt,
  box: els.compactionPromptField,
  reset: els.resetCompactionPrompt,
  status: els.compactionPromptState,
  active: (s) => s.compaction === "chat",
  describe: (which, on) =>
    on
      ? `${which}; used for the next compaction.`
      : `${which}; not used while the summary is written in a request of its own.`,
  tidy: (typed) => typed.trim(),
});

// -- compaction: how the summary of the earlier conversation is written --

// What each way of writing the summary does and costs, under its choice.
const COMPACTION_HINTS = {
  separate:
    "The summary instructions and the messages that go are sent on their own: the model reads all of them again, which takes long on a slow server, and the next reply reads the whole conversation again too.",
  chat: "The question is put at the end of the conversation the model has already read, so it reads only the question: much faster on a slow server, but the model may be slow to leave its role if the instruction is not firm.",
};

function renderCompaction(s) {
  els.compaction.value = s.compaction;
  els.compactionHint.textContent = COMPACTION_HINTS[s.compaction] ?? "";
  els.compactionKeep.value = String(s.compaction_keep);
  compactionText.show(s);
  renderCompactNote();
}

// A compaction of the session shown is under way: in its call, or asked for here or
// in another page without a call.
function compactBusy() {
  if (state.compactRequest) return true;
  if (inCall()) return state.compacting;
  return Boolean(state.session?.compacting);
}

function renderCompactNote() {
  const busy = compactBusy();
  els.compactNow.disabled = busy || !state.session;
  const note = busy ? { text: "Compacting…", error: false } : state.compactNote;
  els.compactNote.textContent = note?.text ?? "";
  els.compactNote.classList.toggle("error", Boolean(note?.error));
  renderSectionStates();
}

// What a compaction did: how many messages went into the summary and how many stay.
function compactedText({ folded, kept }) {
  const went = folded === 1 ? "1 message" : `${folded} messages`;
  if (!kept) return `Compacted: ${went} went into the summary; none stay word for word.`;
  const stay = kept === 1 ? "the newest message stays" : `the newest ${kept} stay`;
  return `Compacted: ${went} went into the summary, and ${stay} word for word.`;
}

// "Compact now": during a call the call folds and tells how it goes (see
// `onCompaction`); without one the server writes the summary and answers with it.
async function compactNow() {
  const session = state.session;
  if (!session || compactBusy()) return;
  compactionText.save();
  state.compactRequest = true;
  state.compactNote = null;
  renderCompactNote();
  const ended = state.compactionsEnded;
  try {
    const result = await api("POST", `/api/sessions/${session.id}/compact`);
    if (result.state === "done") {
      state.compactNote = { text: compactedText(result), error: false };
      showSummary({ sessionId: session.id }, result.summary, result.summary_upto);
    } else if (inCall() && state.compactionsEnded === ended) {
      // Until the call says it is done; a quick fold may have said so already.
      state.compacting = true;
      renderStatus();
    }
  } catch (err) {
    // Too little to compact, or one running already, is no failure.
    const refused = err.status === 409;
    state.compactNote = {
      text: refused ? err.message : `Could not compact: ${err.message}`,
      error: !refused,
    };
  } finally {
    state.compactRequest = false;
    renderCompactNote();
  }
}

// The outcome of the last change if there is one, else a reminder during a call.
// While a press in the panel is held it waits (see `pressing`).
function renderSettingsNote() {
  if (state.pressing) return;
  const note = state.settingsNote ?? {
    text: inCall() ? "Changes apply from the next turn." : "",
    error: false,
  };
  els.settingsNote.textContent = note.text;
  els.settingsNote.classList.toggle("error", note.error);
}

function setSettingsNote(text, error = false) {
  state.settingsNote = text ? { text, error } : null;
  renderSettingsNote();
}

// The session's model or voice is no longer offered (only known while the lists load).
function renderSettingsNotice() {
  const s = state.session;
  const missing = [];
  const listing = modelsOf(sessionServer(s));
  if (listing && !listing.error && listing.models.length && !hasModel(listing, s.model)) {
    const where = manyServers() ? `on ${listing.server}` : "in Ollama";
    missing.push(`model “${shortModel(s.model)}” is not installed ${where}`);
  }
  if (voicesOfSession(s) && state.voices.length && !state.voices.includes(s.voice)) {
    const by = voiceServerLabel(sessionVoiceServer(s)) ?? "Chatterbox";
    missing.push(`voice “${shortVoice(s.voice)}” is not offered by ${by}`);
  }
  const text = missing.length
    ? `This session's ${missing.join(" and its ")}. Pick another in Settings.`
    : null;
  setNotice("settings", "warn", text);
}

// The title is the session's name, else its last message, as the server shortens it.
// Pressing it renames the session.
function renderTitle() {
  const title = state.session.title;
  els.title.textContent = title ?? "Untitled session";
  els.title.title = title ? `${title} (press to rename)` : "Press to name this session";
  els.title.classList.toggle("untitled", !title);
  els.title.disabled = false;
  document.title = title ? `${title} · voicedm` : "voicedm";
}

function renderSession() {
  els.openSettings.disabled = false;
  renderTitle();
  renderSettings();
  renderTranscript();
}

// -- the session's name: one the person types, else one the model gives after a call --

function startRename() {
  if (!state.session) return;
  els.titleInput.value = state.session.name ?? "";
  els.titleInput.placeholder = state.session.title ?? "Name this session";
  els.title.hidden = true;
  els.titleInput.hidden = false;
  els.titleInput.focus();
  els.titleInput.select();
}

// Store the name typed (`save`), or leave it as it was. An empty name clears it: the
// title is then the last message again, until the model names the session.
async function finishRename(save) {
  if (els.titleInput.hidden) return;
  els.titleInput.hidden = true;
  els.title.hidden = false;
  const name = els.titleInput.value.trim().replace(/\s+/g, " ");
  if (!save || !state.session || name === (state.session.name ?? "")) return;
  const id = state.session.id;
  try {
    const updated = await api("PATCH", `/api/sessions/${id}`, { name });
    if (state.session?.id === id) {
      state.session.name = updated.name;
      state.session.title = updated.title;
      renderTitle();
    }
    await loadSessions().catch(() => {});
  } catch (err) {
    if (!sessionGone(err)) setNotice("sessions", "error", `Not renamed: ${err.message}`);
  }
}

// The server is done with the session of the call that ended here: show the name it
// may have given it.
async function showName(id) {
  await loadSessions();
  const entry = state.sessions.find((s) => s.id === id);
  if (entry && state.session?.id === id && !inCall()) {
    state.session.name = entry.name;
    state.session.title = entry.title;
    renderTitle();
  }
}

// The server stored a message of `call`: it is now the session's title unless the
// session has a name, and the session's entry in the list has a new count and time.
async function showSaved(call) {
  try {
    await loadSessions();
  } catch {
    return; // the next save or the end of the call tries again
  }
  const entry = state.sessions.find((s) => s.id === call.sessionId);
  if (entry && state.call === call && state.session?.id === entry.id) {
    state.session.title = entry.title;
    renderTitle();
  }
}

// Store changed settings of the session shown; true if they were stored.
async function patchSession(changes) {
  const id = state.session.id;
  try {
    const updated = await api("PATCH", `/api/sessions/${id}`, changes);
    if (state.session.id !== id) return true;
    // Keep the live transcript; take the settings from the server.
    const { messages, ...fields } = updated;
    Object.assign(state.session, fields);
    if (!inCall()) state.session.messages = messages;
    let when = "from the next turn";
    if ("stt_engine" in changes) when = "from the next call";
    if ("noise_filter" in changes) when = "now";
    if ("vad_level" in changes) when = "from the next thing you say";
    if ("silence_timeout" in changes) when = "now";
    if ("silence_message" in changes) when = "the next time you say nothing";
    if ("chatterbox_server" in changes) when = "from the next reply";
    setSettingsNote(inCall() ? `Saved; applies ${when}.` : "Saved.");
    renderSettings();
    await loadSessions().catch(() => {});
    return true;
  } catch (err) {
    if (sessionGone(err)) return false;
    setSettingsNote(`Not saved: ${err.message}`, true);
    renderSettings();
    return false;
  }
}

// Store the system prompt as typed and the saved prompt it belongs to, where they
// differ from the session's. Called when the field loses focus, when the panel closes
// (both can happen at once) and after a saved prompt is picked, saved or updated.
async function savePrompt() {
  const session = state.session;
  if (!session) return;
  const text = els.prompt.value;
  const changes = {};
  if (text !== session.system_prompt) changes.system_prompt = text;
  // Only once the saved prompts are known: before that none can be told apart.
  const promptId = chosenPrompt()?.id ?? null;
  if (state.promptsLoaded && promptId !== session.prompt_id) changes.prompt_id = promptId;
  const key = JSON.stringify(changes);
  if (key === state.promptSaving) return;
  if (!("system_prompt" in changes)) {
    if (state.promptDraft?.sessionId === session.id) state.promptDraft = null;
    if (!("prompt_id" in changes)) return;
  } else {
    state.promptDraft = { sessionId: session.id, text };
  }
  state.promptSaving = key;
  const saved = await patchSession(changes);
  state.promptSaving = null;
  if (saved && state.promptDraft?.text === text) {
    state.promptDraft = null;
  } else if (!saved && "system_prompt" in changes && state.promptDraft?.text === text) {
    setSettingsNote(
      `${els.settingsNote.textContent.replace(/[.\s]*$/, ".")} Your text is kept and saved when you leave the field or close Settings.`,
      true,
    );
  }
}

// -- saved prompts --

// The saved prompt the text in the field belongs to: the one picked, saved or updated
// last for this session (the session remembers it), else one with that same text.
function chosenPrompt() {
  const session = state.session;
  if (!session) return null;
  const choice = state.promptChoice;
  const id = choice?.sessionId === session.id ? choice.id : session.prompt_id;
  const picked = state.prompts.find((p) => p.id === id);
  return picked ?? state.prompts.find((p) => p.text === els.prompt.value) ?? null;
}

function renderSavedPrompts() {
  const chosen = chosenPrompt();
  // A prompt found by its text stays the chosen one as the text is edited.
  if (chosen && state.promptChoice?.id !== chosen.id) choosePrompt(chosen.id);
  const changed = chosen !== null && chosen.text !== els.prompt.value;
  els.savedPrompt.replaceChildren();
  if (!chosen) {
    let label = state.prompts.length ? "Custom text (not saved)" : "No saved prompts yet";
    if (!state.promptsLoaded) {
      label = state.promptsFailed ? "Saved prompts not loaded" : "Loading the saved prompts…";
    }
    els.savedPrompt.append(el("option", "", label));
    els.savedPrompt.firstChild.value = "";
  }
  for (const p of state.prompts) {
    const option = el("option", "", p === chosen && changed ? `${p.name} (changed)` : p.name);
    option.value = String(p.id);
    els.savedPrompt.append(option);
  }
  els.savedPrompt.value = chosen ? String(chosen.id) : "";
  els.savedPrompt.disabled = !state.prompts.length || state.promptBusy;
  // Offered whenever there is a saved prompt to save over; usable once the text differs.
  els.updatePrompt.hidden = !chosen;
  els.updatePrompt.disabled = !changed || state.promptBusy;
  if (chosen) els.updatePrompt.textContent = `Update “${chosen.name}”`;
  els.renamePrompt.hidden = els.deletePrompt.hidden = !chosen;
  for (const button of [els.saveNewPrompt, els.renamePrompt, els.deletePrompt, els.nameSave]) {
    button.disabled = state.promptBusy;
  }
  els.promptActions.hidden = state.naming !== null;
  els.nameForm.hidden = state.naming === null;
  renderSectionStates();
}

async function loadPrompts() {
  state.promptsFailed = false;
  try {
    state.prompts = await api("GET", "/api/prompts");
    state.promptsLoaded = true;
  } catch (err) {
    state.promptsFailed = true;
    setSettingsNote(`Cannot load the saved prompts: ${err.message}`, true);
  }
  if (state.session) renderSavedPrompts();
}

// How the last change to the saved prompts went, next to their buttons.
function setPromptNote(text, error = false) {
  els.promptNote.textContent = text ?? "";
  els.promptNote.classList.toggle("error", error);
}

function choosePrompt(id) {
  state.promptChoice = { sessionId: state.session.id, id };
}

// Picking a saved prompt copies its text into the session's prompt.
function pickPrompt() {
  const prompt = state.prompts.find((p) => String(p.id) === els.savedPrompt.value);
  if (!prompt) return;
  const text = els.prompt.value;
  const unsaved = text.trim() && !state.prompts.some((p) => p.text === text);
  if (unsaved && !confirm("Replace the current text? It is not saved as a prompt.")) {
    renderSavedPrompts();
    return;
  }
  choosePrompt(prompt.id);
  els.prompt.value = prompt.text;
  state.promptDraft = { sessionId: state.session.id, text: prompt.text };
  renderSavedPrompts();
  savePrompt();
}

function startNaming(kind) {
  state.naming = kind;
  setPromptNote(null);
  els.promptName.value = kind === "rename" ? (chosenPrompt()?.name ?? "") : "";
  renderSavedPrompts();
  els.promptName.focus();
}

function stopNaming() {
  state.naming = null;
  renderSavedPrompts();
}

// Run a change to the saved prompts and show how it went; true if it worked. One at a
// time: the buttons are disabled meanwhile, so a double click sends it once.
async function changePrompts(request, done) {
  if (state.promptBusy) return false;
  state.promptBusy = true;
  renderSavedPrompts();
  try {
    const result = await request();
    await loadPrompts();
    setPromptNote(done(result));
    return true;
  } catch (err) {
    // A taken name says enough by itself.
    setPromptNote(err.status === 409 ? err.message : `Not saved: ${err.message}`, true);
    await loadPrompts();
    return false;
  } finally {
    state.promptBusy = false;
    renderSavedPrompts();
  }
}

// The name field's Save: the text in the field under a new name, or a new name for
// the selected prompt. The field stays open when the name is refused.
async function submitName(event) {
  event.preventDefault();
  const name = els.promptName.value.trim();
  if (!name) return;
  const chosen = chosenPrompt();
  let ok;
  if (state.naming === "rename" && chosen) {
    ok = await changePrompts(
      () => api("PATCH", `/api/prompts/${chosen.id}`, { name }),
      (p) => `Renamed to “${p.name}”.`,
    );
  } else {
    const text = els.prompt.value;
    ok = await changePrompts(
      () => api("POST", "/api/prompts", { name, text }),
      (p) => {
        choosePrompt(p.id);
        return `Saved as “${p.name}”.`;
      },
    );
  }
  if (ok) {
    stopNaming();
    savePrompt(); // the session now belongs to the new prompt
  }
}

async function updateChosenPrompt() {
  const chosen = chosenPrompt();
  if (!chosen) return;
  const text = els.prompt.value;
  const ok = await changePrompts(
    () => api("PATCH", `/api/prompts/${chosen.id}`, { text }),
    (p) => {
      choosePrompt(p.id);
      return `Updated “${p.name}”.`;
    },
  );
  if (ok) savePrompt();
}

async function deleteChosenPrompt() {
  const chosen = chosenPrompt();
  if (!chosen) return;
  const question = `Delete the saved prompt “${chosen.name}”? Sessions keep their text.`;
  if (!confirm(question)) return;
  await changePrompts(
    () => api("DELETE", `/api/prompts/${chosen.id}`),
    () => {
      choosePrompt(null);
      // The server forgot it for the session too.
      if (state.session.prompt_id === chosen.id) state.session.prompt_id = null;
      return `Deleted “${chosen.name}”.`;
    },
  );
}

function openSettings() {
  closeDrawer();
  loadPrompts(); // they may have been changed on another device
  loadPhotoSettings(); // of the app: they may have been changed on another device
  loadAppSettings(); // the same
  loadGroups(); // the same
  loadTools(); // the same
  // The only time the page asks Chatterbox anything by itself (see state.voices).
  state.voiceServerNote = null;
  loadVoices();
  // An outcome from the last time the panel was open is old news, unless the
  // prompt typed then is still not stored.
  const drafts = [state.promptDraft, soundTagText.draft, silenceText.draft, compactionText.draft];
  const unsaved = drafts.some(
    (draft) => draft && draft.sessionId === state.session?.id,
  );
  if (!unsaved) setSettingsNote(null);
  state.naming = null;
  setPromptNote(null);
  if (!state.unloading) setUnloadNote(null);
  if (!compactBusy()) state.compactNote = null;
  renderCompactNote();
  renderSavedPrompts();
  // On a wider screen it opens on the section shown last; on a phone on the list,
  // with each section's state, one press from any of them.
  state.settingsList = true;
  els.settings.showModal();
  showSection(storedSection() ?? state.settingsSection);
}

// Settings opened at a section from elsewhere in the page (such as a notice's link):
// that section in sight, on a phone too.
function openSettingsAt(name) {
  if (!els.settings.open) openSettings();
  const left = state.settingsSection;
  state.settingsList = false;
  showSection(name);
  if (left !== state.settingsSection) leaveSection(left);
}

// -- settings sections --

// Settings is a list of sections. On a wider screen the list is a column of tabs
// (a vertical tablist) beside the section shown. On a phone the list is a screen of
// its own, a row per section with its state in a line under the name; a row opens its
// section in the whole sheet, with Back at the top, and Back, Escape (and the
// system's back, which a browser that closes dialogs with it sends as Escape) go back
// to the list.
//
// The section last shown, so Settings opens on it again (also after a reload). Storage
// can be blocked; then it is only remembered until the page is loaded again.
const SETTINGS_SECTION_KEY = "voicedm-settings-tab";
// Sections remembered by the names of the tabs Settings had before.
const OLD_SECTIONS = { speech: "voice", sounds: "voice" };
const sectionRows = [...els.settingsTabs.querySelectorAll(".settings-tab")];
const phoneLayout = window.matchMedia("(max-width: 720px)");

function sectionRow(name) {
  return sectionRows.find((row) => row.dataset.section === name) ?? null;
}

function sectionName(name) {
  return sectionRow(name).querySelector(".settings-tab-name").textContent;
}

function storedSection() {
  let name = null;
  try {
    name = localStorage.getItem(SETTINGS_SECTION_KEY);
  } catch {
    return null;
  }
  name = OLD_SECTIONS[name] ?? name;
  return sectionRow(name) ? name : null;
}

// Whether the list and a section are screens of their own (a phone).
function onPhone() {
  return phoneLayout.matches;
}

// Whether the section is in sight: Settings is open on it, and on a phone not on the
// list.
function sectionInSight(name) {
  return (
    els.settings.open &&
    state.settingsSection === name &&
    !(onPhone() && state.settingsList)
  );
}

function showSection(name) {
  const shown = sectionRow(name) ?? sectionRows[0];
  state.settingsSection = shown.dataset.section;
  for (const row of sectionRows) $(row.getAttribute("aria-controls")).hidden = row !== shown;
  try {
    localStorage.setItem(SETTINGS_SECTION_KEY, state.settingsSection);
  } catch {
    // Not remembered; nothing else changes.
  }
  renderSettingsLayout();
}

// The roles follow the layout: tabs and tab panels beside each other on a wider
// screen; on a phone, where the list and a section are never seen together, the rows
// are plain buttons (described by their state line) and a section is plain content
// under its name as the heading. What is out of sight is `display: none`, so it is
// never reached.
function renderSettingsLayout() {
  const phone = onPhone();
  const inSection = phone && !state.settingsList;
  els.settings.dataset.view = phone ? (inSection ? "section" : "list") : "split";
  if (phone) {
    els.settingsTabs.removeAttribute("role");
    els.settingsTabs.removeAttribute("aria-orientation");
  } else {
    els.settingsTabs.setAttribute("role", "tablist");
    els.settingsTabs.setAttribute("aria-orientation", "vertical");
  }
  for (const row of sectionRows) {
    const selected = row.dataset.section === state.settingsSection;
    const panel = $(row.getAttribute("aria-controls"));
    if (phone) {
      row.removeAttribute("role");
      row.removeAttribute("aria-selected");
      row.setAttribute("aria-describedby", `${row.id}-state`);
      row.tabIndex = 0;
      panel.removeAttribute("role");
      panel.removeAttribute("aria-labelledby");
    } else {
      row.setAttribute("role", "tab");
      row.setAttribute("aria-selected", String(selected));
      row.removeAttribute("aria-describedby");
      row.tabIndex = selected ? 0 : -1;
      panel.setAttribute("role", "tabpanel");
      panel.setAttribute("aria-labelledby", row.id);
    }
  }
  // The screen of a tool or a group has its own Back, to its list: one Back at a time.
  els.settingsBack.hidden = !inSection || editorShown() !== undefined;
  // On a phone a section's heading has its icon from the list, as decoration.
  if (inSection) {
    const icon = sectionRow(state.settingsSection)
      .querySelector(".settings-tab-icon")
      .cloneNode(true);
    // Without the line breaks between its shapes, so the heading's text is the name.
    for (const node of [...icon.childNodes]) if (node.nodeType === Node.TEXT_NODE) node.remove();
    els.settingsHeading.replaceChildren(icon, sectionName(state.settingsSection));
  } else {
    els.settingsHeading.textContent = "Settings";
  }
  watchMemory();
}

// A section picked by a press or a key. On a phone it opens over the list, the focus
// on its heading; on a wider screen picking the section shown changes nothing.
function pickSection(name) {
  const left = state.settingsSection;
  if (!onPhone() && name === left) {
    sectionRow(name).focus();
    return;
  }
  if (onPhone()) {
    state.settingsList = false;
    showSection(name);
    els.settingsHeading.focus();
    $(sectionRow(name).getAttribute("aria-controls")).scrollTop = 0;
  } else {
    showSection(name);
    sectionRow(name).focus();
  }
  if (left !== name) leaveSection(left);
}

// Back to the list from a section on a phone, the focus on the section's row.
function backToSections() {
  if (!onPhone() || state.settingsList) return;
  state.settingsList = true;
  renderSettingsLayout();
  sectionRow(state.settingsSection).focus();
  leaveSection(state.settingsSection);
}

// A field hidden with its section is not always left with a blur; store what was
// typed in it as if it was.
function leaveSection(name) {
  if (name === "prompt") savePrompt();
  if (name === "voice") soundTagText.save();
  if (name === "silence") silenceText.save();
  if (name === "photos") savePhotoTexts();
  if (name === "compaction") compactionText.save();
}

// A turn of the phone or a resized window can change the layout while Settings is
// open: a section that has the focus stays in sight on a phone.
function changeSettingsLayout() {
  if (onPhone() && els.settings.open) {
    const panel = $(sectionRow(state.settingsSection).getAttribute("aria-controls"));
    state.settingsList = !panel.contains(document.activeElement);
  }
  renderSettingsLayout();
}

// The line under each section's name in the phone's list: its state in a few words,
// where there is something worth showing.
function renderSectionStates() {
  const s = state.session;
  const lines = {};
  if (s) {
    const chosen = chosenPrompt();
    const text = els.prompt.value.trim();
    lines.prompt = chosen ? chosen.name : (text.split("\n")[0] || "None");
    lines.model = `${shortModel(shownModel(s).name)} · ${contextLabel(s)}`;
    lines.voice = voiceLabel(s);
    const engine = s.stt_engine[0].toUpperCase() + s.stt_engine.slice(1);
    const noise = s.noise_filter && (state.health?.noise_filter ?? true);
    const level = VAD_LEVEL_NAMES[s.vad_level] ?? "";
    const filter = noise ? " · noise filter" : "";
    lines.listening = `${engine} · ${s.vad_stop_ms / 1000} s pause${level}${filter}`;
    lines.silence = s.silence_timeout ? `After ${duration(s.silence_timeout)}` : "Off";
    lines.compaction = compactBusy()
      ? "Compacting…"
      : (els.compaction.selectedOptions[0]?.textContent ?? "");
  }
  if (state.photo) {
    lines.photos = state.photo.model ? shortModel(state.photo.model) : "None";
  }
  if (state.nameSessions !== null) {
    lines.sessions = state.nameSessions ? "Named by themselves" : "Not named by themselves";
  }
  lines.random = randomStateLine();
  lines.tools = toolsStateLine();
  for (const row of sectionRows) {
    row.querySelector(".settings-tab-state").textContent = lines[row.dataset.section] ?? "";
  }
}

// "15 seconds", "1 minute", "5 minutes"
function duration(seconds) {
  if (seconds < 60) return `${seconds} seconds`;
  const minutes = Math.round(seconds / 60);
  return minutes === 1 ? "1 minute" : `${minutes} minutes`;
}

// -- unloading models --

function setUnloadNote(text, error = false) {
  els.unloadNote.textContent = text ?? "";
  els.unloadNote.classList.toggle("error", error);
}

// "a", "a and b", "a, b and c"
function joined(items) {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}

// What an unload did, from the server's answer: one entry per Ollama server with the
// models it unloaded and, if something failed there, why (naming the server).
function unloadOutcome(results) {
  const parts = [];
  for (const { server, unloaded } of results) {
    if (!unloaded.length) continue;
    const where = manyServers() ? ` from ${serverLabel(server)}` : "";
    parts.push(`Unloaded ${joined(unloaded.map(shortModel))}${where}.`);
  }
  const errors = results.filter((entry) => entry.error).map((entry) => entry.error);
  if (!parts.length && !errors.length) return { text: "Nothing was loaded.", error: false };
  if (parts.length && inCall()) parts.push("The next reply loads the model again.");
  if (!parts.length) parts.push("Nothing was unloaded.");
  return { text: [...parts, ...errors].join(" "), error: errors.length > 0 };
}

async function unloadModels() {
  if (state.unloading) return;
  state.unloading = true;
  els.unloadModels.disabled = true;
  setUnloadNote("Unloading…");
  try {
    const { text, error } = unloadOutcome(await api("POST", "/api/models/unload"));
    setUnloadNote(text, error);
  } catch (err) {
    setUnloadNote(`Could not unload: ${err.message}`, true);
  } finally {
    state.unloading = false;
    els.unloadModels.disabled = false;
  }
  // Ollama can take a moment to let a model go.
  if (memoryShown()) refreshMemory();
  setTimeout(() => memoryShown() && refreshMemory(), 2000);
}

// -- memory in use --

const MEMORY_REFRESH_MS = 10000;

// Shown in Server memory, and in Model when the session's model did not fit on the
// graphics card (see renderContextMemory).
function memoryShown() {
  return sectionInSight("memory") || sectionInSight("model");
}

// The figures are read while their section is in sight: at once (showing the last reading
// until the answer comes) and then every 10 seconds, and not at all otherwise.
function watchMemory() {
  clearInterval(state.memoryTimer);
  state.memoryTimer = null;
  if (!memoryShown()) return;
  // What Max comes to is asked again each time Model comes into sight: the model's
  // server may answer now.
  if (sectionInSight("model")) refreshContext(true);
  renderContextUsage();
  renderMemory();
  renderContextMemory();
  refreshMemory();
  state.memoryTimer = setInterval(refreshMemory, MEMORY_REFRESH_MS);
}

function gigabytes(bytes) {
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
}

// Where a model's memory is: on the graphics card, in the main memory, or both.
function memoryPlace(size, vram) {
  if (size === null || vram === null) return null;
  if (vram >= size) return "all on the graphics card";
  if (vram === 0) return "all in RAM";
  return `${gigabytes(vram)} on the graphics card, ${gigabytes(size - vram)} in RAM`;
}

function unloadsIn(seconds) {
  if (seconds === null) return null;
  if (seconds < 0) return "stays loaded, no time limit";
  if (seconds < 60) return "unloads within a minute";
  const minutes = Math.round(seconds / 60);
  // No-break spaces keep the time on one line.
  if (minutes < 60) return `unloads in ${minutes}\u00a0min`;
  if (minutes < 48 * 60) {
    const rest = minutes % 60;
    return `unloads in ${Math.floor(minutes / 60)}\u00a0h${rest ? `\u00a0${rest}\u00a0min` : ""}`;
  }
  return `unloads in ${Math.round(minutes / 1440)}\u00a0days`;
}

function memoryGroup(title, total) {
  const group = el("div", "memory-group");
  const head = el("div", "memory-group-head");
  head.append(el("span", "memory-title", title));
  if (total) head.append(el("span", "memory-total", total));
  group.append(head);
  return group;
}

function memoryLine(name, amount, details) {
  const item = el("li", "memory-item");
  item.append(el("span", "memory-name", name), el("span", "memory-amount", amount ?? ""));
  if (details) item.append(el("small", null, details));
  return item;
}

function serverMemory({ server, models, error }, many) {
  const known = models.filter((m) => m.size !== null);
  const total = known.length ? `${gigabytes(known.reduce((sum, m) => sum + m.size, 0))} in total` : null;
  const group = memoryGroup(many ? `Ollama on ${serverLabel(server) ?? server}` : "Ollama", total);
  if (error) {
    group.append(el("p", "memory-empty error", error));
  } else if (!models.length) {
    group.append(el("p", "memory-empty", "Nothing loaded."));
  } else {
    const list = el("ul");
    for (const m of models) {
      const context = m.context ? `${Math.round(m.context / 1024)}k context` : null;
      const details = [memoryPlace(m.size, m.vram), context, unloadsIn(m.expires_in)];
      const amount = m.size === null ? null : gigabytes(m.size);
      list.append(memoryLine(shortModel(m.name), amount, details.filter(Boolean).join(" · ")));
    }
    group.append(list);
  }
  return group;
}

function hostMemory({ total, available, process }) {
  const group = memoryGroup("This machine (where voicedm runs)");
  const list = el("ul");
  if (total !== null) {
    const free = available === null ? "" : `${gigabytes(available)} free of `;
    list.append(memoryLine("RAM", `${free}${gigabytes(total)}`));
  }
  if (process !== null) {
    const what = "including the speech models it has loaded";
    list.append(memoryLine("voicedm itself", gigabytes(process), what));
  }
  if (list.children.length) group.append(list);
  else group.append(el("p", "memory-empty", "Cannot be read here."));
  return group;
}

function renderMemory() {
  // A new height moves what is below; a held press would miss its button.
  if (state.pressing) return;
  const memory = state.memory;
  if (!memory) {
    els.memory.replaceChildren(el("p", "memory-empty", "Checking…"));
  } else if (memory.error) {
    els.memory.replaceChildren(el("p", "memory-empty error", `Cannot check: ${memory.error}`));
  } else {
    const many = memory.servers.length > 1;
    els.memory.replaceChildren(
      ...memory.servers.map((entry) => serverMemory(entry, many)),
      hostMemory(memory.host),
    );
  }
}

async function refreshMemory() {
  if (document.hidden) return;
  if (sectionInSight("memory")) refreshContext(true);
  const request = ++state.memoryRequest;
  let memory;
  try {
    memory = await api("GET", "/api/memory");
  } catch (err) {
    memory = { error: err.message };
  }
  if (request !== state.memoryRequest) return;
  state.memory = memory;
  renderMemory();
  renderContextMemory();
}

// -- context size --

const CONTEXT_MAX = -1;
const CONTEXT_HINT =
  "How much of the conversation the model reads. Larger sizes need more memory and are " +
  "slower; a change reloads the model.";
const MAX_MEMORY =
  "A large context takes memory on the server whether the conversation fills it " +
  "or not, and a model's largest is often more than fits on its graphics card: the server " +
  "then runs part of the model on the CPU and replies get much slower, or the model does " +
  "not load at all. A change reloads the model.";

// "32,768"
function tokenCount(count) {
  return count.toLocaleString("en-US");
}

// "32k", or the whole number when it is not a round one.
function shortTokens(count) {
  return count % 1024 === 0 ? `${count / 1024}k` : tokenCount(count);
}

// What an answer about the context size is for: the stored session (not a model
// still being saved), its server, its choice and whether a call runs on it, whose own
// number then counts.
function contextKey(s) {
  return JSON.stringify([s.id, sessionServer(s), s.model, s.context_size, inCall()]);
}

function contextInfo(s) {
  return state.context?.key === contextKey(s) ? (state.context.info ?? null) : null;
}

// Ask what the session's context size comes to, when what it is for has changed
// since the last answer, or `again`.
async function refreshContext(again = false) {
  const s = state.session;
  if (!s) return;
  const key = contextKey(s);
  if (!again && state.context?.key === key) return;
  const request = ++state.contextRequest;
  if (state.context?.key !== key) state.context = { key, info: null };
  let answer;
  try {
    answer = { key, info: await api("GET", `/api/sessions/${s.id}/context`) };
  } catch (err) {
    answer = { key, info: null, error: err.message };
  }
  if (request !== state.contextRequest) return;
  state.context = answer;
  if (answer.info) state.contextLast = { sessionId: s.id, info: answer.info };
  renderContext();
  renderContextUsage();
  renderSectionStates();
}

// The context size in the section's line: "8k context", "Max context (32k)".
function contextLabel(s) {
  if (s.context_size !== CONTEXT_MAX) return `${shortTokens(s.context_size)} context`;
  const info = contextInfo(s);
  return info ? `Max context (${shortTokens(info.tokens)})` : "Max context";
}

// Max with the number it comes to for the session's model, and the hint under the
// choice: for Max what it is and what it costs, for another size whether the model
// takes that much.
function renderContext() {
  const s = state.session;
  if (!s) return;
  const info = contextInfo(s);
  const max = s.context_size === CONTEXT_MAX;
  const option = els.contextSize.querySelector(`option[value="${CONTEXT_MAX}"]`);
  if (info?.limit) {
    option.textContent = `Max (${tokenCount(info.limit)} tokens)`;
  } else if (info && max) {
    option.textContent = `Max (not found, ${shortTokens(info.tokens)} used)`;
  } else {
    option.textContent = "Max";
  }
  let hint = CONTEXT_HINT;
  if (max) {
    const parts = ["Max is the largest context the model was made for, as its server reports it."];
    if (info?.limit) {
      parts.push(`For this model that is ${tokenCount(info.limit)} tokens; another model has its own.`);
      if (info.tokens !== info.limit) {
        parts.push(`This call uses ${tokenCount(info.tokens)}, as it found when it started.`);
      }
    } else if (info?.problem) {
      parts.push(info.problem);
    } else if (state.context?.key === contextKey(s) && state.context.error) {
      parts.push(`What it comes to could not be checked: ${state.context.error}`);
    }
    parts.push(MAX_MEMORY);
    hint = parts.join(" ");
  } else if (info?.limit && s.context_size > info.limit) {
    hint += ` This model was made for at most ${tokenCount(info.limit)} tokens, so it gets no more.`;
  }
  els.contextHint.textContent = hint;
}

// The session's model loaded now with part of it, or all, off the graphics card,
// from the readings of Server memory: whatever the context size, as a larger one is
// the usual reason.
function renderContextMemory() {
  const s = state.session;
  let text = "";
  const entry = s ? state.memory?.servers?.find((e) => e.server === sessionServer(s)) : null;
  const m = entry?.models.find((loaded) => loaded.name === s.model);
  if (m && m.size !== null && m.vram !== null && m.vram < m.size) {
    const context = m.context ? ` with ${tokenCount(m.context)} tokens of context` : "";
    if (m.vram === 0) {
      text =
        `Loaded now${context}: ${gigabytes(m.size)}, all in RAM, none of it on a graphics ` +
        "card. If the server has one, the model did not fit on it, and replies are much " +
        "slower; a smaller context size may fit.";
    } else {
      const share = Math.floor((m.vram / m.size) * 100);
      text =
        `Loaded now${context}: ${gigabytes(m.size)}, only ${share}% of it on the graphics ` +
        `card (${memoryPlace(m.size, m.vram)}). The rest runs on the CPU, which makes ` +
        "replies much slower; a smaller context size may fit.";
    }
  }
  els.contextMemory.textContent = text;
}

// -- how full the conversation's context is, in Server memory --

// The share of the context from which the meter has the warning colour.
const NEARLY_FULL = 0.9;

// "38%", "under 1%", or "over 100%" once a smaller context size was chosen.
function contextShare(share) {
  if (share > 1) return "over 100%";
  if (share < 0.01) return "under 1%";
  return `${Math.floor(share * 100)}%`;
}

// What the numbers are and as of when, and what has changed since that makes the next
// reply differ.
function contextUsageNotes(s, usage, window) {
  const when = `${inCall() ? "As of" : "Last known, from"} the last finished reply`;
  const next = usage.reasoned
    ? "with its reasoning, which the next reply leaves out"
    : "which the next reply starts from";
  const notes = [
    `${when} (${relativeTime(usage.at)}): ${tokenCount(usage.prompt)} tokens read and ` +
      `${tokenCount(usage.reply)} written, ${next}.`,
  ];
  if (usage.compacted) {
    notes.push("The conversation was compacted since, so it will be less.");
  }
  if (usage.model !== s.model) {
    notes.push(`Counted by ${shortModel(usage.model)}; another model counts a little differently.`);
  }
  if (usage.window !== window) {
    notes.push(`The context was ${tokenCount(usage.window)} tokens then.`);
  }
  return notes;
}

function renderContextUsage() {
  // As renderMemory: nothing moves under a held press.
  if (state.pressing) return;
  const s = state.session;
  const group = memoryGroup("Context of this conversation");
  const last = s && state.contextLast?.sessionId === s.id ? state.contextLast.info : null;
  const info = s ? (contextInfo(s) ?? last) : null;
  const error = s && state.context?.key === contextKey(s) ? state.context.error : null;
  if (error) {
    group.append(el("p", "memory-empty error", `Cannot check: ${error}`));
  } else if (!info) {
    group.append(el("p", "memory-empty late", "Checking…"));
  } else if (!info.usage) {
    const text =
      `No finished reply counted yet. The context holds ${tokenCount(info.window)} tokens; how ` +
      "many are used shows after the next reply.";
    group.append(el("p", "memory-empty", text));
  } else {
    const { usage, window } = info;
    const used = usage.prompt + usage.reply;
    const share = contextShare(used / window);
    const count = `${tokenCount(used)} of ${tokenCount(window)} tokens used`;
    group.querySelector(".memory-group-head").append(el("span", "memory-total", share));
    const meter = el("div", "context-meter");
    meter.classList.toggle("nearly-full", used / window >= NEARLY_FULL);
    meter.setAttribute("role", "meter");
    meter.setAttribute("aria-label", "Context used");
    meter.setAttribute("aria-valuemin", "0");
    meter.setAttribute("aria-valuemax", String(window));
    meter.setAttribute("aria-valuenow", String(Math.min(used, window)));
    meter.setAttribute("aria-valuetext", `${count}, ${share}`);
    const fill = el("div", "context-meter-fill");
    fill.style.width = `${Math.min(100, (used / window) * 100)}%`;
    meter.append(fill);
    group.append(meter, el("p", "context-count", count));
    group.append(el("p", "context-note", contextUsageNotes(s, usage, window).join(" ")));
  }
  const compaction =
    "Before it is full, older messages are compacted into a summary, usually before three " +
    "quarters are used.";
  if (info && !error) group.append(el("p", "context-note", compaction));
  els.contextUsage.replaceChildren(group);
}

// A reply of the call finished: its count is shown at once. While it is in sight the
// server is asked too, for the rest, and so that an answer under way from before the
// reply does not take its place.
function onContextUsage(call, usage) {
  const s = state.session;
  if (s?.id !== call.sessionId) return;
  const last = state.contextLast?.sessionId === s.id ? state.contextLast.info : null;
  for (const info of [contextInfo(s), last]) if (info) info.usage = usage;
  if (!sectionInSight("memory")) return;
  renderContextUsage();
  refreshContext(true);
}

// -- transcript --

function messageNode(role, text, { interrupted = false, model = null } = {}) {
  const item = el("li", `message ${role}`);
  const body = el("span", "body", text);
  item.append(body);
  if (interrupted) item.classList.add("interrupted");
  const meta = [];
  if (model) meta.push(shortModel(model));
  if (interrupted) meta.push("interrupted");
  if (meta.length) item.append(el("span", "meta", meta.join(" · ")));
  return item;
}

// In place of the transcript while there is no session: that it is loading, or that
// it could not be loaded (the reason is a notice) with a button to try again.
function startNode() {
  if (state.start === "loading") return el("li", "empty late", "Loading the conversation…");
  const slow = state.start === "slow";
  const text = slow
    ? "Still loading: the server is slow to answer."
    : "The conversation could not be loaded.";
  const button = el("button", "button", slow ? "Reload the page" : "Try again");
  button.type = "button";
  button.addEventListener("click", slow ? () => location.reload() : retryStart);
  const item = el("li", "empty", text);
  item.append(button);
  return item;
}

function renderTranscript() {
  els.transcript.replaceChildren();
  els.transcript.setAttribute("aria-busy", String(!state.session && state.start === "loading"));
  if (!state.session) {
    els.transcript.append(startNode());
    return;
  }
  const messages = state.session.messages ?? [];
  if (!messages.length && !state.live) {
    const hint = el("li", "empty", "No messages yet. Press Call and start talking.");
    els.transcript.append(hint);
    return;
  }
  if (state.session?.summary) els.transcript.append(summaryNode(state.session.summary));
  for (const m of messages) {
    if (m.kind === "photo") {
      els.transcript.append(...photoMessageNodes(m.content));
      continue;
    }
    // A tool's result, after the words the bot said before calling it; a reply that
    // only called tools has no words to show.
    if (m.role === "tool") {
      els.transcript.append(toolNode(m.tool ?? { name: "tool" }, m.content));
      continue;
    }
    if (m.role === "assistant" && m.tool_calls && !m.content.trim()) continue;
    els.transcript.append(
      m.kind === "silence"
        ? silenceNode()
        : m.kind === "random"
          ? randomNode(m.content, m.random_group)
          : messageNode(m.role, m.content, { interrupted: m.interrupted, model: m.model }),
    );
  }
  scrollTranscript();
}

// A fold of the call's session stored a new summary: show it in place, kept open if
// it was open, without touching the transcript below it.
function showSummary(call, summary, upto) {
  if (state.session?.id !== call.sessionId) return;
  state.session.summary = summary;
  state.session.summary_upto = upto;
  const old = els.transcript.querySelector(".memory");
  const node = summaryNode(summary);
  if (old) {
    node.querySelector("details").open = old.querySelector("details").open;
    old.replaceWith(node);
  } else {
    removeEmptyHint();
    els.transcript.prepend(node);
  }
}

// What the bot remembers of the messages folded out of its context; the messages
// themselves are all still listed.
function summaryNode(text) {
  const item = el("li", "memory");
  const details = el("details");
  details.append(el("summary", null, "Earlier conversation summary"), el("p", null, text));
  item.append(details);
  return item;
}

// Where the bot was told that the user said nothing for a while.
function silenceNode() {
  return el("li", "silence", "You said nothing for a while");
}

// A random message the model got with what the user said, set apart from their words:
// that it was one, its group, and what it said.
function randomNode(text, group) {
  const item = el("li", "random");
  item.append(
    el("span", "random-label", group ? `Random message · ${group}` : "Random message"),
    el("p", null, text),
  );
  return item;
}

function scrollTranscript() {
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

// Live transcript: user speech as Whisper transcribes it, and the bot's reply as the
// LLM generates it. Text not yet spoken is shown muted; it turns solid as the
// server reports each sentence spoken. An interrupted reply keeps the spoken part.

function newLive() {
  // `cut`: the last reply, if it was interrupted, which can still go on. `shownAs`:
  // text on its way as the user's turn, to show as something else where it comes
  // (a photo in the owner's wording, shown as in the built-in one): [{ text, shown }].
  // `turn`: the first item of what the user is saying, for a random message that goes
  // before it; `random`: one that goes after it and came before the words did.
  return { user: null, bot: null, cut: null, shownAs: [], turn: null, random: null };
}

function removeEmptyHint() {
  els.transcript.querySelector(".empty")?.remove();
}

// `text` with the text the server said is on its way shown as it said, each once and
// in order: the server stores it so (see TurnRecorder.expect).
function shownText(text) {
  const live = state.live;
  let shown = text.replace(/\s+/g, " ");
  for (const entry of [...live.shownAs]) {
    const at = entry.text ? shown.indexOf(entry.text) : -1;
    if (at < 0) continue;
    shown = shown.slice(0, at) + entry.shown + shown.slice(at + entry.text.length);
    live.shownAs.splice(live.shownAs.indexOf(entry), 1);
  }
  return shown;
}

function addUserText(text) {
  const live = state.live;
  if (!live || !text.trim()) return;
  text = shownText(text);
  if (nextPhoto(text).at >= 0) {
    for (const part of photoParts(text)) {
      if (part.photo) addPhotoText(part.text);
      else addUserText(part.text);
    }
    return;
  }
  if (live.bot) finishBotReply(false);
  live.cut = null;
  if (!live.user) {
    removeEmptyHint();
    live.user = messageNode("user", "");
    if (live.random) live.random.before(live.user);
    else els.transcript.append(live.user);
    live.turn ??= live.user;
  }
  const body = live.user.querySelector(".body");
  body.textContent = `${body.textContent} ${text.trim()}`.trim();
  scrollTranscript();
}

// The server says a random message goes to the model with what the user just said: right
// before their words or right after them, as it is stored.
function addRandomMessage({ text, group, placement }) {
  const live = state.live;
  if (live.bot) finishBotReply(false);
  live.cut = null;
  removeEmptyHint();
  const node = randomNode(text, group);
  if (placement === "before" && live.turn) live.turn.before(node);
  else els.transcript.append(node);
  if (placement === "after") {
    if (live.turn) live.user = live.turn = null; // what comes next is not of this message
    else live.random = node;
  }
  scrollTranscript();
}

function botReply() {
  const live = state.live;
  if (!live.bot) {
    removeEmptyHint();
    const node = messageNode("assistant", "");
    const pending = el("span", "pending");
    node.querySelector(".body").after(pending);
    // `reasoned`: the words the model has reasoned for this reply (null: none so
    // far), `reasonedBefore` those of its parts before it went on (see
    // `resumeBotReply`); `answered`: the request under way has written text;
    // `settled`: the answer has started or the reply has ended.
    // `segments`: the bubbles of the reply, split by its tool calls, each with where
    // its text starts in `generated`; `node` is the last of them.
    live.bot = {
      node,
      segments: [{ node, from: 0 }],
      tools: [],
      generated: "",
      spoken: "",
      llmActive: false,
      reasoned: null,
      reasonedBefore: 0,
      answered: false,
      settled: false,
    };
    live.user = null;
    live.turn = null;
    live.random = null;
    live.cut = null;
    els.transcript.append(node);
  }
  return live.bot;
}

// Speech that gave no words cut off the reply, which now goes on: the reply is open
// again, without its interrupted mark, and what comes next joins it. A model can start
// the reply over instead (see `startedOver`).
function resumeBotReply() {
  const live = state.live;
  const reply = live.cut;
  live.cut = null;
  if (!reply || live.bot || els.transcript.lastElementChild !== reply.node) return;
  if (reply.segments.length > 1) return; // after a tool: what comes is a new reply
  reply.node.classList.remove("interrupted");
  reply.mark?.remove();
  reply.node.querySelector(".body").after(el("span", "pending"));
  // From where the cut sentence begins (as replies.resume_point on the server).
  reply.spoken = reply.spoken.replace(/\s+[^\p{L}\p{N}\s]+$/u, "");
  reply.before = reply.spoken;
  reply.generated = `${reply.spoken} `;
  reply.llmActive = false;
  // What the model reasons for the rest adds to the count of the reply so far. A
  // request cut off before it wrote anything left nothing in the reply, so its
  // reasoning does not count.
  if (reply.answered) reply.reasonedBefore = reply.reasoned ?? 0;
  else if (reply.reasoned !== null) reply.reasoned = reply.reasonedBefore || null;
  reply.answered = false;
  live.bot = reply;
  renderReasoning(reply);
  renderBotReply(reply);
}

// Whether the text of a reply that went on repeats the start of what came before it
// (as replies.restarted on the server): the model started the reply over.
const RESTART_CHARS = 40;

function startedOver(reply) {
  const before = reply.before.replace(/\s+/g, "").slice(0, RESTART_CHARS);
  const after = reply.generated.slice(reply.before.length).replace(/\s+/g, "");
  if (after.length < before.length) return null; // too early to tell
  return after.startsWith(before);
}

// The part of `generated` after the text matching `spoken`, ignoring whitespace.
function unspokenTail(generated, spoken) {
  const said = spoken.replace(/\s+/g, "");
  let i = 0;
  let j = 0;
  while (i < generated.length && j < said.length) {
    if (/\s/.test(generated[i])) {
      i++;
    } else if (generated[i] === said[j]) {
      i++;
      j++;
    } else {
      break;
    }
  }
  return generated.slice(i);
}

function renderBotReply(reply) {
  const parts = replyParts(reply);
  reply.segments.forEach((segment, k) => {
    const { said, pending } = parts[k];
    segment.node.querySelector(".body").textContent = said;
    const tail = segment.node.querySelector(".pending");
    if (tail) tail.textContent = said ? pending : pending.trimStart();
  });
  scrollTranscript();
}

// The reply's text in its bubbles (a tool call splits it): for each, what has been
// spoken of it and what is still to come. The spoken text is matched to the text
// generated as in `unspokenTail`; where it stops matching, the rest of it stays
// with that bubble.
function replyParts(reply) {
  const { generated, spoken, segments } = reply;
  const parts = [];
  let j = 0; // in `spoken`
  let matching = true;
  segments.forEach((segment, k) => {
    const last = k === segments.length - 1;
    const end = last ? generated.length : segments[k + 1].from;
    let i = segment.from;
    const start = j;
    while (matching && i < end && j < spoken.length) {
      if (/\s/.test(generated[i])) {
        i++;
      } else if (/\s/.test(spoken[j])) {
        j++;
      } else if (generated[i] === spoken[j]) {
        i++;
        j++;
      } else {
        matching = false;
      }
    }
    if (!matching || last) j = spoken.length;
    parts.push({ said: spoken.slice(start, j).trim(), pending: generated.slice(i, end) });
  });
  return parts;
}

// A tool call of the reply under way: its item goes after the words so far, and the
// words after it in a bubble of their own. A bubble without words yet stays where it
// is, after the item.
function splitReply(reply, item) {
  const current = reply.segments[reply.segments.length - 1];
  if (!reply.generated.slice(current.from).trim()) {
    current.node.before(item);
  } else {
    if (!/\s$/.test(reply.generated)) reply.generated += " ";
    const node = messageNode("assistant", "");
    node.querySelector(".body").after(el("span", "pending"));
    current.node.after(item, node);
    reply.segments.push({ node, from: reply.generated.length });
    reply.node = node;
  }
  reply.tools.push(item);
  scrollTranscript();
}

// The reasoning indicator of a reply: how many words the model has reasoned, counting
// up while it reasons, then settled ("Reasoned 212 words") once the answer starts or
// the reply ends, and kept with the reply for the rest of the call. Only the count
// comes to the page, never the reasoning. Screen readers hear it start and the final
// count, not every change in between: the transcript is a live region.

function wordCount(count) {
  return `${count} ${count === 1 ? "word" : "words"}`;
}

function renderReasoning(reply, { announce = false } = {}) {
  let node = reply.node.querySelector(".reasoning");
  if (reply.reasoned === null || (reply.settled && !reply.reasoned)) {
    node?.remove(); // no reasoning, or none worth a word: nothing is shown
    return;
  }
  if (!node) {
    node = el("span", "reasoning");
    const shown = el("span", "reasoning-count");
    shown.setAttribute("aria-hidden", "true");
    node.append(shown, el("span", "visually-hidden", "Reasoning"));
    reply.node.prepend(node);
  }
  const active = !reply.settled;
  node.classList.toggle("active", active);
  node.querySelector(".reasoning-count").textContent = active
    ? `Reasoning…${reply.reasoned ? ` ${wordCount(reply.reasoned)}` : ""}`
    : `Reasoned ${wordCount(reply.reasoned)}`;
  if (announce) {
    node.querySelector(".visually-hidden").textContent = `Reasoned ${wordCount(reply.reasoned)}`;
  }
}

// The answer of the reply has started, or the reply has ended: the count stops
// counting. Later reasoning still adds to it.
function settleReasoning(reply) {
  if (reply.settled) return;
  reply.settled = true;
  renderReasoning(reply, { announce: true });
}

function replyInProgress() {
  const reply = state.live?.bot;
  if (!reply) return false;
  return reply.llmActive || unspokenTail(reply.generated, reply.spoken).trim() !== "";
}

function finishBotReply(interrupted) {
  const reply = state.live?.bot;
  if (!reply) return;
  state.live.bot = null;
  settleReasoning(reply);
  // A tool still running was cut off with the reply: the server stores it so.
  for (const item of reply.tools) {
    if (item.toolInfo.outcome === undefined) {
      setToolState(item, { ...item.toolInfo, outcome: "interrupted" }, TOOL_CUT_OFF);
    }
  }
  if (state.toolRunning !== null) {
    state.toolRunning = null;
    renderStatus();
  }
  const parts = replyParts(reply);
  let spoken = null;
  reply.segments.forEach((segment, k) => {
    segment.node.querySelector(".pending")?.remove();
    if (parts[k].said) spoken = segment;
    else segment.node.remove();
  });
  if (!spoken) return;
  if (interrupted) {
    spoken.node.classList.add("interrupted");
    reply.mark = el("span", "meta", "interrupted");
    spoken.node.append(reply.mark);
    reply.node = spoken.node;
    state.live.cut = reply;
  }
}

// -- call --

function waitForIceGathering(peer) {
  if (peer.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    peer.addEventListener("icegatheringstatechange", () => {
      if (peer.iceGatheringState === "complete") resolve();
    });
  });
}

// The bot has gone quiet after a reply: the call listens again, and in continuous
// mode the next photo is due.
function scheduleListening() {
  clearTimeout(state.listenTimer);
  state.listenTimer = setTimeout(() => {
    if (replyInProgress()) return;
    setCallState("listening");
    replyEnded();
  }, LISTEN_DELAY_MS);
}

function onServerMessage(call, event) {
  // Messages of a call that has been replaced or ended are stale.
  if (state.call !== call || !state.live) return;
  let msg;
  try {
    msg = JSON.parse(event.data);
  } catch {
    return;
  }
  if (msg.label !== "rtvi-ai") return;
  const data = msg.data ?? {};
  switch (msg.type) {
    case "server-message":
      onAppMessage(call, data);
      break;
    case "user-started-speaking":
      state.userTurns += 1;
      if (replyInProgress()) finishBotReply(true);
      setCallState("listening");
      break;
    case "user-stopped-speaking":
      // A turn without words that asks nothing: the server has said so already.
      if (state.unheardTurn === state.userTurns) break;
      setCallState("thinking");
      break;
    case "user-transcription":
      if (data.final) addUserText(data.text ?? "");
      break;
    case "bot-llm-started": {
      const reply = botReply();
      reply.llmActive = true;
      // A count left from a request that never got to answer is not this one's.
      if (!reply.generated) {
        reply.reasoned = null;
        reply.settled = false;
        renderReasoning(reply);
      }
      // The first request after the switch to a new summary.
      if (state.rereadNext) {
        state.rereadNext = false;
        setRereading(true);
      }
      break;
    }
    case "bot-llm-text": {
      const reply = botReply();
      reply.generated += data.text ?? "";
      if ((data.text ?? "").trim()) reply.answered = true;
      if (reply.before !== undefined && reply.before !== null) {
        const over = startedOver(reply);
        if (over !== null) {
          // Started over: the new text takes the place of the old, and only what
          // the model reasoned for it counts.
          if (over) {
            reply.generated = reply.generated.slice(reply.before.length);
            reply.spoken = "";
            if (reply.reasoned !== null) reply.reasoned -= reply.reasonedBefore;
            reply.reasonedBefore = 0;
            renderReasoning(reply);
          }
          reply.before = null;
        }
      }
      if (reply.generated.trim()) settleReasoning(reply);
      renderBotReply(reply);
      // The conversation has been read: the reply is under way.
      if (reply.generated) setRereading(false);
      break;
    }
    case "bot-llm-stopped":
      if (state.live.bot) {
        state.live.bot.llmActive = false;
        settleReasoning(state.live.bot);
      }
      setRereading(false);
      if (state.callState === "speaking" && !replyInProgress()) scheduleListening();
      break;
    case "bot-tts-text": {
      const reply = botReply();
      reply.spoken = `${reply.spoken} ${(data.text ?? "").trim()}`.trim();
      renderBotReply(reply);
      break;
    }
    case "bot-started-speaking":
      state.botSpeaking = true;
      setCallState("speaking");
      break;
    case "bot-stopped-speaking":
      // Between sentences, keep "Speaking" while the reply has more to say; while it
      // waits for a tool, say that instead.
      state.botSpeaking = false;
      if (replyInProgress()) {
        if (state.toolRunning !== null) setCallState("thinking");
        break;
      }
      finishBotReply(false);
      scheduleListening();
      break;
    case "error":
      // Pipecat's raw error; the server follows it with an "error" server message
      // that says what went wrong in plain words.
      console.warn("voicedm: pipeline error", data.error);
      break;
  }
}

function setRereading(on) {
  if (state.rereading === on) return;
  state.rereading = on;
  renderStatus();
}

// Thinking, and no text of the reply has come yet.
function awaitingReply() {
  return state.callState === "thinking" && !state.live?.bot?.generated;
}

// A fold started, ended or was switched into the call (see `state.compacting`).
function onCompaction(call, data) {
  switch (data.state) {
    case "started":
      state.compacting = true;
      break;
    case "done":
    case "failed":
      state.compacting = false;
      state.compactionsEnded += 1;
      // A reply that waited for the fold is not marked: its prompt is unchanged, and
      // Ollama was seen to answer it from what it had already read.
      if (data.state === "done") {
        showSummary(call, data.summary, data.summary_upto);
        if (sectionInSight("memory")) refreshContext(true);
        state.compactNote = { text: compactedText(data), error: false };
      } else {
        state.compactNote = {
          text: `Could not compact: ${data.message ?? "the summary could not be written."}`,
          error: true,
        };
      }
      break;
    case "switched":
      // The switch waits for a request under way, so a reply awaited now was asked
      // for after it; otherwise the next one is.
      if (awaitingReply() && state.live?.bot) state.rereading = true;
      else state.rereadNext = true;
      break;
  }
  renderStatus();
  renderCompactNote();
}

// Forget a fold with the call it ran in: a new call tells of its own.
function resetCompaction() {
  state.compacting = false;
  state.rereading = false;
  state.rereadNext = false;
  renderCompactNote();
}

// The server's own messages: warm-up progress, compaction, errors, and why it ended
// a call.
function onAppMessage(call, data) {
  switch (data.type) {
    case "compaction":
      onCompaction(call, data);
      break;
    case "warmup":
      if (data.state === "warming") {
        setWarming(data.pending ?? ["ollama", "chatterbox"]);
        if (state.callState === "connecting") setCallState("warming");
      } else {
        setWarming([]);
        const failed = Object.entries(data.errors ?? {});
        const down = ["ollama", "chatterbox"].filter((name) => data[name] === false);
        const text = failed.length
          ? failed.map(([, message]) => message).join(" ")
          : down.length
            ? `Could not warm up ${down.map((d) => UPSTREAM_NAMES[d]).join(" and ")}.`
            : null;
        setNotice("warmup", "error", text);
        if (["warming", "connecting"].includes(state.callState)) setCallState("listening");
      }
      break;
    case "error":
      setNotice(`call-${data.service}`, "error", data.message);
      // A reply that failed leaves nothing to wait for.
      if (data.service === "llm" && state.callState === "thinking") setCallState("listening");
      // Another photo would only ask the failing model again.
      if (data.service === "llm") stopContinuous("the bot could not answer.");
      break;
    case "context-usage":
      onContextUsage(call, data.usage);
      break;
    case "saved":
      showSaved(call);
      break;
    case "shown-as":
      // A photo in the owner's wording is on its way: shown as in the built-in one.
      state.live?.shownAs.push({
        text: String(data.text ?? "").replace(/\s+/g, " ").trim(),
        shown: String(data.shown ?? "").replace(/\s+/g, " ").trim(),
      });
      break;
    case "unheard":
      // The user's speech gave no words, so the model is asked nothing. A reply it
      // cut off goes on; otherwise the call waits for the user again.
      state.unheardTurn = state.userTurns;
      if (data.resume) {
        resumeBotReply();
        setCallState("thinking");
      } else {
        setCallState("listening");
        state.unheard = true;
        renderStatus();
        replyEnded(); // the turn is over, a reply it cut off with it
      }
      break;
    case "silence":
      // The bot is told the user said nothing, and answers that.
      if (state.live.bot) finishBotReply(false);
      state.live.user = null;
      state.live.turn = null;
      removeEmptyHint();
      els.transcript.append(silenceNode());
      scrollTranscript();
      setCallState("thinking");
      break;
    case "random-message":
      addRandomMessage(data);
      break;
    case "reasoning": {
      // How many words the reply being written has reasoned so far. One for a reply
      // already finished (an interrupted one) is dropped. The rest of a reply that
      // went on counts up again until its text starts, from the count so far.
      const reply = state.live.bot;
      if (!reply) break;
      reply.reasoned = reply.reasonedBefore + (data.words ?? 0);
      if (!reply.answered) reply.settled = false;
      renderReasoning(reply);
      break;
    }
    case "tool":
      onToolMessage(data);
      break;
    case "notice":
      // Something about the call worth knowing, such as a model that got less
      // context than asked for; a notice without a message is withdrawn.
      setNotice(`call-${data.key}`, "warn", data.message ?? null);
      break;
    case "call-ended":
      call.ended = true;
      if (data.retry) {
        dropped(call, data.message ?? "The server ended the call");
      } else {
        // A call started elsewhere ended this one: no error, and no calling again.
        const takenOver = data.reason === "taken-over";
        endCall("Call ended", takenOver ? "idle" : "error");
        // The reason replaces what the call reported on its way there.
        for (const key of state.notices.keys()) {
          if (key.startsWith("call-") || key === "warmup") state.notices.delete(key);
        }
        setNotice("call", takenOver ? "info" : "error", data.message ?? "The server ended the call.");
      }
      break;
  }
}

function micError(err) {
  switch (err.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Microphone access was denied. Allow it for this site in the browser's settings, then press Call again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No microphone was found.";
    case "NotReadableError":
      return "The microphone could not be opened; another app may be using it.";
    default:
      return `The microphone could not be opened: ${err.message}`;
  }
}

// What the call asks of the microphone: the browser's echo cancellation and noise
// suppression always, its automatic level as set for this browser (see Automatic
// microphone level).
function micAudio() {
  return { echoCancellation: true, noiseSuppression: true, autoGainControl: autoGain.on };
}

// Browsers only give pages on a secure origin (HTTPS or localhost) the microphone.
function micUnavailable() {
  if (window.isSecureContext && navigator.mediaDevices?.getUserMedia) return null;
  return (
    "The microphone is only available on a secure page. Open voicedm over HTTPS " +
    "(for example through a reverse proxy) or on localhost."
  );
}

// Pressing Call. While the health check shows a call running elsewhere (another tab
// or device), the person is asked first whether to end it and call here; the server
// decides, so its refusal (409) asks as well (see `call`).
async function pressCall() {
  const elsewhere = state.health?.call;
  if (!state.session || inCall() || !elsewhere || micUnavailable()) return call();
  if (await confirmTakeOver(sessionTitle(elsewhere.session_id))) call(true);
}

// The microphone, then a connection; with `takeOver`, the server ends a call running
// elsewhere first.
async function call(takeOver = false) {
  if (!state.session || inCall()) return;
  const blocked = micUnavailable();
  if (blocked) {
    setNotice("mic", "error", blocked);
    return;
  }
  setNotice("mic");
  for (const key of state.notices.keys()) {
    if (key.startsWith("call") || key === "warmup") setNotice(key);
  }
  els.call.disabled = true;
  resetCompaction();
  setCallState("connecting");
  state.live = newLive();
  state.call = { sessionId: state.session.id, pcId: null };
  renderCallControls();
  const call = state.call;
  prepareCues();
  let mic;
  try {
    mic = await navigator.mediaDevices.getUserMedia({ audio: micAudio() });
  } catch (err) {
    if (state.call === call) endCall("Call failed", "error");
    setNotice("mic", "error", micError(err));
    return;
  } finally {
    els.call.disabled = false;
  }
  if (state.call !== call) {
    // Hung up while the browser was asking for the microphone.
    for (const track of mic.getTracks()) track.stop();
    return;
  }
  state.mic = mic;
  applyMute();
  startHeadset();
  try {
    await connect(call, null, takeOver);
  } catch (err) {
    if (state.call !== call) return;
    if (err.detail?.taken_over) {
      // A call started elsewhere took the slot while this one was being set up.
      endCall("Call ended");
      setNotice("call", "info", err.message);
    } else if (err.status === 409) {
      askAfterBusy(err.detail);
    } else if (err.status === 404) {
      endCall("Idle");
      sessionGone(err);
    } else {
      endCall("Call failed", "error");
      setNotice("call", "error", `The call could not be started: ${err.message}`);
    }
  }
}

// A call runs elsewhere after all: nothing is left of this attempt (the microphone is
// let go) while the person decides whether to end that call and call here.
async function askAfterBusy(detail) {
  endCall("Idle");
  refreshHealth();
  if (await confirmTakeOver(detail?.title ?? sessionTitle(detail?.session_id))) call(true);
}

// Ask whether to end the call running on `title` in another tab or on another device
// and start one here; resolves to true if the person chose to. The yes comes with the
// form's submit, while the press is still being handled, so that what follows may
// start sound as a press on Call may.
function confirmTakeOver(title) {
  const dialog = els.takeOverDialog;
  if (dialog.open) return Promise.resolve(false);
  els.takeOverText.textContent =
    `A call is running on “${title}” in another tab or on another device. ` +
    "End that call and start one here?";
  dialog.showModal();
  return new Promise((resolve) => {
    const form = dialog.querySelector("form");
    const yes = () => resolve(true);
    form.addEventListener("submit", yes, { once: true });
    dialog.addEventListener(
      "close",
      () => {
        form.removeEventListener("submit", yes);
        resolve(false);
      },
      { once: true },
    );
  });
}

// Open a peer connection for `call` and exchange the offer; on a reconnect the
// server ends the dropped call (`replaces`) before answering, and with `takeOver`
// whatever call runs elsewhere.
async function connect(call, replaces = null, takeOver = false) {
  const pc = new RTCPeerConnection();
  call.pc = pc;
  call.ended = false;
  state.pc = pc;
  pc.addTransceiver(state.mic.getAudioTracks()[0], { direction: "sendrecv" });
  pc.addEventListener("track", (event) => {
    els.remote.srcObject = event.streams[0] ?? new MediaStream([event.track]);
    els.remote.play().catch(() => {});
  });
  let graceTimer = null;
  pc.addEventListener("connectionstatechange", () => {
    if (state.pc !== pc) return;
    clearTimeout(graceTimer);
    if (pc.connectionState === "disconnected") {
      // Often recovers by itself; give it a moment.
      graceTimer = setTimeout(() => {
        if (state.pc === pc && pc.connectionState !== "connected") dropped(call);
      }, DISCONNECT_GRACE_MS);
    } else if (["failed", "closed"].includes(pc.connectionState)) {
      dropped(call);
    }
  });

  const channel = pc.createDataChannel("messages", { ordered: true });
  channel.addEventListener("open", () => {
    channel.send(
      JSON.stringify({
        label: "rtvi-ai",
        type: "client-ready",
        id: crypto.randomUUID(),
        data: { version: "2.3.0", about: { library: "voicedm-page" } },
      }),
    );
  });
  channel.addEventListener("message", (event) => onServerMessage(call, event));
  // The server closes the channel when it ends the call; unless it said why
  // (call-ended, handled first: the channel is ordered), the call dropped.
  channel.addEventListener("close", () => {
    if (state.pc === pc && !call.ended) dropped(call);
  });

  try {
    await pc.setLocalDescription(await pc.createOffer());
    await waitForIceGathering(pc);
    const answer = await api("POST", "/api/offer", {
      sdp: pc.localDescription.sdp,
      type: pc.localDescription.type,
      session_id: call.sessionId,
      replaces,
      take_over: takeOver,
    });
    if (state.pc !== pc) return; // hung up meanwhile
    call.pcId = answer.pc_id;
    await pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });
  } catch (err) {
    if (state.pc === pc) state.pc = null;
    pc.close();
    throw err;
  }
}

// The connection of `call` is gone without a hang-up: tell the user and reconnect
// onto the same session, with a growing pause between attempts.
function dropped(call, why = "Connection lost") {
  if (state.call !== call || state.reconnect) return;
  const peer = call.pc;
  if (state.pc === peer) state.pc = null;
  peer?.close();
  finishBotReply(true);
  resetCompaction();
  setWarming([]);
  els.remote.srcObject = null;
  why = why.replace(/[.\s]+$/, "");
  state.reconnect = { attempt: 0, timer: null, why, replaces: call.pcId };
  scheduleReconnect(call);
}

function scheduleReconnect(call) {
  const r = state.reconnect;
  if (r.attempt >= RECONNECT_DELAYS_MS.length) {
    endCall("Call dropped", "error");
    setNotice("call", "error", `${r.why}, and reconnecting failed. Press Call to try again.`);
    return;
  }
  const delay = RECONNECT_DELAYS_MS[r.attempt];
  r.attempt += 1;
  setCallState("reconnecting", `Reconnecting (${r.attempt}/${RECONNECT_DELAYS_MS.length})…`);
  setNotice("call", "warn", `${r.why}. Reconnecting to this session…`);
  r.timer = setTimeout(() => reconnect(call), delay);
}

async function reconnect(call) {
  const r = state.reconnect;
  if (state.call !== call || !r) return;
  try {
    await connect(call, r.replaces);
  } catch (err) {
    if (state.call !== call || state.reconnect !== r) return; // hung up meanwhile
    if (err.detail?.taken_over) {
      endCall("Call ended");
      setNotice("call", "info", err.message);
      return;
    }
    // Another call took over (409), or the session is gone: stop trying.
    if (err.status && err.status < 500 && err.status !== 408) {
      endCall("Call dropped", "error");
      setNotice("call", "error", `Could not reconnect: ${err.message}`);
      if (err.status === 409) refreshHealth();
      return;
    }
    scheduleReconnect(call);
    return;
  }
  if (state.call !== call) return;
  state.reconnect = null;
  setNotice("call");
  setCallState("connecting");
  // The dropped call's turns are stored by now; show them from the server and
  // start a fresh live transcript, so nothing is listed twice.
  try {
    const session = await api("GET", `/api/sessions/${call.sessionId}`);
    if (state.call === call && state.session?.id === call.sessionId) {
      state.session = session;
      finishBotReply(true);
      state.live = newLive();
      renderTitle();
      renderTranscript();
      loadSessions().catch(() => {});
    }
  } catch {
    state.live = newLive();
  }
}

function renderCallControls() {
  renderMessageControls();
  if (!inCall() && els.messageDialog.open) els.messageDialog.close();
  els.call.textContent = inCall() ? "Hang up" : "Call";
  els.call.classList.toggle("active", inCall());
  els.mute.disabled = !inCall();
  renderAvailability();
  renderSessions();
  if (state.session) renderSettings();
}

// Pressing Hang up: never followed by a reconnect.
function hangUp() {
  endCall("Call ended");
}

function endCall(message = "Call ended", stateName = "idle") {
  const call = state.call;
  state.call = null;
  if (state.reconnect) {
    clearTimeout(state.reconnect.timer);
    state.reconnect = null;
    setNotice("call");
  }
  // The server lets go of the call in a moment; until the next check, the last one
  // would still show it as running elsewhere.
  if (call && state.health?.call) state.health = { ...state.health, call: null };
  // Then it may name the session: the page checks more often until it is done.
  if (call && !state.session?.name) state.awaitingName = call.sessionId;
  if (state.pc) {
    const peer = state.pc;
    state.pc = null;
    peer.close();
  }
  closeCamera();
  if (state.mic) {
    for (const track of state.mic.getTracks()) track.stop();
    state.mic = null;
  }
  stopHeadset();
  finishBotReply(true);
  state.live = null;
  resetCompaction();
  setWarming([]);
  els.remote.srcObject = null;
  setCallState(stateName, message);
  renderCallControls();
  if (call && state.session) {
    // Replace the live transcript with what the server stored.
    const id = state.session.id;
    setTimeout(async () => {
      if (inCall() || state.session?.id !== id) return;
      await selectSession(id).catch(() => {});
      await loadSessions().catch(() => {});
    }, RELOAD_DELAY_MS);
  }
  // Once the server has let go of the call.
  setTimeout(refreshHealth, RELOAD_DELAY_MS);
}

function applyMute() {
  for (const track of state.mic?.getAudioTracks() ?? []) track.enabled = !state.muted;
  els.mute.setAttribute("aria-pressed", String(state.muted));
  els.mute.textContent = state.muted ? "Unmute" : "Mute";
  renderHeadset();
}

// -- the headset button: the same mute from a headset's play/pause button --

// A page cannot read a headset's button. It gets the button as play and pause
// through the Media Session API, and only while the browser counts the page as the
// media playing. Chrome leaves a call's audio (a WebRTC stream) out of that, so
// there a silent sound plays in a loop during the call: a media element longer
// than 5 seconds, which Chrome lets the media keys and its media notification
// control. Safari counts the call's own audio and gets no silent sound. Whether a
// press reaches the browser at all depends on the phone and the headset: see
// Headset button under Web UI in docs/plan.md. Off unless turned on, per browser.
const HEADSET_KEY = "voicedm-headset-mute";
const HEADSET_ACTIONS = ["play", "pause", "togglemicrophone"];
// Every browser on iOS is WebKit, and says so here.
const HEADSET_NEEDS_SILENCE = !navigator.vendor?.startsWith("Apple");
const SILENCE_SECONDS = 10;
// The sounds: two short notes, falling for muted and rising for unmuted.
const CUE_MUTED = [660, 440];
const CUE_UNMUTED = [440, 660];
const CUE_NOTE_S = 0.08;
const CUE_GAP_S = 0.03;
const CUE_VOLUME = 0.25;
// How long a sound may wait for its audio to start before it is left out.
const CUE_START_MS = 500;
// After a sound has left the browser, before the microphone is unmuted.
const CUE_TAIL_MS = 100;
// The sounds' audio is suspended once they have been quiet this long.
const CUE_IDLE_MS = 2000;

const headset = {
  on: false, // the setting
  active: false, // the handlers are set for the current call
  silence: null, // the silent looping <audio>, where needed
  silenceUrl: null,
  cues: null, // the AudioContext the sounds play in
  idleTimer: null,
  unmuting: false, // the "unmuted" sound plays; the microphone follows it
  presses: 0, // a later press drops an unmute still waiting for its sound
};

function storedHeadsetMute() {
  try {
    return localStorage.getItem(HEADSET_KEY) === "on";
  } catch {
    return false;
  }
}

function setHeadsetMute(on) {
  headset.on = on;
  try {
    if (on) localStorage.setItem(HEADSET_KEY, "on");
    else localStorage.removeItem(HEADSET_KEY);
  } catch {
    // Only until the page is loaded again.
  }
  if (!on) {
    stopHeadset();
  } else if (inCall()) {
    prepareCues();
    startHeadset();
  }
}

// -- automatic microphone level: a setting of this browser, like the headset button --
//
// The browser's automatic gain (`autoGainControl`) brings a distant voice up towards
// the level of a close one, which undoes what the stricter speech detection levels
// go by (see docs/plan.md, Speech detection). On by default, as before; stored only
// when turned off. A change during a call is applied to the call's microphone where
// the browser can (`applyConstraints`, checked in `getSettings`), else from the next
// call. Muting (`track.enabled`) leaves it alone.
const AUTO_GAIN_KEY = "voicedm-auto-gain";
const autoGain = { on: true };

function storedAutoGain() {
  try {
    return localStorage.getItem(AUTO_GAIN_KEY) !== "off";
  } catch {
    return true;
  }
}

async function setAutoGain(on) {
  autoGain.on = on;
  try {
    if (on) localStorage.removeItem(AUTO_GAIN_KEY);
    else localStorage.setItem(AUTO_GAIN_KEY, "off");
  } catch {
    // Only until the page is loaded again.
  }
  const track = state.mic?.getAudioTracks()[0];
  if (!inCall() || !track) {
    setSettingsNote("Saved for this browser.");
    return;
  }
  try {
    await track.applyConstraints(micAudio());
  } catch {
    // Checked below.
  }
  // Turned again meanwhile: the later change tells.
  if (autoGain.on !== on) return;
  // A browser that cannot change it on a running microphone keeps its setting (or
  // does not report one).
  const applied = track.getSettings().autoGainControl === on;
  setSettingsNote(
    applied
      ? "Saved for this browser; applies now."
      : "Saved for this browser; applies from the next call (this browser cannot " +
          "change it during one).",
  );
}

// A WAV file of silence: 8 kHz, 8 bits, one channel.
function silentWav(seconds) {
  const rate = 8000;
  const length = rate * seconds;
  const bytes = new Uint8Array(44 + length);
  const view = new DataView(bytes.buffer);
  const text = (at, value) => {
    for (let i = 0; i < value.length; i += 1) bytes[at + i] = value.charCodeAt(i);
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + length, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true); // format chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // channels
  view.setUint32(24, rate, true); // samples per second
  view.setUint32(28, rate, true); // bytes per second
  view.setUint16(32, 1, true); // bytes per sample
  view.setUint16(34, 8, true); // bits per sample
  text(36, "data");
  view.setUint32(40, length, true);
  bytes.fill(128, 44); // the middle of unsigned 8-bit samples
  return new Blob([bytes], { type: "audio/wav" });
}

// The sounds' AudioContext is made while the press on Call (or on the setting) is
// handled: Safari lets it play later only if it was. It stays suspended between
// sounds.
function prepareCues() {
  if (!headset.on || headset.cues) return;
  const Context = window.AudioContext ?? window.webkitAudioContext;
  if (!Context) return;
  headset.cues = new Context();
  headset.cues.suspend().catch(() => {});
}

// During a call with the setting on: the handlers, the media shown by the system,
// and the silent sound where it is needed.
function startHeadset() {
  if (!headset.on || headset.active || !navigator.mediaSession) return;
  headset.active = true;
  for (const action of HEADSET_ACTIONS) {
    try {
      navigator.mediaSession.setActionHandler(action, (details) => headsetPressed(action, details));
    } catch {
      // An action this browser does not have.
    }
  }
  els.remote.addEventListener("pause", keepPlaying);
  if (HEADSET_NEEDS_SILENCE) {
    headset.silenceUrl ??= URL.createObjectURL(silentWav(SILENCE_SECONDS));
    const silence = new Audio(headset.silenceUrl);
    silence.loop = true;
    silence.addEventListener("pause", keepPlaying);
    headset.silence = silence;
    silence.play().catch(() => {});
  }
  renderHeadset();
}

function stopHeadset() {
  clearTimeout(headset.idleTimer);
  headset.cues?.close().catch(() => {});
  headset.cues = null;
  if (!headset.active) return;
  headset.active = false;
  for (const action of HEADSET_ACTIONS) {
    try {
      navigator.mediaSession.setActionHandler(action, null);
    } catch {
      // Never set.
    }
  }
  navigator.mediaSession.metadata = null;
  navigator.mediaSession.playbackState = "none";
  els.remote.removeEventListener("pause", keepPlaying);
  const silence = headset.silence;
  headset.silence = null;
  if (silence) {
    silence.removeEventListener("pause", keepPlaying);
    silence.pause();
    silence.removeAttribute("src");
    silence.load();
  }
}

// The call's audio goes on whatever a browser does with a press: one that pauses
// it anyway has it resumed.
function keepPlaying(event) {
  const audio = event.target;
  if (headset.active && (audio.srcObject || audio.src)) audio.play().catch(() => {});
}

function headsetPressed(action, details) {
  if (!inCall()) return;
  // Safari mutes the microphone itself for an AirPods press, where it passes the
  // press on, and says which way.
  if (action === "togglemicrophone" && typeof details?.isActivating === "boolean") {
    headsetMute(!details.isActivating);
  } else {
    headsetMute(!(headset.unmuting ? false : state.muted));
  }
}

// The microphone is muted before the "muted" sound and unmuted only after the
// "unmuted" one has played, so the call hears neither.
async function headsetMute(muted) {
  const press = ++headset.presses;
  if (muted) {
    headset.unmuting = false;
    state.muted = true;
    applyMute();
    await playCue(CUE_MUTED);
    return;
  }
  headset.unmuting = true;
  await playCue(CUE_UNMUTED);
  if (press !== headset.presses) return;
  headset.unmuting = false;
  state.muted = false;
  applyMute();
}

// Play a sound and wait until it has left the browser; a sound that cannot play
// (no audio yet, or the browser does not allow it) is left out.
async function playCue(notes) {
  const context = headset.cues;
  if (!context) return;
  clearTimeout(headset.idleTimer);
  const started = context.resume().then(
    () => true,
    () => false,
  );
  const late = new Promise((resolve) => setTimeout(() => resolve(false), CUE_START_MS));
  if (!(await Promise.race([started, late])) || context.state !== "running") return;
  let at = context.currentTime + 0.02;
  let last = null;
  for (const frequency of notes) {
    const tone = new OscillatorNode(context, { frequency });
    const level = new GainNode(context, { gain: 0 });
    level.gain.setValueAtTime(0, at);
    level.gain.linearRampToValueAtTime(CUE_VOLUME, at + 0.01);
    level.gain.setValueAtTime(CUE_VOLUME, at + CUE_NOTE_S - 0.02);
    level.gain.linearRampToValueAtTime(0, at + CUE_NOTE_S);
    tone.connect(level).connect(context.destination);
    tone.start(at);
    tone.stop(at + CUE_NOTE_S);
    at += CUE_NOTE_S + CUE_GAP_S;
    last = tone;
  }
  const length = (at - context.currentTime) * 1000;
  await new Promise((resolve) => {
    last.addEventListener("ended", resolve);
    setTimeout(resolve, length + CUE_START_MS);
  });
  const latency = (context.outputLatency || context.baseLatency || 0) * 1000;
  await new Promise((resolve) => setTimeout(resolve, latency + CUE_TAIL_MS));
  if (headset.cues === context) {
    headset.idleTimer = setTimeout(() => context.suspend().catch(() => {}), CUE_IDLE_MS);
  }
}

// What the system shows for the call (the lock screen, the media notification) and
// whether its button reads play or pause: pause while the microphone is on. Only
// the app's name and whether the microphone is muted: nothing of the session, as
// its title is its last message and the lock screen is seen by anyone.
function renderHeadset() {
  if (!headset.active) return;
  navigator.mediaSession.playbackState = state.muted ? "paused" : "playing";
  if (!window.MediaMetadata) return;
  navigator.mediaSession.metadata = new MediaMetadata({
    title: "voicedm",
    artist: state.muted ? "Microphone muted" : "",
    artwork: [{ src: new URL("icon.svg", location.href).href, sizes: "any", type: "image/svg+xml" }],
  });
}

// -- typed messages: text that goes to the model as the user's turn --

// The call can take a typed message: it is connected (or warming up), not being set
// up or reconnecting.
function canType() {
  return inCall() && !state.reconnect && state.callState !== "connecting";
}

function renderMessageControls() {
  els.openMessage.hidden = !inCall();
  els.openMessage.disabled = !canType();
  els.messageText.disabled = state.sending;
  els.sendMessage.disabled = state.sending || !canType() || !els.messageText.value.trim();
  els.sendMessage.textContent = state.sending ? "Sending…" : "Send";
  renderPhotoControls();
}

function setMessageNote(text, error = false) {
  els.messageNote.textContent = text ?? "";
  els.messageNote.classList.toggle("error", error);
}

function openMessage() {
  if (!canType()) return;
  setMessageNote(null);
  renderMessageControls();
  els.messageDialog.showModal();
  followKeyboard();
}

async function sendMessage(event) {
  event.preventDefault();
  const text = els.messageText.value.trim();
  if (!text || state.sending || !canType()) return;
  const call = state.call;
  state.sending = true;
  setMessageNote(null);
  renderMessageControls();
  try {
    await api("POST", `/api/sessions/${call.sessionId}/messages`, { text });
    els.messageText.value = "";
    els.messageDialog.close();
  } catch (err) {
    setMessageNote(`Not sent: ${err.message}`, true);
  } finally {
    state.sending = false;
    renderMessageControls();
    // The field was disabled while sending, which took the focus away.
    if (els.messageDialog.open) els.messageText.focus();
  }
}

// On a phone the dialog is a sheet at the bottom of the screen; lift it above the
// on-screen keyboard, which covers the bottom of the page without resizing it.
function followKeyboard() {
  const view = window.visualViewport;
  const covered = view ? Math.max(0, window.innerHeight - view.height - view.offsetTop) : 0;
  els.messageDialog.style.setProperty("--keyboard", `${Math.round(covered)}px`);
}

// -- photos: a picture described by the photo model goes to the call as the user's turn --

// The longest side of the picture sent, in pixels, and its JPEG quality: as much as
// models that see take in at once, and a few hundred kilobytes.
const PHOTO_SIDE = 1568;
const PHOTO_QUALITY = 0.85;
// How the server marks a description in a stored message (photos.PHOTO_INTRO, and
// CAMERA_INTRO for a photo taken by itself in continuous mode), whatever wording the
// chat model got it in: the page finds it again by them in stored messages, and in
// the transcript once a photo in the owner's wording is shown so (`shownText`).
const PHOTO_INTRO =
  "[The user sent a photo. Another model looked at it and described it; this description is not the user's words: ";
const CAMERA_INTRO =
  "[What the user's camera shows now, taken by itself after your last reply; it may show the same as before. Another model looked at it and described it; this description is not the user's words. Say what is new or changed, briefly; if nothing is, say so in a few words or go on with the conversation: ";
const PHOTO_END = "]";
const PHOTO_INTROS = [PHOTO_INTRO, CAMERA_INTRO];

// Where the first photo in `text` from `from` on starts, and the length of its
// wording: { at: -1 } for none.
function nextPhoto(text, from = 0) {
  let found = { at: -1, length: 0 };
  for (const intro of PHOTO_INTROS) {
    const at = text.indexOf(intro, from);
    if (at >= 0 && (found.at < 0 || at < found.at)) found = { at, length: intro.length };
  }
  return found;
}

// The settings of the app as a whole (not of a session): whether sessions are named.
async function loadAppSettings() {
  try {
    const settings = await api("GET", "/api/app-settings");
    els.nameSessions.checked = settings.name_sessions;
    els.nameSessions.disabled = false;
    state.nameSessions = settings.name_sessions;
    state.toolsOn = settings.tools;
    state.randomOn = settings.random_messages;
    state.randomPlacement = settings.random_placement;
  } catch (err) {
    // Kept as shown; never loaded, they cannot be changed.
    if (state.nameSessions === null) {
      setSettingsNote(`Cannot load the settings for every session: ${err.message}`, true);
    }
  }
  renderGroups();
  renderTools();
}

async function setNameSessions(on) {
  try {
    const settings = await api("PATCH", "/api/app-settings", { name_sessions: on });
    els.nameSessions.checked = settings.name_sessions;
    state.nameSessions = settings.name_sessions;
    setSettingsNote("Saved.");
  } catch (err) {
    els.nameSessions.checked = !on;
    setSettingsNote(`Not saved: ${err.message}`, true);
  }
  renderSectionStates();
}

async function loadPhotoSettings() {
  try {
    state.photo = await api("GET", "/api/photo-settings");
  } catch (err) {
    // Kept as they were; a photo sent without them gets the server's reason.
    if (!state.photo) {
      els.photoModelHint.textContent = `Cannot load the photo settings: ${err.message}`;
    }
  }
  if (state.session) renderPhotoSettings();
  renderMessageControls();
}

// `text` cut into the words around photos and the descriptions of photos, in order:
// [{ photo: false, text }, { photo: true, text: description }, ...].
function photoParts(text) {
  const parts = [];
  let rest = text;
  for (;;) {
    const { at: start, length } = nextPhoto(rest);
    const end = start < 0 ? -1 : rest.indexOf(PHOTO_END, start + length);
    if (end < 0) break;
    if (rest.slice(0, start).trim()) parts.push({ photo: false, text: rest.slice(0, start).trim() });
    parts.push({ photo: true, text: rest.slice(start + length, end) });
    rest = rest.slice(end + PHOTO_END.length);
  }
  if (rest.trim()) parts.push({ photo: false, text: rest.trim() });
  return parts;
}

// A photo in the transcript, on the user's side: one small item, the picture's
// thumbnail while the page has it (else a camera sign) and "Photo". Its description
// is not shown there: pressing the item opens it (`openPhotoDialog`). Being described
// (`description` null), it says "Looking at the photo…" and cannot be pressed yet.
function photoNode(description, preview = state.photoPreviews.get(description)) {
  const item = el("li", "message user photo");
  const button = el("button", "photo-item");
  button.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  if (preview) {
    const image = el("img", "photo-thumb");
    image.src = preview;
    image.alt = "";
    button.append(image);
  } else {
    button.append(photoSign());
  }
  const words = el("span", "photo-words");
  words.append(el("span", "photo-label", "Photo"), el("span", "photo-state"));
  button.append(words);
  button.addEventListener("click", () => openPhotoDialog(item));
  item.append(button);
  if (description === null) setPhotoState(item, "describing");
  else setPhotoState(item, "described", description);
  return item;
}

function photoSign() {
  const sign = el("span", "photo-sign");
  sign.setAttribute("aria-hidden", "true");
  sign.innerHTML = PHOTO_SIGN;
  return sign;
}

// The pictures kept for the photo dialog: the newest KEPT_PICTURES, a few megabytes
// (a photo is a JPEG of some tens to a few hundred kilobytes), so a long run of
// continuous photos does not fill the page's memory. An older one is let go, and its
// item shows the camera sign, as after a reload.
const KEPT_PICTURES = 20;

function keepPicture(url) {
  state.photoPictures.push(url);
  while (state.photoPictures.length > KEPT_PICTURES) dropPicture(state.photoPictures.shift());
}

function dropPicture(url) {
  for (const [description, kept] of state.photoPreviews) {
    if (kept === url) state.photoPreviews.delete(description);
  }
  for (const image of els.transcript.querySelectorAll(".photo-thumb")) {
    if (image.src === url) image.replaceWith(photoSign());
  }
  URL.revokeObjectURL(url);
}

// A camera, drawn as on the Photo button, for a photo whose picture the page has not.
const PHOTO_SIGN =
  '<svg viewBox="0 0 24 24" width="22" height="22"><path d="M3 8.5A1.5 1.5 0 0 1 4.5 7H8l1.5-2.5h5L16 7h3.5A1.5 1.5 0 0 1 21 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 17.5z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><circle cx="12" cy="13" r="3.5" fill="none" stroke="currentColor" stroke-width="2"/></svg>';

// A photo item "describing", "described" (`text`: the description, kept on the item
// for the dialog) or "failed" (`text`: why, shown in the transcript under it).
function setPhotoState(item, kind, text = "") {
  const button = item.querySelector(".photo-item");
  item.classList.toggle("describing", kind === "describing");
  item.classList.toggle("failed", kind === "failed");
  item.querySelector(".photo-reason")?.remove();
  button.disabled = kind !== "described";
  const words = {
    describing: ["Looking at the photo…", "Photo: being looked at"],
    described: ["Read the description", "Photo: read the description"],
    failed: ["Not described", "Photo: not described"],
  }[kind];
  item.querySelector(".photo-state").textContent = words[0];
  button.setAttribute("aria-label", words[1]);
  if (kind === "described") item.dataset.description = text;
  if (kind === "failed") item.append(el("p", "photo-reason", text));
}

// The dialog of a described photo: the picture, larger, while the page has it, and
// the description as the photo model wrote it.
function openPhotoDialog(item) {
  const description = item.dataset.description;
  if (description === undefined) return;
  const thumb = item.querySelector(".photo-thumb");
  els.photoDialogImage.hidden = !thumb;
  if (thumb) els.photoDialogImage.src = thumb.src;
  else els.photoDialogImage.removeAttribute("src");
  els.photoDialogNote.hidden = Boolean(thumb);
  els.photoDialogText.textContent = description;
  els.photoDialog.showModal();
  els.photoDialog.querySelector(".photo-dialog-body").scrollTop = 0;
}

// A stored user message with a photo in it: the photo, and any words said with it.
function photoMessageNodes(content) {
  return photoParts(content).map((part) =>
    part.photo ? photoNode(part.text) : messageNode("user", part.text),
  );
}

// A photo the server reports as the user's words: it fills the node of the photo
// being described, else it is added as it comes (after a reconnect, say).
function addPhotoText(description) {
  const live = state.live;
  if (live.bot) finishBotReply(false);
  live.cut = null;
  live.user = null;
  const waiting = [...els.transcript.querySelectorAll(".photo.describing, .photo[data-sent]")];
  const node =
    waiting.find((item) => item.dataset.sent === description) ??
    waiting.find((item) => item.classList.contains("describing"));
  if (node) {
    showDescribed(node, description);
    delete node.dataset.sent;
    node.dataset.heard = "";
  } else {
    removeEmptyHint();
    els.transcript.append(photoNode(description));
  }
  live.turn ??= node ?? els.transcript.lastElementChild;
  scrollTranscript();
}

function showDescribed(node, description) {
  setPhotoState(node, "described", description);
  const thumb = node.querySelector(".photo-thumb");
  if (thumb) state.photoPreviews.set(description, thumb.src);
}

function renderPhotoControls() {
  els.sendPhoto.hidden = !inCall();
  els.sendPhoto.disabled = !canType() || state.describing;
  els.sendPhoto.title = state.photo && !state.photo.model
    ? "No model is chosen to describe photos"
    : "Take a photo: a model that can see describes it to the bot";
}

// The Photo button: the camera view, once a photo model is chosen; without one, a
// notice that leads to the setting.
function pickPhoto() {
  if (!canType() || state.describing) return;
  if (state.photo && !state.photo.model) {
    setNotice("photo", "warn", "No model is chosen to describe photos.", {
      label: "Choose one in Settings",
      run: openPhotoSettings,
    });
    return;
  }
  setNotice("photo");
  openCamera();
}

function openPhotoSettings() {
  setNotice("photo");
  openSettingsAt("photos");
  els.photoModel.scrollIntoView({ block: "center" });
  els.photoModel.focus();
}

// The frame the camera shows now, on a canvas: the part of it the view shows (all of
// it, or the middle of it zoomed in digitally: `shownPart`), scaled down to PHOTO_SIDE
// on its longest side after the crop. Drawn at once, so the camera can be let go
// before it is encoded.
function cameraFrame(video, zoom = 1) {
  const part = shownPart(video, zoom);
  const scale = Math.min(1, PHOTO_SIDE / Math.max(part.width, part.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(part.width * scale));
  canvas.height = Math.max(1, Math.round(part.height * scale));
  canvas
    .getContext("2d")
    .drawImage(video, part.x, part.y, part.width, part.height, 0, 0, canvas.width, canvas.height);
  return canvas;
}

// The part of the camera's frame the view shows, in the frame's pixels: the view
// fits the whole frame in (`object-fit: contain`), and a digital zoom scales it by
// `zoom` about its middle, so what spills out of the view on either side is cut off.
// In a view taller than the frame a little zoom cuts only its sides, as on the
// screen.
function shownPart(video, zoom) {
  const width = video.videoWidth;
  const height = video.videoHeight;
  if (zoom <= 1) return { x: 0, y: 0, width, height };
  const fit = Math.min(video.clientWidth / width, video.clientHeight / height);
  const part = Number.isFinite(fit) && fit > 0
    ? {
        width: Math.min(width, video.clientWidth / (zoom * fit)),
        height: Math.min(height, video.clientHeight / (zoom * fit)),
      }
    : { width: width / zoom, height: height / zoom };
  return { x: (width - part.width) / 2, y: (height - part.height) / 2, ...part };
}

// A photo taken in the camera view (a JPEG): the photo model describes it, and the
// call takes the description as the user's turn; `continuous`: one the page took by
// itself after a reply, which the chat model is told.
async function sendPhoto(blob, { continuous = false } = {}) {
  if (!canType() || state.describing) {
    setNotice("photo", "error", "The photo was not sent: the call is not connected.");
    return;
  }
  const call = state.call;
  state.describing = true;
  renderPhotoControls();
  renderCamera();
  const preview = URL.createObjectURL(blob);
  keepPicture(preview);
  const node = photoNode(null, preview);
  removeEmptyHint();
  // A reply being spoken goes on until the description reaches the call, which then
  // interrupts it as words would (`addPhotoText`); its node keeps filling above this.
  if (state.live) state.live.user = null;
  els.transcript.append(node);
  scrollTranscript();
  try {
    const query = continuous ? "?continuous=true" : "";
    const response = await fetch(`/api/sessions/${call.sessionId}/photos${query}`, {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: blob,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = data.detail;
      throw Object.assign(new Error(detail?.message ?? detail ?? `HTTP ${response.status}`), {
        status: response.status,
      });
    }
    // The server answers once the call has the description; the transcript may have
    // shown it already.
    if (!("heard" in node.dataset)) {
      showDescribed(node, data.description);
      node.dataset.sent = data.description;
    }
    // The next photo is due once the bot has answered this one, whatever reply ended
    // while it was being described.
    if (state.camera?.continuous) state.camera.continuous.due = false;
  } catch (err) {
    setPhotoState(node, "failed", `Not described: ${err.message}`);
    if (els.transcript.lastElementChild === node) scrollTranscript();
    // No second try against a server that failed.
    stopContinuous(`the photo was not described. ${err.message}`);
    if (err.status === 409 && /No model is chosen/.test(err.message)) {
      state.photo = state.photo && { ...state.photo, model: null, server: null };
      pickPhoto();
    }
  } finally {
    state.describing = false;
    renderPhotoControls();
    renderCamera();
  }
}

// -- the camera: a photo taken in the page during a call --
//
// The camera is asked for alone (video, no audio) and on its own: the call's
// microphone and its peer connection are left as they are. On iOS a second capture of
// a kind already captured mutes the earlier track for good (WebKit bug 179363), so
// the microphone is never asked for again while the call has it; a camera asked for
// while another runs stops that one (since WebKit r291034), and phones open one
// camera at a time, so a switch lets the old one go first. The camera is on only while
// the view is open and the page is in sight. Should a browser stop or mute the call's
// microphone all the same, `watchMic` puts a new one in its place.

// The size asked of the camera: the photo is scaled to PHOTO_SIDE anyway.
const CAMERA_VIDEO = { width: { ideal: 1920 }, height: { ideal: 1080 } };
// Zoom: the camera's own where its track offers `zoom` (getCapabilities), within the
// range and steps it gives; otherwise digital, the view scaled up and the photo cut to
// what it shows, up to ZOOM_DIGITAL_MAX and only as far as the cut keeps at least
// ZOOM_CUT_SIDE pixels on its longest side (2.6× for a camera giving 1280 pixels).
// The − and + buttons go by ZOOM_STEP times; the zoom starts over at 1× with each
// camera.
const ZOOM_DIGITAL_MAX = 4;
const ZOOM_CUT_SIDE = 480;
const ZOOM_STEP = 0.5;
// How long after the camera closes a microphone still muted counts as lost to it.
const MIC_WATCH_MS = 2000;

// Browsers only give pages on a secure origin (HTTPS or localhost) the camera.
function cameraUnavailable() {
  if (window.isSecureContext && navigator.mediaDevices?.getUserMedia) return null;
  return "The camera is only available on a secure page. Open voicedm over HTTPS or on localhost.";
}

function cameraError(err) {
  switch (err?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "The camera is not allowed for this page. Allow it in the browser's site settings, then press Photo again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera was found.";
    case "NotReadableError":
    case "AbortError":
      return "The camera could not be opened; another app may be using it.";
    default:
      return `The camera could not be opened: ${err?.message ?? err}`;
  }
}

function showCameraNote(text) {
  els.cameraNote.textContent = text ?? "";
  els.cameraNote.hidden = !text;
}

function openCamera() {
  if (els.cameraDialog.open) return;
  state.camera = {
    stream: null,
    facing: "environment",
    deviceId: null,
    devices: [],
    request: 0,
    zoom: null,
    // Continuous mode while it is on (see `setContinuous`): { due, taking, seen }.
    continuous: null,
  };
  els.continuousPhotos.checked = false;
  renderCamera();
  els.switchCamera.hidden = true;
  els.cameraVideo.classList.remove("mirrored");
  showCameraNote(null);
  els.cameraDialog.showModal();
  watchMic();
  startCamera();
}

// Let the camera go (the view stays as it is).
function stopCamera(camera) {
  camera.request += 1; // an opening still on its way is let go when it comes
  for (const track of camera.stream?.getTracks() ?? []) track.stop();
  camera.stream = null;
  camera.zoom = null;
  els.cameraVideo.srcObject = null;
  renderCamera();
  renderZoom();
}

// Open the camera in the view: the one facing away first, or `choice`: { deviceId }
// or { facing } (exactly that way). True once it shows.
async function startCamera(choice = {}) {
  const camera = state.camera;
  if (!camera) return false;
  const blocked = cameraUnavailable();
  if (blocked) {
    showCameraNote(blocked);
    return false;
  }
  stopCamera(camera);
  const request = camera.request;
  let video = { ...CAMERA_VIDEO, facingMode: { ideal: "environment" } };
  if (choice.deviceId) video = { ...CAMERA_VIDEO, deviceId: { exact: choice.deviceId } };
  else if (choice.facing) video = { ...CAMERA_VIDEO, facingMode: { exact: choice.facing } };
  else if (camera.deviceId) video = { ...CAMERA_VIDEO, deviceId: { exact: camera.deviceId } };
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
  } catch (err) {
    if (state.camera === camera && camera.request === request) showCameraNote(cameraError(err));
    return false;
  }
  if (state.camera !== camera || camera.request !== request || document.hidden) {
    for (const track of stream.getTracks()) track.stop();
    return false;
  }
  camera.stream = stream;
  const track = stream.getVideoTracks()[0];
  const settings = track.getSettings?.() ?? {};
  camera.deviceId = settings.deviceId ?? null;
  camera.facing = settings.facingMode || null;
  track.addEventListener("ended", () => {
    // Stopped by the browser or the system (another app took the camera, say); the
    // page's own stop fires nothing.
    if (state.camera !== camera || camera.stream !== stream) return;
    stopCamera(camera);
    showCameraNote("The camera stopped. Press Cancel, then Photo to try again.");
  });
  els.cameraVideo.classList.toggle("mirrored", camera.facing === "user");
  camera.zoom = cameraZoom(track);
  renderZoom();
  els.cameraVideo.srcObject = stream;
  els.cameraVideo.play().catch(() => {});
  showCameraNote(null);
  listCameras(camera); // the shutter works once the frames come (`loadedmetadata`)
  return true;
}

// The switch shows when there is more than one camera; their ids, and so their
// number, are known once the camera is allowed.
async function listCameras(camera) {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    camera.devices = devices.filter((d) => d.kind === "videoinput").map((d) => d.deviceId);
  } catch {
    camera.devices = [];
  }
  if (state.camera === camera) renderSwitch(camera);
}

// The switch says where it goes: on a phone to the camera facing the other way,
// elsewhere to the next one in the list.
function renderSwitch(camera) {
  const count = camera.devices.length;
  els.switchCamera.hidden = count < 2;
  let label = "Switch to the front camera";
  if (camera.facing === "user") label = "Switch to the back camera";
  else if (camera.facing !== "environment") {
    const at = camera.devices.indexOf(camera.deviceId);
    label = `Switch to the next camera (this is ${at + 1} of ${count})`;
  }
  els.switchCamera.setAttribute("aria-label", label);
  els.switchCamera.title = label;
}

// The other camera: on a phone the one facing the other way (a phone's several back
// cameras all face away, and the browser picks one of them for "environment": the
// others are reached by zooming, where the phone's camera offers it), elsewhere the
// next one in the list.
async function switchCamera() {
  const camera = state.camera;
  if (!camera || camera.devices.length < 2) return;
  if (camera.facing === "user" || camera.facing === "environment") {
    const other = camera.facing === "user" ? "environment" : "user";
    if (await startCamera({ facing: other })) return;
    if (state.camera !== camera) return;
  }
  const at = camera.devices.indexOf(camera.deviceId);
  await startCamera({ deviceId: camera.devices[(at + 1) % camera.devices.length] });
}

// -- zoom --

// The zoom of a camera's `track`: its own (`hardware`), in the units and range it
// gives, from where it starts (`base`, shown as 1×); else digital, 1× to as far as the
// frame allows once its size is known (`fitDigitalZoom`).
function cameraZoom(track) {
  const range = track.getCapabilities?.().zoom;
  if (range && range.max > range.min) {
    const at = track.getSettings?.().zoom;
    const base = Number.isFinite(at) ? at : Math.max(range.min, Math.min(1, range.max));
    const step = range.step > 0 ? range.step : (range.max - range.min) / 100;
    return { hardware: true, min: range.min, max: range.max, step, base, value: base };
  }
  return { hardware: false, min: 1, max: 1, step: 0.1, base: 1, value: 1 };
}

function fitDigitalZoom(camera, video) {
  const zoom = camera.zoom;
  if (!zoom || zoom.hardware) return;
  const side = Math.max(video.videoWidth, video.videoHeight);
  zoom.max = Math.max(1, Math.min(ZOOM_DIGITAL_MAX, Math.floor((side / ZOOM_CUT_SIDE) * 10) / 10));
  zoom.value = Math.min(zoom.value, zoom.max);
  renderZoom();
}

// The zoom the photo is cut by: 1 when the camera zooms itself.
function digitalZoom(camera) {
  return camera?.zoom && !camera.zoom.hardware ? camera.zoom.value : 1;
}

// A zoom as the person reads it: how many times the starting view.
function zoomText(zoom) {
  return `${Math.round((zoom.value / zoom.base) * 10) / 10}×`;
}

function renderZoom() {
  const zoom = state.camera?.zoom;
  const shown = Boolean(zoom && zoom.max > zoom.min);
  els.cameraZoom.hidden = !shown;
  els.cameraVideo.style.setProperty("--zoom", String(digitalZoom(state.camera)));
  if (!shown) return;
  const text = zoomText(zoom);
  els.zoomLevel.min = String(zoom.min);
  els.zoomLevel.max = String(zoom.max);
  els.zoomLevel.step = String(zoom.step);
  els.zoomLevel.value = String(zoom.value);
  els.zoomLevel.setAttribute("aria-valuetext", text);
  els.zoomFactor.textContent = text;
  els.zoomOut.disabled = zoom.value <= zoom.min;
  els.zoomIn.disabled = zoom.value >= zoom.max;
}

// Zoom to `value` (in the camera's units), kept within its range and steps.
function setZoom(value) {
  const camera = state.camera;
  const zoom = camera?.zoom;
  if (!zoom || !Number.isFinite(value)) return;
  const steps = Math.round((value - zoom.min) / zoom.step);
  const next = Math.min(zoom.max, Math.max(zoom.min, zoom.min + steps * zoom.step));
  if (next === zoom.value) return;
  zoom.value = next;
  renderZoom();
  if (zoom.hardware) applyCameraZoom(camera, zoom);
}

// The camera's own zoom, one change at a time: one asked for meanwhile (a pinch asks
// for many) waits, and only the last is made.
async function applyCameraZoom(camera, zoom) {
  if (zoom.applying) {
    zoom.again = true;
    return;
  }
  zoom.applying = true;
  try {
    do {
      zoom.again = false;
      const track = camera.stream?.getVideoTracks()[0];
      if (!track || camera.zoom !== zoom) break;
      await track.applyConstraints({ advanced: [{ zoom: zoom.value }] });
    } while (zoom.again);
  } catch (err) {
    console.debug("voicedm: the camera did not zoom:", err.message);
  } finally {
    zoom.applying = false;
  }
}

// − and +: to the next whole ZOOM_STEP of times the starting view.
function stepZoom(direction) {
  const zoom = state.camera?.zoom;
  if (!zoom) return;
  const times = zoom.value / zoom.base;
  const next = direction > 0
    ? (Math.floor(times / ZOOM_STEP + 1e-6) + 1) * ZOOM_STEP
    : (Math.ceil(times / ZOOM_STEP - 1e-6) - 1) * ZOOM_STEP;
  setZoom(next * zoom.base);
}

// Two fingers on the picture zoom it, by how far they move apart or together.
const pinch = { points: new Map(), from: null };

function pinchSpread() {
  const [a, b] = [...pinch.points.values()];
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function pinchDown(event) {
  if (event.pointerType !== "touch" || !state.camera?.zoom) return;
  pinch.points.set(event.pointerId, { x: event.clientX, y: event.clientY });
  if (pinch.points.size === 2) pinch.from = { spread: pinchSpread(), value: state.camera.zoom.value };
}

function pinchMove(event) {
  if (!pinch.points.has(event.pointerId)) return;
  pinch.points.set(event.pointerId, { x: event.clientX, y: event.clientY });
  if (pinch.points.size !== 2 || !pinch.from?.spread) return;
  setZoom(pinch.from.value * (pinchSpread() / pinch.from.spread));
}

function pinchUp(event) {
  pinch.points.delete(event.pointerId);
  if (pinch.points.size < 2) pinch.from = null;
}

// The shutter: the frame shown now goes to be described, and the view closes so the
// transcript, where the photo is being looked at, is in sight. No second step: the
// next photo is one more press away. In continuous mode the view stays open, and the
// photo taken now stands for the one that would have come next.
function takePhoto() {
  if (state.camera) shoot(state.camera);
}

// Take the frame shown now and send it: by the shutter, or by itself (`continuous`).
async function shoot(camera, { continuous = false } = {}) {
  const video = els.cameraVideo;
  if (!camera.stream || !video.videoWidth || state.describing || camera.continuous?.taking) return;
  const canvas = cameraFrame(video, digitalZoom(camera));
  const auto = camera.continuous;
  // The first photo of a run goes as one the person took: there is nothing before it
  // for the bot to compare it with.
  const wording = continuous && Boolean(auto?.seen);
  if (auto) {
    auto.seen = true;
    auto.due = false;
    auto.taking = true;
    showCameraNote(null);
    renderCamera();
  } else {
    closeCamera();
  }
  const blob = await new Promise((done) => canvas.toBlob(done, "image/jpeg", PHOTO_QUALITY));
  if (auto) auto.taking = false;
  if (!blob) {
    setNotice("photo", "error", "The photo could not be made.");
    stopContinuous("the photo could not be made.");
    renderCamera();
    return;
  }
  sendPhoto(blob, { continuous: wording });
}

// -- continuous photos: one taken by itself each time the bot has answered --
//
// While the switch is on, the view stays open and takes a photo each time the bot has
// finished a reply: spoken to its end, or cut off and the turn over (`replyEnded`,
// from the page's own signal that the bot went quiet). The first is taken when the
// switch goes on, unless the bot is answering then. Never two at once: a reply that
// ends while a photo is described (one to what the person said meanwhile) is not
// followed by another; the reply to the photo is. It waits while the call reconnects,
// the page is out of sight (the camera is off then) or another dialog covers the view,
// and stops when the switch goes off, the view closes, the call ends, a photo is not
// described or the bot could not answer. The page keeps the screen on while it is in
// sight, call or not (`keepScreenOn`), so nothing more is asked for here.

function setContinuous(on) {
  const camera = state.camera;
  if (!camera) return;
  camera.continuous = on ? { due: true, taking: false, seen: false } : null;
  els.continuousPhotos.checked = on;
  if (on) showCameraNote(null);
  continuousTick();
}

function stopContinuous(why) {
  if (!state.camera?.continuous) return;
  setContinuous(false);
  showCameraNote(`Continuous photos stopped: ${why}`);
}

// The bot has finished a reply, or the turn is over without one: the next photo is due.
function replyEnded() {
  const auto = state.camera?.continuous;
  if (!auto) return;
  auto.due = true;
  continuousTick();
}

function otherDialogOpen() {
  return [...document.querySelectorAll("dialog[open]")].some((d) => d !== els.cameraDialog);
}

// What a photo that is due waits for, if anything.
function continuousWait() {
  const camera = state.camera;
  if (camera.continuous.taking || state.describing) return "describing";
  if (!canType()) return "call";
  if (["thinking", "speaking"].includes(state.callState) || replyInProgress()) return "reply";
  if (otherDialogOpen()) return "covered";
  if (document.hidden || !camera.stream || !els.cameraVideo.videoWidth) return "camera";
  return null;
}

// Take the photo that is due, if nothing stands in the way.
function continuousTick() {
  const camera = state.camera;
  const auto = camera?.continuous;
  if (auto?.due && !continuousWait()) shoot(camera, { continuous: true });
  renderCamera();
}

// What continuous mode is doing now, over the picture.
const CONTINUOUS_STATES = {
  taking: "Taking a photo…",
  describing: "Looking at the photo…",
  reply: "Next photo after the reply",
  call: "Waiting for the call",
  covered: "Paused under another window",
  camera: "Waiting for the camera",
};

function renderCamera() {
  const camera = state.camera;
  const auto = camera?.continuous;
  els.takePhoto.disabled =
    !camera?.stream || !els.cameraVideo.videoWidth || state.describing || Boolean(auto?.taking);
  els.cameraDialog.classList.toggle("continuous", Boolean(auto));
  els.continuousState.hidden = !auto;
  if (!auto) return;
  let now = auto.taking ? "taking" : state.describing ? "describing" : "reply";
  if (auto.due && now === "reply") now = continuousWait() ?? "taking";
  els.continuousState.textContent = `Continuous · ${CONTINUOUS_STATES[now]}`;
}

// Close the view and let the camera go: Cancel, Escape, a photo taken, the call's end
// or the page going away.
function closeCamera() {
  const camera = state.camera;
  state.camera = null;
  els.continuousPhotos.checked = false; // continuous mode ends with the view
  if (camera) stopCamera(camera);
  if (els.cameraDialog.open) els.cameraDialog.close();
  if (camera) micAfterCamera();
}

// The camera is let go while the page is out of sight, and opened again when it comes
// back with the view still open.
function cameraVisibility() {
  const camera = state.camera;
  if (!camera) return;
  if (document.hidden) {
    stopCamera(camera);
  } else if (!camera.stream) {
    startCamera();
  }
}

// The call's microphone while the camera is open: a track the browser ends, or mutes
// and does not unmute by the time the camera is let go, is replaced (`recoverMic`).
function watchMic() {
  const track = state.mic?.getAudioTracks()[0];
  if (!track || state.micWatch?.track === track) return;
  const watch = { track };
  const lost = () => {
    if (state.micWatch !== watch) return;
    if (track.readyState === "ended") recoverMic(track);
  };
  track.addEventListener("ended", lost);
  watch.stop = () => track.removeEventListener("ended", lost);
  state.micWatch = watch;
}

function micAfterCamera() {
  const watch = state.micWatch;
  if (!watch) return;
  // A paused call's sound (iOS pauses it at times when capture starts) goes on.
  if (inCall() && els.remote.srcObject && els.remote.paused) els.remote.play().catch(() => {});
  setTimeout(() => {
    if (state.micWatch !== watch || els.cameraDialog.open) return;
    watch.stop();
    state.micWatch = null;
    const track = watch.track;
    const stillMuted = track.muted && !document.hidden;
    if (inCall() && (track.readyState === "ended" || stillMuted)) recoverMic(track);
  }, MIC_WATCH_MS);
}

// A new microphone in the place of `lost` (ended, or muted for good): asked for as
// the call asked for it, it goes into the call's peer connection as the same
// sender's track, so the call does not connect again; the mute button's state holds.
async function recoverMic(lost) {
  const call = state.call;
  const old = state.mic;
  if (!call || !old || old.getAudioTracks()[0] !== lost || state.recoveringMic) return;
  state.recoveringMic = true;
  try {
    const mic = await navigator.mediaDevices.getUserMedia({ audio: micAudio() });
    if (state.call !== call || state.mic !== old) {
      for (const track of mic.getTracks()) track.stop();
      return;
    }
    const track = mic.getAudioTracks()[0];
    const sender = state.pc?.getSenders().find((s) => s.track === lost);
    await sender?.replaceTrack(track);
    for (const t of old.getTracks()) t.stop();
    state.mic = mic;
    applyMute();
    console.info("voicedm: the microphone stopped when the camera opened; a new one took its place");
  } catch (err) {
    setNotice("mic", "error", `The microphone stopped when the camera opened. ${micError(err)}`);
  } finally {
    state.recoveringMic = false;
  }
}

// -- photo settings, in their own section: of the app, not of the session --

// The models that can see, by server: from /api/models (`vision` in a model's
// capabilities).
function seeingModels() {
  return state.models
    .map((entry) => ({
      server: entry.server,
      models: entry.models.filter((m) => m.capabilities?.includes("vision")),
    }))
    .filter((entry) => entry.models.length);
}

function renderPhotoSettings() {
  const photo = state.photo;
  els.photoModel.disabled = !photo;
  if (!photo) return;
  const chosen = photo.model ? modelKey(photo.server, photo.model) : "";
  const none = new Option("None: photos cannot be sent", "");
  const groups = seeingModels().map(({ server, models }) => {
    const group = document.createElement("optgroup");
    group.label = serverLabel(server) ?? "Ollama";
    for (const m of models) group.append(new Option(shortModel(m.name), modelKey(server, m.name)));
    return group;
  });
  els.photoModel.replaceChildren(none, ...groups);
  if (chosen && ![...els.photoModel.options].some((o) => o.value === chosen)) {
    const gone = new Option(`${modelLabel(photo.server, photo.model)} (not available)`, chosen);
    els.photoModel.append(gone);
  }
  els.photoModel.value = chosen;
  els.photoModelHint.textContent = photoHint(photo);
  els.photoKeepAlive.value = String(photo.keep_alive);
  els.photoKeepAliveHint.textContent = photoKeepAliveHint(photo);
  els.photoKeepAliveField.classList.toggle("inactive", !photo.model);
  els.photoReasoning.value = photo.reasoning;
  els.photoReasoningField.classList.toggle("inactive", !photo.model);
  for (const text of PHOTO_TEXTS) text.show(photo);
  renderSectionStates();
}

// What the choice costs, beside the chat model of the session shown.
function photoHint(photo) {
  if (!photo.model) {
    return seeingModels().length
      ? "Choose a model that can see to send photos in a call. It describes each photo, and the bot answers the description."
      : "None of the models listed can see. A model that can see describes each photo, and the bot answers the description.";
  }
  const s = state.session;
  const server = s ? sessionServer(s) : null;
  if (server !== photo.server) {
    return "On another server than this session's model, so describing a photo does not touch the chat model's memory.";
  }
  if (s.model === photo.model) {
    return "The chat model itself: on a server that keeps one conversation per model, describing a photo replaces what it has read of the conversation, so the next reply reads it all again.";
  }
  return "On the same server as this session's model: both must fit in its memory, or describing a photo pushes the chat model out, and the next reply waits for it to load and read the conversation again.";
}

// What the time trades, and whether it applies to the session shown.
function photoKeepAliveHint(photo) {
  const trade = "A longer time makes the next photo faster and holds the server's memory longer.";
  const s = state.session;
  if (photo.model && s && s.model === photo.model && sessionServer(s) === photo.server) {
    return `${trade} Not with this session: its photo model is its own model, which stays loaded as “Keep the model loaded” in Model says.`;
  }
  return trade;
}

async function patchPhotoSettings(changes) {
  try {
    state.photo = await api("PATCH", "/api/photo-settings", changes);
    setSettingsNote("Saved.");
    setNotice("photo");
    return true;
  } catch (err) {
    setSettingsNote(`Not saved: ${err.message}`, true);
    return false;
  } finally {
    if (state.session) renderPhotoSettings();
    renderPhotoControls();
  }
}

function choosePhotoReasoning() {
  return patchPhotoSettings({ reasoning: els.photoReasoning.value });
}

function choosePhotoKeepAlive() {
  return patchPhotoSettings({ keep_alive: Number(els.photoKeepAlive.value) });
}

async function choosePhotoModel() {
  const value = els.photoModel.value;
  if (!value) return patchPhotoSettings({ model: null });
  const [server, model] = JSON.parse(value);
  return patchPhotoSettings({ model, server });
}

// A photo setting's text with a built-in default, in a field of its own, as a
// session's (`defaultText`) but for every session: the photo settings have `key` (the
// owner's text, null for the built-in one), `key_effective` (the text in use) and
// `key_default`. The field shows what was typed and not stored yet, else the text in
// use; it looks inactive while no photo model is chosen. It is stored when the field
// is left, its section is left or Settings closes, if it changed; Reset goes back to
// the built-in text. Text the server refuses stays in the field, to be put right.
function photoText({ key, field, box, reset, status }) {
  const text = {
    draft: null, // typed and not stored yet
    saving: null, // the text being sent

    show(photo) {
      if (document.activeElement !== field) field.value = text.draft ?? photo[`${key}_effective`];
      text.render();
    },

    render() {
      const photo = state.photo;
      const own = field.value.trim() !== photo[`${key}_default`];
      reset.disabled = !own;
      status.textContent = own ? "Your own text." : "The default text.";
      box.classList.toggle("inactive", !photo.model);
    },

    async save() {
      const photo = state.photo;
      const typed = field.value;
      if (!photo || text.draft === null) return;
      if (typed.trim() === photo[`${key}_effective`]) {
        text.draft = null;
        return;
      }
      if (typed === text.saving) return;
      text.saving = typed;
      const saved = await patchPhotoSettings({ [key]: typed });
      text.saving = null;
      if (saved && text.draft === typed) {
        text.draft = null;
      } else if (!saved && text.draft === typed) {
        setSettingsNote(
          `${els.settingsNote.textContent.replace(/[.\s]*$/, ".")} Your text is kept and saved when you leave the field or close Settings.`,
          true,
        );
      }
    },

    reset() {
      text.draft = null;
      field.value = state.photo[`${key}_default`];
      patchPhotoSettings({ [key]: null });
    },
  };
  field.addEventListener("input", () => {
    text.draft = field.value;
    if (state.photo) text.render();
  });
  field.addEventListener("blur", text.save);
  reset.addEventListener("click", text.reset);
  return text;
}

// What the photo model is asked with each photo, and the words the bot gets each
// description in: for a photo sent, and for one taken by itself in continuous mode.
const PHOTO_TEXTS = [
  photoText({
    key: "prompt",
    field: els.photoPrompt,
    box: els.photoPromptField,
    reset: els.resetPhotoPrompt,
    status: els.photoPromptState,
  }),
  photoText({
    key: "wording",
    field: els.photoWording,
    box: els.photoWordingField,
    reset: els.resetPhotoWording,
    status: els.photoWordingState,
  }),
  photoText({
    key: "camera_wording",
    field: els.cameraWording,
    box: els.cameraWordingField,
    reset: els.resetCameraWording,
    status: els.cameraWordingState,
  }),
];

function savePhotoTexts() {
  for (const text of PHOTO_TEXTS) text.save();
}

// -- the things of the app kept in a list in Settings (the tools, the groups of random
// messages): a row each with a switch, and a screen to edit one in place of the list,
// with its own Back. What such a screen holds is stored only by Save. --

// The screens there are, for what concerns Settings as a whole: Back, Escape, closing
// it, leaving the page.
const editors = [];

function editorShown() {
  return editors.find((editor) => editor.shown());
}

// The one with changes not saved, in sight or not.
function editorChanged() {
  return editors.find((editor) => editor.changed());
}

// The screen that edits one thing of a list:
// `section`, the section of Settings it is in, and `path`, where the API has the list;
// `form`, `heading`, `name` (its first field), `note`, `save`, `remove`, `back`, and
// the `list` and its `add` button, its elements;
// `items()`, the things listed (null until loaded), and `setItems(items)`;
// `available()`, whether the server has them at all;
// `title` and `unnamed`, what a new one is called as the heading and in a sentence;
// `fill(item)`, its fields filled in (null for a new one), and `fields()`, the thing as
// it stands in them, as the API takes it;
// `problems()`, what keeps it from being saved, by field and in the order of the screen:
// { text, fix } (`fix`, a button that puts it right: { label, run });
// `render()`, the section drawn again, and `refresh()`, what else follows from the
// fields after every change to them;
// `saved(item)`, what saving came to; `removal`, what removing one means;
// `enter(field)`, whether Enter in a one-line field does something of its own there.
function sectionEditor({
  section, path, form, heading, name, note, save, remove, back, list, add,
  items, setItems, available = () => true, title, unnamed,
  fill, fields, problems, render, refresh = () => {}, saved, removal, enter = () => false,
}) {
  const editor = {
    section,
    // What is being edited, while its screen is shown: { id (null for a new one),
    // saved (its fields as they were stored, as JSON), checked (the fields left at
    // least once, whose problems are shown), checkAll (Save was pressed, so every
    // field's are) } and what `fill` adds. Kept while another section is shown.
    edit: null,
    busy: false, // a save or removal is on its way
    said: null, // how the last save or removal went: { text, error }, or null

    shown() {
      return state.settingsSection === section && editor.edit !== null && available();
    },

    open(id) {
      const item = id === null ? null : items()?.find((i) => i.id === id);
      if (id !== null && !item) return;
      editor.edit = { id, saved: null, checked: new Set(), checkAll: false };
      fill(item);
      refresh();
      editor.edit.saved = JSON.stringify(fields());
      editor.said = null;
      // "Saved" from before would be read as said of this one.
      if (!state.settingsNote?.error) setSettingsNote(null);
      heading.textContent = item ? item.name : title;
      remove.hidden = !item;
      editor.refresh();
      render();
      $(`panel-${section}`).scrollTop = 0;
      // A new one starts with its name; on a phone the keyboard would cover the screen
      // before it is read.
      (item || onPhone() ? heading : name).focus();
    },

    // What follows from the fields as they stand, after every change to them.
    refresh() {
      if (!editor.edit) return;
      refresh();
      editor.showProblems();
      editor.showNote();
    },

    // Each problem under its field, once the field was left or Save pressed; from then
    // on it follows what is typed. Not while a press is held (see `pressing`): a line
    // coming in would move what is being pressed.
    showProblems() {
      const { edit } = editor;
      if (!edit || state.pressing) return;
      const found = problems();
      for (const input of form.querySelectorAll("[data-problem]")) {
        const shown = edit.checkAll || edit.checked.has(input) ? found.get(input) : null;
        const slot = $(input.dataset.problem);
        if (shown) input.setAttribute("aria-invalid", "true");
        else input.removeAttribute("aria-invalid");
        if (slot.textContent && slot.dataset.text === shown?.text) continue;
        slot.dataset.text = shown?.text ?? "";
        slot.replaceChildren(...(shown ? [el("span", null, shown.text)] : []));
        if (!shown?.fix) continue;
        const button = el("button", "button small", shown.fix.label);
        button.type = "button";
        button.addEventListener("click", shown.fix.run);
        slot.append(button);
      }
    },

    // Above Save: what keeps it from being saved once Save was pressed, else how the
    // last save went if there is something to say, else whether there is anything to
    // save.
    showNote() {
      const wrong = editor.edit?.checkAll ? problems().size : 0;
      const shown = wrong
        ? { text: `Not saved: ${wrong > 1 ? `${wrong} fields need` : "one field needs"} a change.`, error: true }
        : editor.said;
      const unsaved = !shown && editor.changed();
      note.textContent = shown?.text ?? (unsaved ? "Changes not saved" : "");
      note.classList.toggle("error", shown?.error ?? false);
      note.classList.toggle("unsaved", unsaved);
    },

    say(text, error = false) {
      editor.said = text ? { text, error } : null;
      editor.showNote();
    },

    changed() {
      return editor.edit !== null && JSON.stringify(fields()) !== editor.edit.saved;
    },

    // Whether the screen may go: asked when it has changes not saved.
    async mayDrop() {
      if (!editor.changed()) return true;
      const typed = name.value.trim();
      return confirmAction({
        title: "Leave without saving?",
        text: `The changes to ${typed ? `“${typed}”` : unnamed} are not saved.`,
        ok: "Discard changes",
        cancel: "Keep editing",
      });
    },

    // Back to the list. Changes not saved are dropped only when the owner says so.
    async leave() {
      const { edit } = editor;
      if (!edit) return;
      if ((await editor.mayDrop()) && editor.edit === edit) editor.close(edit.id);
    },

    // The list again, the focus on the row of `id` (shown for a moment when it was
    // `kept`, just saved).
    close(id, kept = false) {
      editor.edit = null;
      render();
      const row = list.querySelector(`[data-id="${id}"]`);
      row?.classList.toggle("saved", kept);
      (row?.querySelector(".tool-open") ?? add).focus();
    },

    // One of the list as the server has it now, in its place by name.
    put(item) {
      const others = (items() ?? []).filter((i) => i.id !== item.id);
      const key = (i) => i.name.toLowerCase();
      setItems([...others, item].sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0)));
    },

    async store(event) {
      event.preventDefault();
      const { edit } = editor;
      if (!edit || editor.busy) return;
      const [wrong] = problems().keys();
      if (wrong) {
        edit.checkAll = true;
        editor.refresh();
        wrong.focus();
        return;
      }
      const sent = fields();
      editor.busy = true;
      save.disabled = true;
      editor.say("Saving…");
      try {
        const item = edit.id === null
          ? await api("POST", path, sent)
          : await api("PATCH", `${path}/${edit.id}`, sent);
        editor.put(item);
        if (editor.edit === edit) {
          // What was typed while it was being saved is not saved: the screen stays.
          edit.id = item.id;
          edit.saved = JSON.stringify(sent);
          if (editor.changed()) {
            heading.textContent = item.name;
            remove.hidden = false;
            editor.say(null);
          } else {
            editor.close(item.id, true);
          }
        }
        setSettingsNote(saved(item));
      } catch (err) {
        // On its own screen, or, when that was left meanwhile, at the top of Settings.
        const say = editor.edit === edit ? editor.say : setSettingsNote;
        say(`Not saved: ${err.message}`, true);
      } finally {
        editor.busy = false;
        save.disabled = false;
      }
    },

    async drop() {
      const { edit } = editor;
      if (!edit || edit.id === null || editor.busy) return;
      const called = items()?.find((i) => i.id === edit.id)?.name ?? name.value.trim();
      const yes = await confirmAction({
        title: `Remove “${called}”?`,
        text: removal,
        ok: "Remove",
        cancel: "Keep it",
      });
      if (!yes || editor.edit !== edit) return;
      editor.busy = true;
      try {
        await api("DELETE", `${path}/${edit.id}`);
      } catch (err) {
        if (err.status !== 404) {
          editor.say(`Not removed: ${err.message}`, true);
          editor.busy = false;
          return;
        }
      }
      editor.busy = false;
      const at = (items() ?? []).findIndex((i) => i.id === edit.id);
      setItems((items() ?? []).filter((i) => i.id !== edit.id));
      // On the one that took its place, or the last one.
      editor.close((items()[at] ?? items().at(-1))?.id);
      setSettingsNote(`Removed: ${called}.`);
    },
  };

  add.addEventListener("click", () => editor.open(null));
  back.addEventListener("click", editor.leave);
  form.addEventListener("submit", editor.store);
  remove.addEventListener("click", editor.drop);
  // A field left is checked.
  form.addEventListener("change", (event) => editor.edit?.checked.add(event.target));
  // After every change (rows are added and removed by a press).
  for (const type of ["input", "change", "click"]) form.addEventListener(type, editor.refresh);
  // Enter in a one-line field goes to the next field: it does not save. Ctrl+Enter (or
  // Cmd) does, from any field.
  form.addEventListener("keydown", (event) => {
    const field = event.target;
    if (event.key !== "Enter" || event.isComposing || !field.matches("input, select, textarea")) return;
    if (event.ctrlKey || event.metaKey) {
      event.preventDefault();
      form.requestSubmit();
    } else if (field.matches("input")) {
      event.preventDefault();
      if (enter(field)) return;
      const all = [...form.querySelectorAll("input, select, textarea")];
      all.slice(all.indexOf(field) + 1).find((next) => !next.disabled)?.focus();
    }
  });
  editors.push(editor);
  return editor;
}

// The rows of such a list, drawn again with the focus on the row it was on.
function renderRows(list, rows) {
  const focused = document.activeElement?.closest?.(".tool-row");
  const where = focused && list.contains(focused)
    ? [focused.dataset.id, document.activeElement.className]
    : null;
  list.replaceChildren(...rows);
  list.hidden = !rows.length;
  if (!where) return;
  const row = list.querySelector(`[data-id="${where[0]}"]`);
  row?.querySelector(`[class="${where[1]}"]`)?.focus();
}

// A row: the thing's name with a line or two about it, which opens its screen, and its
// switch, which applies at once.
function listRow(editor, item, { about, summary, onSwitch }) {
  const row = el("li", "tool-row");
  row.dataset.id = String(item.id);
  const open = el("button", "tool-open");
  open.type = "button";
  const words = el("span", "tool-words");
  words.append(el("span", "tool-name", item.name));
  if (about) words.append(el("span", "tool-about", about));
  words.append(el("span", "tool-summary", summary));
  open.append(words);
  open.addEventListener("click", () => editor.open(item.id));
  const toggle = el("input", "switch");
  toggle.type = "checkbox";
  toggle.setAttribute("role", "switch");
  toggle.checked = item.enabled;
  toggle.setAttribute("aria-label", `Use ${item.name}`);
  toggle.addEventListener("change", () => onSwitch(item, toggle.checked));
  row.append(open, toggle);
  return row;
}

// Settings closed by the owner (Done, a tap beside it, Escape). The other sections
// store what was typed as it closes; a tool or a group is stored only by Save, so its
// changes are asked about first, also from another section. "Keep editing" shows them.
async function closeSettings() {
  for (let editor = editorChanged(); editor; editor = editorChanged()) {
    const { edit } = editor;
    const drop = await editor.mayDrop();
    if (!drop) {
      if (editor.edit === edit) openSettingsAt(editor.section);
      return;
    }
    if (editor.edit === edit) editor.close(edit.id);
  }
  els.settings.close();
}

// Settings closed by the browser without a say for the page (see its "cancel"): the
// question comes after it, and "Keep editing" opens Settings again on the screen.
async function settingsClosed() {
  if (editorChanged()) await closeSettings();
}

// A field of a row (a parameter's, a header's, a message's), under its label.
function rowField(name, input) {
  const label = el("label", "row-field");
  label.append(el("span", null, name), input);
  return label;
}

// Where the problem with `input` is shown, in its row.
let problemSlots = 0;
function problemSlot(input) {
  const slot = el("p", "field-problem");
  slot.id = `row-problem-${++problemSlots}`;
  input.dataset.problem = slot.id;
  input.setAttribute("aria-describedby", slot.id);
  return slot;
}

// The rows of a list that count: one added here with nothing typed in it does not.
function filledRows(list) {
  return [...list.children].filter(
    (row) =>
      !row.dataset.added ||
      [...row.querySelectorAll("input:not([type=checkbox]), textarea")].some((input) => input.value.trim()),
  );
}

// -- random messages: of the app, in their own section. "Send random messages" and
// where one goes, a list of groups with a switch for each, and a screen to edit one. --

async function loadGroups() {
  try {
    state.groups = await api("GET", "/api/random-groups");
    state.groupsError = null;
  } catch (err) {
    state.groupsError = `Cannot list the groups: ${err.message}`;
  }
  renderGroups();
}

// "2 on"; nothing until it is known.
function randomStateLine() {
  if (state.randomOn === false) return "Off";
  if (state.randomOn === null || state.groups === null) return "";
  if (!state.groups.length) return "None";
  const on = state.groups.filter((group) => group.enabled).length;
  return on ? `${on} on` : "None on";
}

function renderGroups() {
  const editing = groupEditor.shown();
  els.randomListView.hidden = editing;
  els.groupEditor.hidden = !editing;
  els.randomOn.checked = state.randomOn ?? false;
  els.randomOn.disabled = state.randomOn === null;
  els.randomPlacement.value = state.randomPlacement ?? "before";
  els.randomPlacement.disabled = state.randomPlacement === null;
  els.randomListView.classList.toggle("all-off", state.randomOn === false);
  const groups = state.groups ?? [];
  renderRows(els.groupList, groups.map(groupRow));
  els.groupsLoading.hidden = state.groups !== null || state.groupsError !== null;
  els.groupsEmpty.hidden = state.groups === null || groups.length > 0;
  els.addGroup.disabled = state.groups === null;
  // The one thing to do while there are none.
  els.addGroup.classList.toggle("call", state.groups !== null && !groups.length);
  els.randomNote.textContent = state.groupsError ?? "";
  renderSectionStates();
  renderSettingsLayout();
}

function groupRow(group) {
  const count = group.messages.length;
  return listRow(groupEditor, group, {
    about: group.messages[0],
    summary: `${group.chance}% · ${count} ${count === 1 ? "message" : "messages"}`,
    onSwitch: switchGroup,
  });
}

async function setRandomOn(on) {
  try {
    const settings = await api("PATCH", "/api/app-settings", { random_messages: on });
    state.randomOn = settings.random_messages;
    setSettingsNote(
      on
        ? "Saved: random messages on from the next thing you say."
        : "Saved: no random messages from the next thing you say.",
    );
  } catch (err) {
    setSettingsNote(`Not saved: ${err.message}`, true);
  }
  renderGroups();
}

async function setRandomPlacement(placement) {
  try {
    const settings = await api("PATCH", "/api/app-settings", { random_placement: placement });
    state.randomPlacement = settings.random_placement;
    setSettingsNote(`Saved: random messages go right ${settings.random_placement} what you say.`);
  } catch (err) {
    setSettingsNote(`Not saved: ${err.message}`, true);
  }
  renderGroups();
}

async function switchGroup(group, on) {
  try {
    const saved = await api("PATCH", `/api/random-groups/${group.id}`, { enabled: on });
    groupEditor.put(saved);
    setSettingsNote(`Saved: ${saved.name} ${on ? "on" : "off"} from the next thing you say.`);
  } catch (err) {
    setSettingsNote(`Not saved: ${err.message}`, true);
    if (err.status === 404) await loadGroups();
  }
  renderGroups();
}

const groupEditor = sectionEditor({
  section: "random",
  path: "/api/random-groups",
  form: els.groupEditor,
  heading: els.groupEditorHeading,
  name: els.groupName,
  note: els.groupNote,
  save: els.saveGroup,
  remove: els.removeGroup,
  back: els.groupBack,
  list: els.groupList,
  add: els.addGroup,
  items: () => state.groups,
  setItems: (groups) => {
    state.groups = groups;
  },
  title: "New group",
  unnamed: "the new group",
  fill: fillGroup,
  fields: groupFields,
  problems: groupProblems,
  render: renderGroups,
  refresh: numberGroupMessages,
  saved: savedGroupText,
  removal: "Its messages are no longer sent. Those already sent stay in the conversations.",
});

function fillGroup(group) {
  els.groupName.value = group?.name ?? "";
  els.groupChance.value = String(group?.chance ?? 10);
  els.groupMessages.replaceChildren(
    ...(group ? group.messages.map(groupMessageRow) : [groupMessageRow()]),
  );
  els.groupEnabled.checked = group?.enabled ?? true;
}

// A message of the group. There is always a row to write one in: the last one removed
// leaves an empty one.
function groupMessageRow(text = null) {
  const item = el("li", "group-row");
  if (text === null) item.dataset.added = "yes";
  const input = el("textarea", "group-message");
  Object.assign(input, { value: text ?? "", rows: 2, maxLength: 2000 });
  const slot = problemSlot(input);
  const remove = el("button", "button small danger", "Remove");
  remove.type = "button";
  remove.addEventListener("click", () => {
    const next = item.nextElementSibling ?? item.previousElementSibling;
    item.remove();
    if (!next) els.groupMessages.append(groupMessageRow());
    (next ? els.addMessage : els.groupMessages.querySelector(".group-message")).focus();
  });
  item.append(rowField("", input), slot, remove);
  return item;
}

// "Message 2", as the rows stand.
function numberGroupMessages() {
  [...els.groupMessages.children].forEach((row, i) => {
    row.querySelector(".row-field span").textContent = `Message ${i + 1}`;
    row.querySelector("button").setAttribute("aria-label", `Remove message ${i + 1}`);
  });
}

// As the server keeps a message: on one line, as it is sent.
function oneLine(text) {
  return text.trim().replace(/\s+/g, " ");
}

// The group as it stands in its screen, as the API takes it. A chance that is no number
// stays as it was typed.
function groupFields() {
  const chance = els.groupChance.value.trim().replace(/\s*%$/, "");
  return {
    name: oneLine(els.groupName.value),
    chance: /^\d+$/.test(chance) ? Number(chance) : chance,
    messages: filledRows(els.groupMessages).map((row) =>
      oneLine(row.querySelector(".group-message").value),
    ),
    enabled: els.groupEnabled.checked,
  };
}

// The server's rules (random_messages.check_group) that a person runs into; the server
// has the last word.
function groupProblems() {
  const problems = new Map();
  const add = (input, text) => problems.set(input, { text, fix: null });
  const { name, chance } = groupFields();
  const same = (g) => g.id !== groupEditor.edit.id && g.name.toLowerCase() === name.toLowerCase();
  if (!name) add(els.groupName, "A name is needed.");
  else if (state.groups?.some(same)) add(els.groupName, `Another group is called ${name}.`);
  if (typeof chance !== "number" || chance > 100) {
    add(els.groupChance, "A whole number from 0 to 100.");
  }
  const rows = filledRows(els.groupMessages);
  if (!rows.length) {
    add(els.groupMessages.querySelector(".group-message"), "A group needs at least one message.");
  }
  for (const row of rows) {
    const input = row.querySelector(".group-message");
    if (!input.value.trim()) add(input, "Write the message, or remove it.");
  }
  return problems;
}

// What saving came to: whether the group can be picked now, and if not, why.
function savedGroupText(group) {
  if (!group.enabled) return `Saved: ${group.name}. It is off, so nothing of it is sent.`;
  if (group.chance === 0) return `Saved: ${group.name}. Its chance is 0%, so nothing of it is sent.`;
  if (state.randomOn === false) {
    return `Saved: ${group.name}. “Send random messages” is off, so nothing is sent yet.`;
  }
  return `Saved: ${group.name}. It counts from the next thing you say.`;
}

// -- tools: of the app, in their own section. A list with a switch for each, and a
// screen to edit one, Try it on it, and a dialog for a call of one in the transcript. --

// The parameter types, as the server names them and as the page says them.
const TOOL_TYPES = [
  ["text", "Text"],
  ["number", "Number"],
  ["boolean", "Yes or no"],
];

// How a call went, in a few words, by its outcome (tools.ToolResult on the server).
const TOOL_OUTCOMES = {
  ok: "Answered",
  error: "Answered with an error",
  failed: "No answer",
  refused: "Answer not read",
  "not-run": "Not run",
  interrupted: "Interrupted",
};

// What the model is told of a call cut off with its reply (tools.INTERRUPTED); the
// page shows it until the stored conversation is shown again.
const TOOL_CUT_OFF =
  "The call was interrupted before its answer came: the request had been sent and may " +
  "have taken effect.";

// Whether the server has the tools at all (VOICEDM_TOOLS); assumed until it says.
function toolsAvailable() {
  return state.health?.tools !== false;
}

async function loadTools() {
  if (!toolsAvailable()) {
    renderTools();
    return;
  }
  try {
    state.tools = await api("GET", "/api/tools");
    state.toolsError = null;
  } catch (err) {
    state.toolsError = `Cannot list the tools: ${err.message}`;
  }
  renderTools();
}

function toolsStateLine() {
  if (!toolsAvailable()) return "Off on this server";
  if (state.toolsOn === false) return "Off";
  if (state.toolsOn === null || state.tools === null) return "";
  if (!state.tools.length) return "None";
  const on = state.tools.filter((tool) => tool.enabled).length;
  return on ? `${on} on` : "None on";
}

// "GET · example.com"
function toolSummary(tool) {
  let host = tool.url;
  try {
    host = new URL(tool.url.replace(/\{[^{}]*\}/g, "x")).host;
  } catch {
    // Shown as written.
  }
  return `${tool.method} · ${host}`;
}

function renderTools() {
  const available = toolsAvailable();
  const editing = toolEditor.shown();
  els.toolsUnavailable.hidden = available;
  els.toolsListView.hidden = !available || editing;
  els.toolEditor.hidden = !editing;
  els.toolsOn.checked = state.toolsOn ?? false;
  els.toolsOn.disabled = state.toolsOn === null;
  els.toolsListView.classList.toggle("all-off", state.toolsOn === false);
  const tools = state.tools ?? [];
  renderRows(els.toolList, tools.map(toolRow));
  els.toolsLoading.hidden = state.tools !== null || state.toolsError !== null;
  els.toolsEmpty.hidden = state.tools === null || tools.length > 0;
  els.addTool.disabled = state.tools === null;
  // The one thing to do while there are none.
  els.addTool.classList.toggle("call", state.tools !== null && !tools.length);
  renderToolsModelNote();
  renderSectionStates();
  renderSettingsLayout();
}

function toolRow(tool) {
  return listRow(toolEditor, tool, {
    about: tool.description,
    summary: toolSummary(tool),
    onSwitch: switchTool,
  });
}

// Under "Use tools": why the session's model gets none, or why the list is missing.
function renderToolsModelNote() {
  const note = els.toolsModelNote;
  note.classList.toggle("error", Boolean(state.toolsError));
  if (state.toolsError) {
    note.textContent = state.toolsError;
    return;
  }
  const s = state.session;
  let text = "";
  if (s && state.toolsOn) {
    const shown = shownModel(s);
    const model = modelsOf(shown.server)?.models.find((m) => m.name === shown.name);
    const known = model?.capabilities?.length;
    if (known && !model.capabilities.includes("tools")) {
      text = `This session's model, ${shortModel(shown.name)}, cannot use tools: it is given none.`;
    }
  }
  note.textContent = text;
}

async function setToolsOn(on) {
  try {
    const settings = await api("PATCH", "/api/app-settings", { tools: on });
    state.toolsOn = settings.tools;
    setSettingsNote(on ? "Saved: tools on from the next reply." : "Saved: no tools from the next reply.");
  } catch (err) {
    setSettingsNote(`Not saved: ${err.message}`, true);
  }
  renderTools();
}

async function switchTool(tool, on) {
  try {
    const saved = await api("PATCH", `/api/tools/${tool.id}`, { enabled: on });
    toolEditor.put(saved);
    setSettingsNote(`Saved: ${saved.name} ${on ? "on" : "off"} from the next reply.`);
  } catch (err) {
    setSettingsNote(`Not saved: ${err.message}`, true);
    if (err.status === 404) await loadTools();
  }
  renderTools();
}

// -- a tool's screen --

const toolEditor = sectionEditor({
  section: "tools",
  path: "/api/tools",
  form: els.toolEditor,
  heading: els.toolEditorHeading,
  name: els.toolName,
  note: els.toolNote,
  save: els.saveTool,
  remove: els.removeTool,
  back: els.toolBack,
  list: els.toolList,
  add: els.addTool,
  items: () => state.tools,
  setItems: (tools) => {
    state.tools = tools;
  },
  available: toolsAvailable,
  title: "New tool",
  unnamed: "the new tool",
  fill: fillTool,
  fields: toolFields,
  problems: toolProblems,
  render: renderTools,
  refresh() {
    renderParameterPlaces();
    renderTryArguments();
  },
  saved: savedToolText,
  removal: "The model can no longer call it. Calls it has made stay in the conversations.",
  // Enter in a field of Try it tries it.
  enter(field) {
    if (!els.toolTryArguments.contains(field)) return false;
    if (!els.tryTool.disabled) tryTool();
    return true;
  },
});

function fillTool(tool) {
  els.toolName.value = tool?.name ?? "";
  els.toolDescription.value = tool?.description ?? "";
  els.toolMethod.value = tool?.method ?? "GET";
  els.toolUrl.value = tool?.url ?? "";
  els.toolParameters.replaceChildren(...(tool?.parameters ?? []).map(parameterRow));
  els.toolHeaders.replaceChildren(...(tool?.headers ?? []).map(headerRow));
  els.toolEnabled.checked = tool?.enabled ?? true;
  els.toolTryResult.replaceChildren();
  els.tryTool.disabled = false;
  state.toolTryRequest += 1; // an answer still to come for the last one is not shown
  toolEditor.edit.tryValues = {};
  toolEditor.edit.tryShown = null;
}

function parameterRow(parameter = null) {
  const p = parameter ?? { name: "", type: "text", description: "", required: true };
  const item = el("li", "tool-param");
  if (!parameter) item.dataset.added = "yes";
  const name = el("input", "param-name");
  Object.assign(name, { type: "text", value: p.name, maxLength: 64, placeholder: "Such as city" });
  name.autocomplete = "off";
  name.spellcheck = false;
  name.enterKeyHint = "next";
  name.setAttribute("autocapitalize", "off");
  name.setAttribute("aria-label", "Parameter name");
  const type = el("select", "param-type");
  type.setAttribute("aria-label", "Type");
  for (const [value, label] of TOOL_TYPES) {
    const option = el("option", null, label);
    option.value = value;
    type.append(option);
  }
  type.value = p.type;
  const description = el("input", "param-description");
  Object.assign(description, {
    type: "text",
    value: p.description,
    maxLength: 500,
    placeholder: "Such as: The city, in English",
  });
  description.enterKeyHint = "next";
  description.setAttribute("aria-label", "What it is, for the model");
  const required = el("label", "check param-required");
  const box = el("input");
  box.type = "checkbox";
  box.checked = p.required;
  required.append(box, el("span", null, "Required"));
  const remove = el("button", "button small danger", "Remove");
  remove.type = "button";
  const name_ = () => name.value.trim() || "without a name";
  remove.setAttribute("aria-label", `Remove the parameter ${name_()}`);
  name.addEventListener("input", () => {
    remove.setAttribute("aria-label", `Remove the parameter ${name_()}`);
  });
  remove.addEventListener("click", () => {
    item.remove();
    els.addParameter.focus();
  });
  const row = el("div", "param-line");
  row.append(required, remove);
  item.append(
    rowField("Name", name),
    rowField("Type", type),
    problemSlot(name),
    rowField("What it is, for the model", description),
    el("small", "param-place"),
    row,
  );
  return item;
}

// A header: its name, and its value, which the page never gets back once saved (`set`
// says one is): left blank, the saved one is kept.
function headerRow(header = null) {
  const item = el("li", "tool-header");
  if (header?.set) item.dataset.saved = header.name;
  if (!header) item.dataset.added = "yes";
  const name = el("input", "header-name");
  Object.assign(name, { type: "text", value: header?.name ?? "", maxLength: 100 });
  name.placeholder = "Such as X-Api-Key";
  name.autocomplete = "off";
  name.spellcheck = false;
  name.enterKeyHint = "next";
  name.setAttribute("autocapitalize", "off");
  name.setAttribute("aria-label", "Header name");
  const value = el("input", "header-value");
  value.type = "password";
  value.maxLength = 4000;
  value.autocomplete = "off";
  value.enterKeyHint = "next";
  value.placeholder = header?.set ? "Saved; blank keeps it" : "";
  value.setAttribute("aria-label", header?.set ? "Value (saved; blank keeps it)" : "Value");
  const remove = el("button", "button small danger", "Remove");
  remove.type = "button";
  remove.setAttribute("aria-label", `Remove the header ${header?.name || "without a name"}`);
  name.addEventListener("input", () => {
    remove.setAttribute("aria-label", `Remove the header ${name.value.trim() || "without a name"}`);
  });
  remove.addEventListener("click", () => {
    item.remove();
    els.addHeader.focus();
  });
  item.append(
    rowField("Name", name),
    rowField("Value", value),
    remove,
    problemSlot(name),
    problemSlot(value),
  );
  return item;
}

// A name as the model can use it: "get weather" is get_weather.
function toolWord(text) {
  return text.trim().replace(/\s+/g, "_");
}

// The parameters the URL has in braces, as {city}.
function namesInUrl() {
  return [...els.toolUrl.value.matchAll(/\{([^{}]*)\}/g)].map((match) => match[1]);
}

// Under each parameter, where its value goes in the request. One in the URL is always
// required, and its box says so; out of the URL again, it is as it was chosen.
function renderParameterPlaces() {
  const inUrl = new Set(namesInUrl());
  const query = ["GET", "DELETE"].includes(els.toolMethod.value);
  for (const row of els.toolParameters.children) {
    const name = toolWord(row.querySelector(".param-name").value);
    const box = row.querySelector(".param-required input");
    const here = inUrl.has(name);
    if (here && !box.disabled) row.dataset.required = box.checked ? "yes" : "";
    if (here) box.checked = true;
    else if (box.disabled) box.checked = Boolean(row.dataset.required);
    box.disabled = here;
    let place = "";
    if (here) place = `Goes in the URL, in place of {${name}}, so it is always required.`;
    else if (name) {
      place = query ? `Added to the URL, as ?${name}=…` : "Sent in the request's body, as JSON.";
    }
    row.querySelector(".param-place").textContent = place;
  }
}

// What keeps the tool from being saved, by field, in the order of the screen: the
// server's rules (tools.check_tool) that a person runs into, in a few words. The
// server has the last word.
function toolProblems() {
  const problems = new Map();
  const fields = toolFields();
  const word = /^[A-Za-z0-9_]+$/;
  const wordProblem = (name) => {
    if (!name) return "A name is needed.";
    return word.test(name) ? null : "Only the letters A to Z, digits and underscores (_).";
  };
  const add = (input, text, fix = null) => {
    if (text) problems.set(input, { text, fix });
  };

  const { id } = toolEditor.edit;
  const taken = state.tools?.some((t) => t.id !== id && t.name === fields.name);
  add(els.toolName, wordProblem(fields.name) ?? (taken ? `Another tool is called ${fields.name}.` : null));

  const url = fields.url;
  const host = url.match(/^https?:\/\/([^/?#]*)/i)?.[1];
  const names = fields.parameters.map((p) => p.name);
  const missing = [...new Set(namesInUrl())].filter((name) => !names.includes(name));
  if (!url) add(els.toolUrl, "An address is needed.");
  else if (host === undefined) add(els.toolUrl, "It must start with http:// or https://.");
  else if (/\s/.test(url)) add(els.toolUrl, "It may not have spaces in it.");
  else if (!host) add(els.toolUrl, "It needs a host, as in https://example.com/.");
  else if (/[{}]/.test(host)) add(els.toolUrl, "A parameter can come only after the host.");
  else if (host.includes("@")) add(els.toolUrl, "Put a user name or password in a header, not here.");
  else if (/[{}]/.test(url.replace(/\{[^{}]*\}/g, "")) || !missing.every((name) => word.test(name))) {
    add(els.toolUrl, "Braces go around a parameter's name, as {city}.");
  } else if (missing.length) {
    const list = missing.map((name) => `{${name}}`).join(", ");
    add(
      els.toolUrl,
      missing.length > 1 ? `${list} are not parameters yet.` : `${list} is not a parameter yet.`,
      {
        label: missing.length > 1 ? "Add them" : `Add the parameter ${missing[0]}`,
        run: () => addParameters(missing),
      },
    );
  }

  filledRows(els.toolParameters).forEach((row, i) => {
    const name = names[i];
    const twice = names.indexOf(name) < i ? `Another parameter is called ${name}.` : null;
    add(row.querySelector(".param-name"), wordProblem(name) ?? twice);
  });

  const rows = filledRows(els.toolHeaders);
  const headers = fields.headers.map((h) => h.name.toLowerCase());
  const stored = state.tools?.find((t) => t.id === id)?.headers ?? [];
  const saved = stored.map((h) => h.name.toLowerCase());
  rows.forEach((row, i) => {
    const { name, value } = fields.headers[i];
    let text = null;
    if (!name) text = "A name is needed.";
    else if (!/^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/.test(name)) text = "Only letters, digits and dashes.";
    else if (headers.indexOf(headers[i]) < i) text = `${name} is there twice.`;
    add(row.querySelector(".header-name"), text);
    if (name && !value.trim() && !saved.includes(headers[i])) {
      add(
        row.querySelector(".header-value"),
        row.dataset.saved ? "Its name changed: type its value again." : "A value is needed.",
      );
    }
  });
  return problems;
}

// Parameters the URL names, added with their names; what each one is comes next.
function addParameters(names) {
  const rows = names.map((name) => parameterRow({ name, type: "text", description: "", required: true }));
  els.toolParameters.append(...rows);
  rows[0].querySelector(".param-description").focus();
}

// The tool as it stands in its screen, as the API takes it.
function toolFields() {
  return {
    name: toolWord(els.toolName.value),
    description: els.toolDescription.value.trim(),
    method: els.toolMethod.value,
    url: els.toolUrl.value.trim(),
    parameters: filledRows(els.toolParameters).map((row) => ({
      name: toolWord(row.querySelector(".param-name").value),
      type: row.querySelector(".param-type").value,
      description: row.querySelector(".param-description").value.trim(),
      required: row.querySelector(".param-required input").checked,
    })),
    headers: filledRows(els.toolHeaders).map((row) => ({
      name: row.querySelector(".header-name").value.trim(),
      value: row.querySelector(".header-value").value,
    })),
    enabled: els.toolEnabled.checked,
  };
}

// What saving came to: whether the model can use the tool now, and if not, why.
function savedToolText(tool) {
  if (!tool.enabled) return `Saved: ${tool.name}. It is off, so the model does not get it.`;
  if (state.toolsOn === false) {
    return `Saved: ${tool.name}. “Use tools” is off, so the model does not get it yet.`;
  }
  return `Saved: ${tool.name}. The model can use it from the next reply.`;
}

// -- Try it: the request made now, by the server, with arguments typed here --

function renderTryArguments() {
  const { edit } = toolEditor;
  if (!edit) return;
  const values = edit.tryValues;
  const parameters = toolFields().parameters.filter((p) => p.name);
  // Only when they are others: a field being typed in keeps the focus.
  const shown = JSON.stringify(parameters.map((p) => [p.name, p.type, p.required]));
  if (shown === edit.tryShown) return;
  edit.tryShown = shown;
  els.toolTryArguments.replaceChildren(
    ...parameters.map((p) => {
      const label = el("label", "tool-try-field");
      label.append(el("span", null, p.required ? p.name : `${p.name} (optional)`));
      let input;
      if (p.type === "boolean") {
        input = el("select");
        for (const [value, text] of [["", "—"], ["yes", "Yes"], ["no", "No"]]) {
          const option = el("option", null, text);
          option.value = value;
          input.append(option);
        }
      } else {
        input = el("input");
        input.type = "text";
        input.autocomplete = "off";
        input.enterKeyHint = "go";
        if (p.type === "number") input.inputMode = "decimal";
      }
      input.value = values[p.name] ?? "";
      input.addEventListener("input", () => {
        values[p.name] = input.value;
      });
      label.append(input);
      return label;
    }),
  );
}

function tryArguments() {
  const values = toolEditor.edit.tryValues;
  const found = {};
  for (const p of toolFields().parameters) {
    const value = (values[p.name] ?? "").trim();
    if (!p.name || value === "") continue;
    if (p.type === "number") found[p.name] = Number.isFinite(Number(value)) ? Number(value) : value;
    else if (p.type === "boolean") found[p.name] = value === "yes";
    else found[p.name] = value;
  }
  return found;
}

async function tryTool() {
  const { edit } = toolEditor;
  if (!edit) return;
  const request = ++state.toolTryRequest;
  // The name is not needed to try it; the rest of the request is.
  const wrong = [...toolProblems().keys()].filter((input) => input !== els.toolName);
  if (wrong.length) {
    for (const input of wrong) edit.checked.add(input);
    toolEditor.refresh();
    els.tryTool.disabled = false;
    els.toolTryResult.replaceChildren(
      el("p", "tool-try-state error", "Not tried: the request needs a change first."),
    );
    wrong[0].focus();
    return;
  }
  els.tryTool.disabled = true;
  els.toolTryResult.replaceChildren(el("p", "tool-try-state", "Asking…"));
  let shown;
  try {
    const answer = await api("POST", "/api/tools/try", {
      tool: toolFields(),
      id: edit.id,
      arguments: tryArguments(),
    });
    shown = tryResultNodes(answer);
  } catch (err) {
    shown = [el("p", "tool-try-state error", `Could not try it: ${err.message}`)];
  }
  if (request !== state.toolTryRequest) return;
  els.tryTool.disabled = false;
  els.toolTryResult.replaceChildren(...shown);
  // Not left under Save.
  els.toolTryResult.scrollIntoView({ block: "nearest" });
}

function tryResultNodes(answer) {
  const line = el("p", `tool-try-state ${answer.outcome === "ok" ? "ok" : "error"}`);
  line.textContent = toolOutcomeText(answer);
  const nodes = [line];
  if (answer.url) nodes.push(el("p", "tool-try-url", `${answer.method} ${answer.url}`));
  nodes.push(el("p", "tool-try-label", "What the model gets"));
  nodes.push(el("pre", "tool-text", readableResult(answer.result)));
  if (answer.cut) {
    nodes.push(el("small", "tool-try-cut", "Cut short, as the model gets it: a long answer is cut to its first 4000 characters."));
  }
  return nodes;
}

// JSON comes to the model on one line; here it is indented, to be read. Anything else
// (JSON cut short, or with a number the page cannot hold exactly) is shown as it is.
function readableResult(text) {
  if (!/^[[{]/.test(text)) return text;
  try {
    const value = JSON.parse(text);
    return JSON.stringify(value) === text ? JSON.stringify(value, null, 2) : text;
  } catch {
    return text;
  }
}

// "Answered · HTTP 200 · 0.21 s"
function toolOutcomeText(info) {
  const parts = [TOOL_OUTCOMES[info.outcome] ?? info.outcome];
  if (info.status) parts.push(`HTTP ${info.status}`);
  if (info.ms) parts.push(`${(info.ms / 1000).toFixed(info.ms < 10000 ? 2 : 1)} s`);
  return parts.join(" · ");
}

// A small dialog asking yes or no, over whatever is open: resolves true for yes.
function confirmAction({ title, text, ok, cancel }) {
  const dialog = els.confirmDialog;
  if (dialog.open) return Promise.resolve(false);
  els.confirmHeading.textContent = title;
  els.confirmText.textContent = text;
  els.confirmOk.textContent = ok;
  els.confirmCancel.textContent = cancel;
  dialog.returnValue = "";
  dialog.showModal();
  els.confirmCancel.focus();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "ok"), { once: true });
  });
}

// -- a tool call in the transcript: one small item between the bot's words; what it
// was asked and what it answered in a dialog --

const TOOL_SIGN =
  '<svg viewBox="0 0 24 24" width="20" height="20"><path d="M19.85 7.33A4.5 4.5 0 0 1 13.86 12.69L6.52 20.02a1.8 1.8 0 0 1-2.54-2.54L11.31 10.14A4.5 4.5 0 0 1 16.66 4.15L16.77 7.23z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>';

// `info`: the call ({ name, arguments }) and, once it has answered, how ({ outcome,
// status, ms }); `result`: what the model got.
function toolNode(info, result = null) {
  const item = el("li", "message assistant tool");
  const button = el("button", "tool-item");
  button.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  const sign = el("span", "tool-sign");
  sign.setAttribute("aria-hidden", "true");
  sign.innerHTML = TOOL_SIGN;
  const words = el("span", "tool-words");
  words.append(el("span", "tool-label", info.name), el("span", "tool-state"));
  button.append(sign, words);
  button.addEventListener("click", () => openToolDialog(item));
  item.append(button);
  setToolState(item, info, result);
  return item;
}

function setToolState(item, info, result = null) {
  item.toolInfo = info;
  item.toolResult = result;
  const running = info.outcome === undefined;
  const text = running ? "Asking…" : (TOOL_OUTCOMES[info.outcome] ?? info.outcome);
  item.classList.toggle("running", running);
  item.classList.toggle("failed", !running && info.outcome !== "ok");
  item.querySelector(".tool-state").textContent = text;
  item.querySelector(".tool-item").setAttribute("aria-label", `Tool ${info.name}: ${text}`);
}

function openToolDialog(item) {
  const info = item.toolInfo;
  els.toolDialogHeading.textContent = `Tool: ${info.name}`;
  els.toolDialogState.textContent =
    info.outcome === undefined ? "Waiting for its answer…" : toolOutcomeText(info);
  const args = info.arguments ?? {};
  els.toolDialogArguments.textContent = Object.keys(args).length
    ? JSON.stringify(args, null, 2)
    : "Nothing";
  els.toolDialogResult.textContent = item.toolResult ?? "Nothing yet.";
  els.toolDialog.showModal();
  els.toolDialog.querySelector(".tool-dialog-body").scrollTop = 0;
}

// The server says a tool of the reply under way is running, or has answered (or was
// not run): the item goes where the reply is, and the status says which one it waits
// for.
function onToolMessage(data) {
  const reply = botReply();
  if (data.state === "running") {
    const item = toolNode({ name: data.name, arguments: data.arguments });
    splitReply(reply, item);
    state.toolRunning = data.name;
    if (!state.botSpeaking && state.callState === "speaking") setCallState("thinking");
    else renderStatus();
    return;
  }
  let item = reply.tools.findLast((t) => t.toolInfo.outcome === undefined);
  if (!item) {
    item = toolNode({ name: data.name, arguments: data.arguments });
    splitReply(reply, item);
  }
  setToolState(
    item,
    {
      name: data.name,
      arguments: data.arguments,
      outcome: data.outcome,
      status: data.status,
      ms: data.ms,
    },
    data.result ?? "",
  );
  state.toolRunning = null;
  renderStatus();
}

// -- upstream health --

// Check the upstreams and the server's call; reschedules itself while idle.
async function refreshHealth() {
  clearTimeout(state.healthTimer);
  const before = state.health;
  try {
    state.health = await api("GET", "/api/health");
  } catch {
    state.health = { status: "down" };
  }
  const h = state.health;
  // An upstream that came back: reload what it lists.
  if (before && h.upstreams) {
    const back = Object.entries(h.ollama_servers ?? {}).some(
      ([name, up]) => up && !before.ollama_servers?.[name],
    );
    if (back) loadModels();
  }
  renderAvailability();
  // Whether the server has tools at all decides what their section shows.
  if (before?.tools !== h.tools) renderTools();
  if (state.session) {
    renderSttEngine(state.session);
    renderNoiseFilter(state.session);
    // The voice servers are named by the health check: the first one shows them.
    const named = (health) => Object.keys(health?.chatterbox_servers ?? {}).join(",");
    if (named(before) !== named(h)) renderSettings();
  }
  if (h.call && !inCall()) loadSessions().catch(() => {});
  // The session of the call that ended here, while the server still ends the call
  // or names the session; once it is done, its name (if it got one) is shown.
  const waiting = state.awaitingName;
  const busy = waiting !== null && [h.call, h.naming].some((s) => s?.session_id === waiting);
  if (inCall() || (waiting !== null && !busy)) state.awaitingName = null;
  if (waiting !== null && !busy && !inCall()) showName(waiting).catch(() => {});
  const down = h.status !== "ok" || !sessionServerUp(h);
  let pause = down ? HEALTH_POLL_DOWN_MS : HEALTH_POLL_MS;
  if (h.call && !inCall()) pause = Math.min(pause, HEALTH_POLL_ELSEWHERE_MS);
  if (state.awaitingName !== null) pause = NAMING_POLL_MS;
  state.healthTimer = setTimeout(refreshHealth, pause);
}

// Whether the Ollama server of the session shown answers (before a session is
// loaded: any of them).
function sessionServerUp(h) {
  const server = state.session ? sessionServer(state.session) : null;
  return h.ollama_servers?.[server] ?? h.upstreams?.ollama;
}

function renderAvailability() {
  const h = state.health;
  const mic = micUnavailable();
  let reason = null;
  if (!h) {
    reason = null;
  } else if (h.status !== "ok") {
    reason = "The voicedm server is not reachable.";
  } else if (!sessionServerUp(h)) {
    const server = manyServers() && state.session ? ` at ${sessionServer(state.session)}` : "";
    reason = `The language model server (Ollama)${server} is not reachable, so a call cannot start. Checking again every few seconds.`;
  }
  if (!inCall()) {
    els.call.disabled = Boolean(reason || mic || !state.session);
    els.call.title = reason ?? mic ?? "";
  }
  setNotice("ollama", "error", inCall() ? null : reason);
  const elsewhere = h?.call && !inCall() ? h.call.session_id : null;
  setNotice(
    "busy",
    "info",
    elsewhere !== null
      ? `A call is running on “${sessionTitle(elsewhere)}” in another tab or on another device.`
      : null,
  );
  if (mic) setNotice("mic", "error", mic);
}

async function loadModels() {
  // A slower, older answer must not replace a newer one.
  const request = ++state.modelsRequest;
  state.modelsLoading = true;
  renderModelStatus();
  try {
    const models = await api("GET", "/api/models");
    if (request !== state.modelsRequest) return;
    state.models = models;
    state.modelsError = null;
    const answered = state.models.filter((entry) => !entry.error);
    if (!answered.length) {
      // No server could be asked: say why (each one names its server when several).
      const why = state.models.map((entry) => entry.error).join(" ");
      setNotice("models", "warn", `Cannot list the models: ${why}`);
    } else {
      const none = answered.every((entry) => !entry.models.length);
      setNotice(
        "models",
        "error",
        none ? "Ollama has no models installed. Pull one with “ollama pull”." : null,
      );
    }
  } catch (err) {
    if (request !== state.modelsRequest) return;
    state.models = [];
    state.modelsError = err.message;
    setNotice("models", "warn", `Cannot list the models: ${err.message}`);
  }
  state.modelsLoading = false;
  renderModelStatus();
  if (state.session) renderSettings();
}

// The voices of the session's Chatterbox server, and only of that one. Shown in
// Settings, not among the page's notices: nothing asks again once Settings is closed,
// so a notice would stay after the voice server is back.
async function loadVoices() {
  const server = state.session ? sessionVoiceServer(state.session) : null;
  const many = manyVoiceServers();
  const query = server && many ? `?server=${encodeURIComponent(server)}` : "";
  // A slower answer for a server picked before must not replace a newer one.
  const request = ++state.voicesRequest;
  state.voicesLoading = true;
  if (state.session) renderVoiceNote(state.session);
  let voices = null;
  let error = null;
  try {
    voices = await api("GET", `/api/voices${query}`);
    if (!voices.length) error = `${many ? voiceServerLabel(server) : "Chatterbox"} lists no voices.`;
    state.voiceServersDown.delete(server);
  } catch (err) {
    // Not known, so none is marked as gone. Each message names its server when
    // there are several.
    error = `Cannot list the voices: ${err.message}`;
    if (server && err.status === 502) state.voiceServersDown.add(server);
  }
  if (request !== state.voicesRequest) return;
  state.voicesLoading = false;
  state.voices = voices;
  state.voicesServer = server;
  state.voicesError = error;
  if (state.session) renderSettings();
}

// -- drawer (phone width) --

function openDrawer() {
  els.sidebar.classList.add("open");
  els.scrim.hidden = false;
  els.menu.setAttribute("aria-expanded", "true");
}

function closeDrawer() {
  els.sidebar.classList.remove("open");
  els.scrim.hidden = true;
  els.menu.setAttribute("aria-expanded", "false");
}

// -- wiring --

els.call.addEventListener("click", () => (inCall() ? hangUp() : pressCall()));
els.title.addEventListener("click", startRename);
els.titleInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === "Escape") {
    event.preventDefault();
    finishRename(event.key === "Enter");
  }
});
els.titleInput.addEventListener("blur", () => finishRename(true));
els.mute.addEventListener("click", () => {
  state.muted = !state.muted;
  applyMute();
});
headset.on = storedHeadsetMute();
els.headsetMute.checked = headset.on;
els.headsetMute.addEventListener("change", () => setHeadsetMute(els.headsetMute.checked));
autoGain.on = storedAutoGain();
els.autoGain.checked = autoGain.on;
els.autoGain.addEventListener("change", () => setAutoGain(els.autoGain.checked));
els.newSession.addEventListener("click", newSession);
els.menu.addEventListener("click", openDrawer);
els.scrim.addEventListener("click", closeDrawer);

els.changeModel.addEventListener("click", openModels);
els.closeModels.addEventListener("click", () => els.modelDialog.close());
els.modelDialog.addEventListener("close", () => {
  if (els.settings.open) els.changeModel.focus();
});
els.modelServer.addEventListener("change", () => {
  state.modelFilter = els.modelServer.value;
  renderModelScreen({ reveal: true });
});
els.modelList.addEventListener("keydown", modelListKey);
els.modelList.addEventListener("click", (event) => {
  const option = event.target.closest('[role="option"]');
  if (option) pickModel(option);
});
els.modelList.addEventListener("focusin", (event) => {
  if (event.target.matches('[role="option"]')) activateOption(event.target);
});
// A press on the backdrop closes it, as for the settings.
let modelsPressedOutside = false;
els.modelDialog.addEventListener("pointerdown", (event) => {
  modelsPressedOutside = event.target === els.modelDialog;
});
els.modelDialog.addEventListener("click", (event) => {
  if (modelsPressedOutside && event.target === els.modelDialog) els.modelDialog.close();
  modelsPressedOutside = false;
});
els.voice.addEventListener("change", () => patchSession({ voice: els.voice.value }));
els.voiceServer.addEventListener("change", () => chooseVoiceServer(els.voiceServer.value));
els.contextSize.addEventListener("change", () =>
  patchSession({ context_size: Number(els.contextSize.value) }),
);
els.keepAlive.addEventListener("change", () =>
  patchSession({ keep_alive: Number(els.keepAlive.value) }),
);
els.vadStop.addEventListener("change", () =>
  patchSession({ vad_stop_ms: Number(els.vadStop.value) }),
);
els.sttEngine.addEventListener("change", () => patchSession({ stt_engine: els.sttEngine.value }));
els.vadLevel.addEventListener("change", () => patchSession({ vad_level: els.vadLevel.value }));
els.noiseFilter.addEventListener("change", () =>
  patchSession({ noise_filter: els.noiseFilter.checked }),
);
els.silenceTimeout.addEventListener("change", () =>
  patchSession({ silence_timeout: Number(els.silenceTimeout.value) }),
);
els.reasoning.addEventListener("change", () => patchSession({ reasoning: els.reasoning.value }));
els.unloadModels.addEventListener("click", unloadModels);
els.nameSessions.addEventListener("change", () => setNameSessions(els.nameSessions.checked));
els.compactNow.addEventListener("click", compactNow);
els.compaction.addEventListener("change", () => patchSession({ compaction: els.compaction.value }));
els.compactionKeep.addEventListener("change", () =>
  patchSession({ compaction_keep: Number(els.compactionKeep.value) }),
);
els.refreshMemory.addEventListener("click", refreshMemory);
els.expressions.addEventListener("change", () =>
  patchSession({ expressions: els.expressions.checked }),
);
els.soundTags.addEventListener("change", () => patchSession({ sound_tags: els.soundTags.checked }));
els.prompt.addEventListener("input", () => {
  if (state.session) state.promptDraft = { sessionId: state.session.id, text: els.prompt.value };
  renderSavedPrompts();
});
els.savedPrompt.addEventListener("change", pickPrompt);
els.updatePrompt.addEventListener("click", updateChosenPrompt);
els.saveNewPrompt.addEventListener("click", () => startNaming("new"));
els.renamePrompt.addEventListener("click", () => startNaming("rename"));
els.deletePrompt.addEventListener("click", deleteChosenPrompt);
els.nameForm.addEventListener("submit", submitName);
els.cancelName.addEventListener("click", stopNaming);
els.prompt.addEventListener("blur", savePrompt);
els.prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) savePrompt();
});

els.openSettings.addEventListener("click", openSettings);
els.closeSettings.addEventListener("click", closeSettings);
els.settings.addEventListener("close", savePrompt);
els.settings.addEventListener("close", soundTagText.save);
els.settings.addEventListener("close", silenceText.save);
els.settings.addEventListener("close", savePhotoTexts);
els.settings.addEventListener("close", compactionText.save);
els.settings.addEventListener("close", watchMemory);
els.settings.addEventListener("close", settingsClosed);
phoneLayout.addEventListener("change", changeSettingsLayout);
els.settingsTabs.addEventListener("click", (event) => {
  const row = event.target.closest(".settings-tab");
  if (row) pickSection(row.dataset.section);
});
els.settingsBack.addEventListener("click", backToSections);
// On a wider screen Up and Down go to the section before and after (round the ends),
// Home and End to the first and last.
els.settingsTabs.addEventListener("keydown", (event) => {
  if (onPhone()) return;
  const at = sectionRows.indexOf(event.target);
  const count = sectionRows.length;
  const to = { ArrowUp: at - 1 + count, ArrowDown: at + 1, Home: 0, End: count - 1 }[event.key];
  if (at < 0 || to === undefined) return;
  event.preventDefault();
  pickSection(sectionRows[to % count].dataset.section);
});
// Escape in the name field closes the field, not the panel; in a section on a phone it
// goes back to the list; otherwise it closes the panel, asking first when a tool or a
// group has changes not saved. A browser stops letting a page keep its dialog open after a few of
// these in a row with no press or key in between (the event is then not cancelable), and
// Settings closes; `settingsClosed` asks then.
els.settings.addEventListener("cancel", (event) => {
  if (!event.cancelable) return;
  if (state.naming !== null && sectionInSight("prompt")) {
    event.preventDefault();
    stopNaming();
  } else if (editorShown() && sectionInSight(state.settingsSection)) {
    event.preventDefault();
    editorShown().leave();
  } else if (onPhone() && !state.settingsList) {
    event.preventDefault();
    backToSections();
  } else if (editorChanged()) {
    event.preventDefault();
    closeSettings();
  }
});
// A tap on the backdrop lands on the dialog itself (its content fills it); a press
// that starts inside, such as selecting text, and ends outside does not count.
let pressedOutside = false;
els.settings.addEventListener("pointerdown", (event) => {
  pressedOutside = event.target === els.settings;
  state.pressing = true;
});
// After the click that follows the release, if there is one.
for (const type of ["pointerup", "pointercancel"]) {
  window.addEventListener(type, () => {
    if (!state.pressing) return;
    setTimeout(() => {
      state.pressing = false;
      renderSettingsNote();
      renderContextUsage();
      renderMemory();
      for (const editor of editors) editor.showProblems();
    });
  });
}
els.settings.addEventListener("click", (event) => {
  if (pressedOutside && event.target === els.settings) closeSettings();
  pressedOutside = false;
});

els.toolsOn.addEventListener("change", () => setToolsOn(els.toolsOn.checked));
els.tryTool.addEventListener("click", tryTool);
els.addParameter.addEventListener("click", () => {
  const row = parameterRow();
  els.toolParameters.append(row);
  row.querySelector(".param-name").focus();
});
els.addHeader.addEventListener("click", () => {
  const row = headerRow();
  els.toolHeaders.append(row);
  row.querySelector(".header-name").focus();
});
// A name is made one the model can use as its field is left.
els.toolEditor.addEventListener("change", (event) => {
  const field = event.target;
  if (!field.matches("#tool-name, .param-name")) return;
  field.value = toolWord(field.value);
  toolEditor.refresh();
});
// Leaving the page with changes not saved on such a screen asks first.
window.addEventListener("beforeunload", (event) => {
  if (editorChanged()) event.preventDefault();
});
els.randomOn.addEventListener("change", () => setRandomOn(els.randomOn.checked));
els.randomPlacement.addEventListener("change", () =>
  setRandomPlacement(els.randomPlacement.value),
);
els.addMessage.addEventListener("click", () => {
  const row = groupMessageRow();
  els.groupMessages.append(row);
  row.querySelector(".group-message").focus();
});
els.closeTool.addEventListener("click", () => els.toolDialog.close());
let toolPressedOutside = false;
els.toolDialog.addEventListener("pointerdown", (event) => {
  toolPressedOutside = event.target === els.toolDialog;
});
els.toolDialog.addEventListener("click", (event) => {
  if (toolPressedOutside && event.target === els.toolDialog) els.toolDialog.close();
  toolPressedOutside = false;
});

els.openMessage.addEventListener("click", openMessage);
els.closePhoto.addEventListener("click", () => els.photoDialog.close());
// A press on the backdrop lands on the dialog itself; one that starts inside (on the
// text, selecting it) does not count.
let photoPressedOutside = false;
els.photoDialog.addEventListener("pointerdown", (event) => {
  photoPressedOutside = event.target === els.photoDialog;
});
els.photoDialog.addEventListener("click", (event) => {
  if (photoPressedOutside && event.target === els.photoDialog) els.photoDialog.close();
  photoPressedOutside = false;
});
els.sendPhoto.addEventListener("click", pickPhoto);
els.takePhoto.addEventListener("click", takePhoto);
els.zoomLevel.addEventListener("input", () => setZoom(Number(els.zoomLevel.value)));
els.zoomOut.addEventListener("click", () => stepZoom(-1));
els.zoomIn.addEventListener("click", () => stepZoom(1));
els.cameraView.addEventListener("pointerdown", pinchDown);
els.cameraView.addEventListener("pointermove", pinchMove);
for (const type of ["pointerup", "pointercancel", "pointerleave"]) {
  els.cameraView.addEventListener(type, pinchUp);
}
els.cameraVideo.addEventListener("loadedmetadata", () => {
  if (state.camera) fitDigitalZoom(state.camera, els.cameraVideo);
  renderCamera();
  continuousTick(); // a photo that came due while the camera was off
});
// A phone turned sideways gives frames of another shape.
els.cameraVideo.addEventListener("resize", () => {
  if (state.camera) fitDigitalZoom(state.camera, els.cameraVideo);
});
els.switchCamera.addEventListener("click", switchCamera);
els.continuousPhotos.addEventListener("change", () => setContinuous(els.continuousPhotos.checked));
// A dialog over the camera view closed: a photo waiting for it can be taken.
document.addEventListener("close", () => continuousTick(), true);
els.closeCamera.addEventListener("click", closeCamera);
els.cameraDialog.addEventListener("close", closeCamera);
document.addEventListener("visibilitychange", cameraVisibility);
window.addEventListener("pagehide", closeCamera);
els.photoModel.addEventListener("change", choosePhotoModel);
els.photoKeepAlive.addEventListener("change", choosePhotoKeepAlive);
els.photoReasoning.addEventListener("change", choosePhotoReasoning);
els.cancelTakeOver.addEventListener("click", () => els.takeOverDialog.close());
// A press on the backdrop closes it, as for the settings.
let takeOverPressedOutside = false;
els.takeOverDialog.addEventListener("pointerdown", (event) => {
  takeOverPressedOutside = event.target === els.takeOverDialog;
});
els.takeOverDialog.addEventListener("click", (event) => {
  if (takeOverPressedOutside && event.target === els.takeOverDialog) els.takeOverDialog.close();
  takeOverPressedOutside = false;
});
els.closeMessage.addEventListener("click", () => els.messageDialog.close());
els.messageForm.addEventListener("submit", sendMessage);
els.messageText.addEventListener("input", renderMessageControls);
// Enter sends; Shift+Enter starts a new line (and Enter while composing a character
// in an input method finishes it).
els.messageText.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  els.messageForm.requestSubmit();
});
// A press on the backdrop closes it, as for the settings.
let messagePressedOutside = false;
els.messageDialog.addEventListener("pointerdown", (event) => {
  messagePressedOutside = event.target === els.messageDialog;
});
els.messageDialog.addEventListener("click", (event) => {
  if (messagePressedOutside && event.target === els.messageDialog) els.messageDialog.close();
  messagePressedOutside = false;
});
window.visualViewport?.addEventListener("resize", followKeyboard);
window.visualViewport?.addEventListener("scroll", followKeyboard);

window.addEventListener("hashchange", () => {
  const id = Number(location.hash.slice(1));
  if (id && id !== state.session?.id && !inCall()) {
    whileLoading(openSession(id)).catch(showLoadError);
  }
});

// What the page needs to start: what its session is shown with, then the sessions and
// one of them. Until then it says that it is loading, first from index.html.
async function init() {
  renderAvailability();
  const slow = setTimeout(() => {
    if (state.session) return;
    state.start = "slow";
    renderTranscript();
  }, START_SLOW_MS);
  try {
    await Promise.all([loadModels(), loadPrompts(), refreshHealth(), loadPhotoSettings()]);
    await openSession(Number(location.hash.slice(1)));
    renderAvailability();
  } catch (err) {
    setCallState("error", "Cannot load sessions");
    setNotice("sessions", "error", `Cannot load sessions: ${err.message}`);
    if (state.session) return;
    state.start = "failed";
    renderSessions();
    renderTranscript();
  } finally {
    clearTimeout(slow);
  }
}

// "Try again" after a start that failed: all of it once more.
async function retryStart() {
  state.start = "loading";
  setNotice("sessions");
  setCallState("loading");
  renderSessions();
  renderTranscript();
  await init();
  // The button pressed is gone; if it failed again, the focus goes to the new one.
  if (!state.session) els.transcript.querySelector("button")?.focus();
}

// Safari zooms on a pinch even with zooming limited in the viewport and by
// touch-action; its own gesture events are the way to stop that.
for (const type of ["gesturestart", "gesturechange"]) {
  document.addEventListener(type, (event) => event.preventDefault(), { passive: false });
}

// Keep the screen on while the page is visible, call or not. Browsers drop the
// lock when the page is hidden, so it is taken again when the page shows. A
// refused request (power saving, or a browser that wants a tap first) is tried
// once more on the next tap or key press, then not until the page shows again.
const wakeLock = { sentinel: null, pending: false, retryOnInput: false, noted: false };

async function keepScreenOn(fromInput = false) {
  if (fromInput && !wakeLock.retryOnInput) return;
  if (!navigator.wakeLock || document.visibilityState !== "visible") return;
  if (wakeLock.sentinel || wakeLock.pending) return;
  wakeLock.pending = true;
  try {
    const sentinel = await navigator.wakeLock.request("screen");
    wakeLock.sentinel = sentinel;
    wakeLock.retryOnInput = false;
    sentinel.addEventListener("release", () => {
      if (wakeLock.sentinel !== sentinel) return;
      wakeLock.sentinel = null;
      // Taken away while still shown (for example the battery ran low).
      wakeLock.retryOnInput = document.visibilityState === "visible";
    });
  } catch (err) {
    wakeLock.retryOnInput = !fromInput;
    if (!wakeLock.noted) console.debug("voicedm: screen may turn off:", err.message);
    wakeLock.noted = true;
  } finally {
    wakeLock.pending = false;
  }
}

for (const type of ["pointerup", "keydown"]) {
  document.addEventListener(type, () => keepScreenOn(true), { capture: true, passive: true });
}
document.addEventListener("visibilitychange", () => keepScreenOn());
window.addEventListener("pageshow", (event) => event.persisted && keepScreenOn());
window.addEventListener("pagehide", () => {
  const sentinel = wakeLock.sentinel;
  wakeLock.sentinel = null;
  sentinel?.release().catch(() => {});
});
keepScreenOn();

// Check the upstreams again when the page comes back into view.
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && !inCall()) refreshHealth();
});
window.addEventListener("focus", () => {
  if (!inCall()) refreshHealth();
});

init();
