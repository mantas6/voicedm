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
  settings: $("settings"),
  openSettings: $("open-settings"),
  closeSettings: $("close-settings"),
  settingsSummary: $("settings-summary"),
  settingsTabs: $("settings-tabs"),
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
  keepAlive: $("keep-alive"),
  vadStop: $("vad-stop"),
  sttEngine: $("stt-engine"),
  sttHint: $("stt-engine-hint"),
  silenceTimeout: $("silence-timeout"),
  unloadModels: $("unload-models"),
  unloadNote: $("unload-note"),
  memory: $("memory"),
  refreshMemory: $("refresh-memory"),
  voice: $("voice"),
  voiceNote: $("voice-note"),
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
  callCost: $("call-cost"),
  modelCloud: $("model-cloud"),
  modelKey: $("model-key"),
  keepAliveField: $("keep-alive-field"),
  contextHint: $("context-hint"),
  reasoningHint: $("reasoning-hint"),
  fastProviderField: $("fast-provider-field"),
  fastProvider: $("fast-provider"),
  modelBody: document.querySelector("#model-dialog .model-body"),
  modelOrNote: $("model-or-note"),
  editSaved: $("edit-saved"),
  savedEdit: $("saved-edit"),
  savedEditList: $("saved-edit-list"),
  openKeyFromModels: $("open-key-from-models"),
  openCatalogue: $("open-catalogue"),
  catalogueDialog: $("catalogue-dialog"),
  closeCatalogue: $("close-catalogue"),
  catalogueKeyText: $("catalogue-key-text"),
  openKeyFromCatalogue: $("open-key-from-catalogue"),
  catalogueSearch: $("catalogue-search"),
  catalogueFilters: $("catalogue-filters"),
  catalogueFiltersSummary: $("catalogue-filters-summary"),
  filterFree: $("filter-free"),
  filterReasons: $("filter-reasons"),
  filterOff: $("filter-off"),
  filterSaved: $("filter-saved"),
  filterPrice: $("filter-price"),
  filterContext: $("filter-context"),
  catalogueSort: $("catalogue-sort"),
  catalogueCount: $("catalogue-count"),
  refreshCatalogue: $("refresh-catalogue"),
  catalogueBody: $("catalogue-body"),
  catalogueProblem: $("catalogue-problem"),
  catalogueProblemText: $("catalogue-problem-text"),
  catalogueProblemAction: $("catalogue-problem-action"),
  catalogueList: $("catalogue-list"),
  keyDialog: $("key-dialog"),
  closeKey: $("close-key"),
  keyPurpose: $("key-purpose"),
  keyStateTitle: $("key-state-title"),
  keyCheck: $("key-check"),
  keyStoredActions: $("key-stored-actions"),
  checkKey: $("check-key"),
  removeKey: $("remove-key"),
  keyForm: $("key-form"),
  keyLabel: $("key-label"),
  keyInput: $("key-input"),
  storeKey: $("store-key"),
  keyNote: $("key-note"),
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
// focus); more often while the language model server is down.
const HEALTH_POLL_MS = 30000;
const HEALTH_POLL_DOWN_MS = 10000;

const state = {
  session: null, // current session, with messages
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
  // The voices Chatterbox offers; null until Settings is first opened. They are not
  // asked for before: a voice server stopped while it is not needed would be started
  // again just by opening the page.
  voices: null,
  voicesError: null, // why the voices could not be listed, shown under the voice
  pc: null,
  mic: null,
  muted: false,
  callState: "idle",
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
  rereading: false, // the reply being waited for is slow because of a fold
  rereadNext: false, // the next reply asked for will be
  health: null, // last /api/health answer
  healthTimer: null,
  notices: new Map(), // key -> { kind, text }
  // What became of the last settings change, shown in the panel: { text, error }.
  settingsNote: null,
  // System prompt text typed but not stored yet: { sessionId, text }. It is kept in
  // the field even when the session is shown again, so a failed save loses nothing.
  promptDraft: null,
  promptSaving: null, // the prompt changes being sent to the server, as JSON
  prompts: [], // the saved prompts, by name: [{ id, name, text, ... }]
  promptsLoaded: false, // whether `prompts` came from the server
  // The saved prompt the session's text belongs to: { sessionId, id }, id null for
  // none. It starts as the one the session remembers (its prompt_id) and stays
  // selected while the text is edited, so the edits can be saved over it.
  promptChoice: null,
  promptBusy: false, // a change to the saved prompts is being sent
  unloading: false, // an "Unload all models" request is on its way
  // The last answer of /api/memory, or { error } if it could not be had; the number
  // of the latest request, so an older answer that comes late is dropped; and the
  // timer that asks again while the Memory tab of Settings is shown.
  memory: null,
  memoryRequest: 0,
  memoryTimer: null,
  naming: null, // "new" or "rename" while the name field is shown
  // A press (mouse button or finger) in the settings panel is held. The note at the
  // top of the panel waits for it to end: showing it moves everything below down,
  // and a button that moves away between press and release gets no click. Leaving
  // the prompt field for one of its buttons saves the prompt, and shows "Saved.".
  pressing: false,
  sending: false, // a typed message is on its way to the server
  // -- OpenRouter --
  // The saved OpenRouter models, key or not (/api/openrouter/saved; the database
  // alone, nothing is asked of OpenRouter): as /api/models lists them once a key is
  // stored.
  saved: [],
  savedEditing: false, // the model screen lists the saved models with Remove buttons
  // What the server says of the key: { set, hint, check } (check only after a person
  // opened the key's dialog or pressed Check again); null until first asked.
  key: null,
  keyChecking: false,
  keyBusy: false, // storing or removing it
  // A model "Use now" was pressed for while no key was stored: it is used once one is.
  keyPurpose: null,
  // OpenRouter's catalogue as /api/openrouter/catalogue gave it: { models,
  // fetched_at, stale, error }; null until the catalogue view first loads it.
  catalogue: null,
  catalogueLoading: false,
  catalogueError: null, // why it could not be had at all
  catalogueRequest: 0,
  catalogueRows: new Map(), // model id -> its row, made once per catalogue read
  catalogueBusy: new Set(), // ids whose save or unsave is on its way
  catalogueNote: null, // { text, error } after an action in the catalogue
  // What the current call has cost on OpenRouter: { cost, replies }; null while no
  // reply of it reported a cost (Ollama replies never do).
  callCost: null,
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

// -- OpenRouter: amounts, sizes and reasoning as the page writes them --

// The LLM server OpenRouter is, by the fixed name the API gives it. What is shown
// for a server is decided by its `kind` and `can` (see `serverKind`); the name is
// needed only for a session whose model is on OpenRouter while no key is stored,
// when /api/models does not list it.
const OPENROUTER = "openrouter";

// The names of the Reasoning setting's values (config.REASONING_LABELS).
const REASONING_LABELS = {
  default: "Model default",
  on: "On",
  off: "Off",
  max: "Max",
  xhigh: "Extra high",
  high: "High",
  medium: "Medium",
  low: "Low",
  minimal: "Minimal",
};

// US dollars, with enough digits that a small amount is not "$0.00": two decimals
// from a dollar up, four from a cent, else two significant digits ($0.0000052).
function money(amount) {
  if (amount === 0) return "$0";
  const size = Math.abs(amount);
  let text;
  if (size >= 1) text = amount.toFixed(2);
  else if (size >= 0.01) text = amount.toFixed(4).replace(/(\.\d\d\d*?)0+$/, "$1");
  else {
    const decimals = Math.min(12, Math.ceil(-Math.log10(size)) + 1);
    text = amount.toFixed(decimals).replace(/0+$/, "");
  }
  return `$${text}`;
}

// A price per million tokens: "free", or an amount.
function pricePerMillion(price) {
  if (price === null || price === undefined) return null;
  return price === 0 ? "free" : money(price);
}

// "$0.30 in, $1.20 out per 1M tokens"; "Free"; null when not known.
function priceLabel(model) {
  const input = pricePerMillion(model.prompt_price);
  const output = pricePerMillion(model.completion_price);
  if (input === null || output === null) return null;
  if (model.prompt_price === 0 && model.completion_price === 0) return "Free";
  return `${input} in, ${output} out per 1M tokens`;
}

// Tokens of context as "128k" or "1M": a power of two is counted in 1024s (131072
// is 128k, 1048576 is 1M), any other size in 1000s (128000 is 128k too).
function tokensLabel(tokens) {
  if (!tokens) return null;
  const binary = (tokens & (tokens - 1)) === 0;
  const k = tokens / (binary ? 1024 : 1000);
  if (k < 1000) return `${Number(k.toFixed(1))}k`;
  return `${Number((tokens / (binary ? 1024 ** 2 : 1e6)).toFixed(2))}M`;
}

// A model's reasoning in a few words, from the `reasoning` the server describes it
// with (null: it does not reason): its levels, lowest to highest, "on / off", or
// "always on".
function reasoningBadge(reasoning) {
  if (!reasoning) return null;
  const levels = reasoning.efforts.map((e) => REASONING_LABELS[e] ?? e);
  let text;
  if (levels.length > 1) text = `Reasoning ${levels.at(-1)} to ${levels[0]}`;
  else if (levels.length === 1) text = `Reasoning ${levels[0]}`;
  else text = reasoning.mandatory ? "Reasoning always on" : "Reasoning on / off";
  if (levels.length && reasoning.mandatory) text += ", always on";
  return text;
}

// A date and time from the server (ISO, UTC) in the reader's own time.
function localTime(iso) {
  const when = new Date(iso);
  if (Number.isNaN(when.getTime())) return iso;
  return when.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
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
}

// The status line; while upstreams warm up (which can take tens of seconds on a cold
// start), it says what is still loading and for how long.
function renderStatus() {
  const name = state.callState;
  let text = state.statusText ?? STATUS_TEXT[name] ?? name;
  // Compaction is added to the state, never shown instead of it.
  let note = null;
  if (!state.statusText && ["listening", "thinking", "speaking"].includes(name)) {
    if (state.compacting) note = "(compacting)";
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

// `action`, if given, is a button in the notice: { label, run }.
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
  for (const session of state.sessions) {
    const button = el("button");
    button.type = "button";
    const meta = `${messageCount(session)} · ${relativeTime(session.updated_at)}`;
    button.append(
      el("span", "session-title", session.title || "Untitled session"),
      el("span", "session-meta", session.in_call ? `${meta} · in a call` : meta),
    );
    const current = state.session?.id === session.id;
    button.setAttribute("aria-current", String(current));
    button.disabled = inCall() && !current;
    button.addEventListener("click", () => {
      closeDrawer();
      if (!current) selectSession(session.id).catch(showLoadError);
    });
    const item = el("li");
    item.append(button);
    els.sessions.append(item);
  }
  els.newSession.disabled = inCall();
}

function sessionTitle(id) {
  const session = state.sessions.find((s) => s.id === id);
  return session?.title || "an untitled session";
}

async function loadSessions() {
  state.sessions = await api("GET", "/api/sessions");
  renderSessions();
}

async function selectSession(id) {
  const session = await api("GET", `/api/sessions/${id}`);
  if (state.session?.id !== id && !inCall()) {
    state.callCost = null;
    renderCallCost();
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
    const session = await api("POST", "/api/sessions", body).catch((err) => {
      if (err.status === 404) return api("POST", "/api/sessions");
      throw err;
    });
    await loadSessions();
    await selectSession(session.id);
    closeDrawer();
  } catch (err) {
    setCallState("error", `New session failed: ${err.message}`);
  }
}

// -- settings --

// The LLM servers as /api/models listed them (Ollama servers, then OpenRouter while
// a key is stored).
function servers() {
  return state.models.map((entry) => entry.server);
}

function manyServers() {
  return state.models.length > 1;
}

function modelsOf(server) {
  return state.models.find((entry) => entry.server === server) ?? null;
}

// What kind of LLM server `name` is ("ollama" or "openrouter") and what it can do
// (`can`: "warm_up", "unload", "memory", "loaded_context", "health"), as
// /api/models says. A session's server that is not listed now is OpenRouter without
// a key (see OPENROUTER), or an Ollama server that is gone.
function serverKind(name) {
  return modelsOf(name)?.kind ?? (name === OPENROUTER ? "openrouter" : "ollama");
}

function serverCan(name, capability) {
  const listing = modelsOf(name);
  if (listing) return listing.can.includes(capability);
  return serverKind(name) === "ollama";
}

function isOpenRouter(name) {
  return serverKind(name) === "openrouter";
}

// Whether an OpenRouter key is stored, as last heard (the key's own answer, else
// the health check).
function keyStored() {
  return state.key?.set ?? state.health?.openrouter_key ?? false;
}

// What is known of a model: its server's listing, else (for OpenRouter) the saved
// models, else the catalogue read in the catalogue view; null if nothing is.
function modelInfo(server, name) {
  const listed = modelsOf(server)?.models.find((m) => m.name === name);
  if (listed) return listed;
  if (!isOpenRouter(server)) return null;
  const saved = state.saved.find((m) => m.name === name);
  if (saved) return saved;
  const entry = state.catalogue?.models.find((m) => m.id === name);
  return entry ? { ...entry, name: entry.id, title: entry.name, unsaved: true } : null;
}

// Whether a server's listing has the model called `name`.
function hasModel(listing, name) {
  return listing.models.some((m) => m.name === name);
}

// The server a session's model runs on, as the server works it out: the stored one
// while it is configured, else the first server listing the model, else the first.
function sessionServer(session) {
  const names = servers();
  if (names.includes(session.llm_server)) return session.llm_server;
  // OpenRouter while no key is stored: the session keeps it, the call cannot start.
  if (session.llm_server === OPENROUTER) return OPENROUTER;
  const listing = state.models.find((entry) => hasModel(entry, session.model));
  return listing?.server ?? names[0] ?? session.llm_server ?? null;
}

// A server name ("host:port", "[::1]:11434" or a bare host) split into host and port.
// IPv6 hosts keep their brackets, so a label still reads as an address.
function splitServer(name) {
  const match = /^(\[[^\]]*\]|[^:]*)(?::(.*))?$/.exec(name);
  return match ? { host: match[1], port: match[2] ?? "" } : { host: name, port: "" };
}

// The short name a server is shown under next to its models: its host, as the port
// is the same on most setups and only takes room. Servers on the same host keep
// their port so the labels stay apart. With one server there is nothing to tell
// apart, so there is no label.
function serverLabel(name) {
  if (!manyServers() || !name) return null;
  if (isOpenRouter(name)) return "OpenRouter";
  const host = splitServer(name).host;
  const same = (other) => splitServer(other).host.toLowerCase() === host.toLowerCase();
  return servers().filter(same).length > 1 ? name : host;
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

// -- the model: its row in the Model tab, and the model screen --

// A model's full name, its source ("registry.example/org/") quieter than the rest.
function modelNameNodes(name) {
  const short = shortModel(name);
  const source = name.slice(0, name.length - short.length);
  return source ? [el("span", "model-source", source), short] : [short];
}

// A server as the Model tab names it: its label, or "OpenRouter" alone.
function serverName(name) {
  return serverLabel(name) ?? (isOpenRouter(name) ? "OpenRouter" : name);
}

// What helps to choose a model, in short parts: for an Ollama model "12B", "Q4_K_M",
// "7.3 GB"; for an OpenRouter one its context and price. What the server did not
// say is left out.
function modelFacts(model, server) {
  if (!model) return [];
  if (isOpenRouter(server)) {
    if (model.known === false) return ["details not read yet"];
    const context = tokensLabel(model.context_length);
    return [context ? `${context} context` : null, priceLabel(model)].filter(Boolean);
  }
  const size = model.size ? gigabytes(model.size) : null;
  return [model.parameter_size, model.quantization_level, size].filter(Boolean);
}

// The name a model is listed under: an OpenRouter model's display name ("Vendor:
// Model"), else its name without the registry part.
function listedName(model) {
  return model.title ?? shortModel(model.name);
}

// The model and server the Model tab shows: a model picked in the model screen while
// it is being saved, else the session's.
function shownModel(s) {
  const pick = state.modelPick?.sessionId === s.id ? state.modelPick : null;
  return pick ? { server: pick.server, name: pick.model } : { server: sessionServer(s), name: s.model };
}

// The session's model in the Model tab: its name, its server and details, and
// whether its server still lists it and can be reached.
function renderModels(s) {
  const { server, name } = shownModel(s);
  const listing = modelsOf(server);
  const openrouter = isOpenRouter(server);
  const model = openrouter ? modelInfo(server, name) : (listing?.models.find((m) => m.name === name) ?? null);
  els.modelName.replaceChildren(...modelNameNodes(name));
  const parts = [server ? serverName(server) : null, ...modelFacts(model, server)];
  if (model?.loaded) parts.push("loaded");
  els.modelWhere.replaceChildren(parts.filter(Boolean).join(" · "));
  let problem = null;
  if (openrouter) {
    if (!keyStored()) problem = "No OpenRouter key is stored, so this model cannot answer.";
    else if (model?.offered === false) problem = "OpenRouter no longer lists this model. Pick another.";
  } else if (listing?.error) problem = "Its server cannot be reached right now.";
  else if (listing && !model) {
    problem = `Not available ${manyServers() ? `on ${server}` : "in Ollama"}. Pick another.`;
  }
  if (problem) els.modelWhere.append(el("span", "model-missing", problem));
  els.modelCloud.hidden = !openrouter;
  els.modelKey.textContent = keyStored() ? "OpenRouter key" : "Add an OpenRouter key";
  if (els.modelDialog.open) renderModelScreen();
}

// The model screen: a dialog over Settings listing the models of one server or of all
// of them, as a list box. The session's model is the selected option; arrow keys,
// Home, End and the first letters of a name move through the list, and Enter, Space,
// a click or a tap choose a model, which is saved at once and closes the screen.
function openModels() {
  if (!state.session) return;
  state.modelFilter = manyServers() ? (sessionServer(state.session) ?? "") : "";
  state.savedEditing = false;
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
  loadKey();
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
  const order = (a, b) => listedName(a).localeCompare(listedName(b), undefined, { numeric: true });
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
  option.dataset.label = listedName(model).toLowerCase();
  const check = el("span", "model-check");
  check.setAttribute("aria-hidden", "true");
  check.innerHTML = CHECK_ICON;
  const facts = [withServer ? serverLabel(server) : null, ...modelFacts(model, server)].filter(Boolean);
  const marks = [];
  if (current) marks.push(["current", "current"]);
  if (model.loaded) marks.push(["loaded", "loaded"]);
  // Its server lists it as able to reason, or a call saw it reason all the same.
  if (model.reasoning?.mandatory) marks.push(["reasoning", "always reasons"]);
  else if (model.capabilities?.includes("thinking") || model.reasoning || model.reasoned) {
    marks.push(["reasoning", "reasoning"]);
  }
  if (model.offered === false) marks.push(["gone", "no longer offered"]);
  if (model.unsaved) marks.push(["unsaved", "not saved"]);
  const name = el("span", "model-name");
  if (model.title) name.append(model.title);
  else name.append(...modelNameNodes(model.name));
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
  const spoken = model.title ?? model.name;
  option.setAttribute("aria-label", [spoken, ...facts, ...marks.map((m) => m[1])].join(", "));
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
  for (const { server, models, error, kind } of shown) {
    if (error) {
      problems.push(el("p", "model-problem error", error));
    } else if (!models.length && kind === "openrouter") {
      problems.push(
        el("p", "model-problem", "No OpenRouter models are saved yet. Browse OpenRouter models and save the ones you want here."),
      );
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
  els.modelFilter.hidden = !many || state.savedEditing;
  els.modelServer.replaceChildren(
    new Option("All servers", ""),
    ...state.models.map(({ server, error }) => {
      const label = serverLabel(server) ?? server;
      return new Option(error ? `${label} (not reachable)` : label, server);
    }),
  );
  els.modelServer.value = state.modelFilter;
  const listed = state.modelFilter ? [modelsOf(state.modelFilter)] : state.models;
  let shown = listed;
  // The session's OpenRouter model is listed with the saved ones even when it is
  // not saved ("Use now" in the catalogue does not save it).
  const own = shownModel(s);
  const ownListing = modelsOf(own.server);
  if (ownListing && ownListing.kind === "openrouter" && !hasModel(ownListing, own.name)) {
    const info = modelInfo(own.server, own.name) ?? { name: own.name, capabilities: [] };
    const extra = { ...ownListing, models: [...ownListing.models, { ...info, unsaved: true }] };
    shown = shown.map((entry) => (entry === ownListing ? extra : entry));
  }
  els.modelProblems.replaceChildren(...modelProblems(listed, many));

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
  els.modelList.hidden = !options.length || state.savedEditing;
  els.modelProblems.hidden = state.savedEditing;
  renderSavedEdit();
  renderModelFoot();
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
      o.dataset.label.startsWith(typeahead.text),
    );
    if (match) {
      event.preventDefault();
      focusOption(match);
    }
  }
}

// A model chosen in the screen: saved at once, as any other setting. The Model tab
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
  await patchSession({ model, llm_server: server });
  if (state.modelPick === pick) state.modelPick = null;
  if (state.session) renderModels(state.session);
}

function renderSettings() {
  const s = state.session;
  renderModels(s);
  // Before the voices are listed, the session's own stands alone, not marked as gone.
  fillSelect(els.voice, state.voices ?? [s.voice], s.voice, shortVoice);
  els.voiceNote.textContent = state.voicesError ?? "";
  renderModelSettings(s);
  els.keepAlive.value = String(s.keep_alive);
  els.vadStop.value = String(s.vad_stop_ms);
  renderSttEngine(s);
  els.silenceTimeout.value = String(s.silence_timeout);
  els.expressions.checked = s.expressions;
  els.soundTags.checked = s.sound_tags;
  soundTagText.show(s);
  silenceText.show(s);
  if (document.activeElement !== els.prompt) els.prompt.value = promptText(s);
  renderSavedPrompts();
  const model = modelLabel(sessionServer(s), s.model);
  els.settingsSummary.textContent = `${model} · ${shortVoice(s.voice)}`;
  els.openSettings.title = `Settings: ${els.settingsSummary.textContent}`;
  renderSettingsNote();
  renderSettingsNotice();
  // The session's Ollama server decides whether a call can start; it changes with
  // the session, the model picked, and once the model lists are known.
  renderAvailability();
}

// The hints of the Model tab as the page has them, for an Ollama model.
const CONTEXT_HINT = els.contextHint.textContent;
const REASONING_HINT = els.reasoningHint.textContent;

// The model's own settings in the Model tab, by what its server is and can do: the
// context sizes it takes, keep-alive (only where the server keeps models loaded),
// the Reasoning choices it offers, and "Prefer the fastest provider" (OpenRouter).
function renderModelSettings(s) {
  const server = sessionServer(s);
  const model = modelInfo(server, s.model);
  const openrouter = isOpenRouter(server);
  // Sizes above what the model takes are not offered; the session's own stays.
  const most = openrouter ? model?.context_length : null;
  for (const option of els.contextSize.options) {
    const size = Number(option.value);
    const over = Boolean(most) && size > most && size !== s.context_size;
    option.disabled = over;
    option.hidden = over;
    option.textContent = `${tokensLabel(size)}${most && size > most ? " (more than the model takes)" : ""}`;
  }
  els.contextSize.value = String(s.context_size);
  els.contextHint.textContent = serverCan(server, "loaded_context")
    ? CONTEXT_HINT
    : `How much of the conversation is sent with each reply${most ? `; this model takes at most ${tokensLabel(most)} tokens` : ""}. More costs more per reply.`;
  els.keepAliveField.hidden = !serverCan(server, "unload");
  renderReasoningChoices(s, model, openrouter);
  els.fastProviderField.hidden = !openrouter;
  els.fastProvider.checked = s.fast_provider;
}

// The Reasoning choices come from the model: "Model default (high)", then its levels
// and Off where it allows; for an Ollama model Model default, On and Off. A value the
// session has that the model does not offer stays listed, marked.
function renderReasoningChoices(s, model, openrouter) {
  const choices = model?.reasoning_choices ?? (openrouter
    ? ["default", "max", "xhigh", "high", "medium", "low", "minimal", "on", "off"]
    : ["default", "on", "off"]);
  const all = choices.includes(s.reasoning) ? choices : [...choices, s.reasoning];
  const inBrackets = model?.reasoning_default;
  els.reasoning.replaceChildren(
    ...all.map((value) => {
      let label = REASONING_LABELS[value] ?? value;
      if (value === "default" && inBrackets) {
        label += ` (${(REASONING_LABELS[inBrackets] ?? inBrackets).toLowerCase()})`;
      }
      if (!choices.includes(value)) label += " (not offered by this model)";
      return new Option(label, value);
    }),
  );
  els.reasoning.value = s.reasoning;
  let hint = REASONING_HINT;
  if (openrouter) {
    const levels = model?.reasoning?.efforts?.length > 0;
    hint =
      choices.length > 1
        ? `${levels ? "Higher effort" : "Reasoning"} starts the answer later and costs more. OpenRouter bills the reasoning although it is never spoken.`
        : "This model does not reason.";
    if (model?.reasoning?.mandatory) hint += " This model always reasons, so Off is not offered.";
  }
  els.reasoningHint.textContent = hint;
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
// The text is stored as for the system prompt: when the field loses focus, its tab is
// left or the panel closes, if it differs from the text in use. Empty text, or the
// built-in one, is stored as "use the built-in one".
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
  const ollama = listing?.kind !== "openrouter";
  if (ollama && listing && !listing.error && listing.models.length && !hasModel(listing, s.model)) {
    const where = manyServers() ? `on ${listing.server}` : "in Ollama";
    missing.push(`model “${shortModel(s.model)}” is not installed ${where}`);
  }
  if (state.voices?.length && !state.voices.includes(s.voice)) {
    missing.push(`voice “${shortVoice(s.voice)}” is not offered by Chatterbox`);
  }
  const text = missing.length
    ? `This session's ${missing.join(" and its ")}. Pick another in Settings.`
    : null;
  setNotice("settings", "warn", text);
}

// The title is the session's last message, as the server shortens it.
function renderTitle() {
  const title = state.session.title;
  els.title.textContent = title ?? "Untitled session";
  els.title.title = title ?? "";
  els.title.classList.toggle("untitled", !title);
  document.title = title ? `${title} · voicedm` : "voicedm";
}

function renderSession() {
  renderTitle();
  renderSettings();
  renderTranscript();
}

// The server stored a message of `call`: it is now the session's title, and the
// session's entry in the list has a new count and time.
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
    const { messages, notice, ...fields } = updated;
    Object.assign(state.session, fields);
    if (!inCall()) state.session.messages = messages;
    let when = "from the next turn";
    if ("stt_engine" in changes) when = "from the next call";
    if ("silence_timeout" in changes) when = "now";
    if ("silence_message" in changes) when = "the next time you say nothing";
    const saved = inCall() ? `Saved; applies ${when}.` : "Saved.";
    // The new model does not take the session's Reasoning, which is back to default.
    setSettingsNote(updated.notice?.message ? `${saved} ${updated.notice.message}` : saved);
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
    const label = state.prompts.length ? "Custom text (not saved)" : "No saved prompts yet";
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
}

async function loadPrompts() {
  try {
    state.prompts = await api("GET", "/api/prompts");
    state.promptsLoaded = true;
  } catch (err) {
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
  // The only time the page asks Chatterbox anything by itself (see state.voices).
  loadVoices();
  // An outcome from the last time the panel was open is old news, unless the
  // prompt typed then is still not stored.
  const unsaved = [state.promptDraft, soundTagText.draft, silenceText.draft].some(
    (draft) => draft && draft.sessionId === state.session?.id,
  );
  if (!unsaved) setSettingsNote(null);
  state.naming = null;
  setPromptNote(null);
  if (!state.unloading) setUnloadNote(null);
  renderSavedPrompts();
  els.settings.showModal();
  showSettingsTab(storedSettingsTab() ?? shownSettingsTab());
}

// -- settings tabs --

// The tab last shown, so Settings opens on it again (also after a reload). Storage
// can be blocked; then it is only remembered until the page is loaded again.
const SETTINGS_TAB_KEY = "voicedm-settings-tab";
const settingsTabs = [...els.settingsTabs.querySelectorAll('[role="tab"]')];

function storedSettingsTab() {
  try {
    return localStorage.getItem(SETTINGS_TAB_KEY);
  } catch {
    return null;
  }
}

function shownSettingsTab() {
  return settingsTabs.find((tab) => tab.getAttribute("aria-selected") === "true").dataset.tab;
}

function showSettingsTab(name, { focus = false } = {}) {
  const shown = settingsTabs.find((tab) => tab.dataset.tab === name) ?? settingsTabs[0];
  for (const tab of settingsTabs) {
    const selected = tab === shown;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  if (focus) shown.focus();
  revealSettingsTab(shown);
  try {
    localStorage.setItem(SETTINGS_TAB_KEY, shown.dataset.tab);
  } catch {
    // Not remembered; nothing else changes.
  }
  watchMemory();
}

// On a narrow screen the tab row scrolls sideways; the tab shown is scrolled fully
// into sight, also when Settings opens on a tab at the far end, with a little of the
// tab beside it showing, so the row shows there is more. An edge with more beyond it
// fades out (see `markSettingsTabEdges`); the peek is wider than the fade, so the tab
// shown is never faded.
const SETTINGS_TAB_PEEK = 32;

function revealSettingsTab(tab) {
  const scroller = els.settingsTabs;
  const row = scroller.getBoundingClientRect();
  const { left, right } = tab.getBoundingClientRect();
  if (!tab.previousElementSibling) scroller.scrollLeft = 0;
  else if (!tab.nextElementSibling) scroller.scrollLeft = scroller.scrollWidth;
  else if (left < row.left + SETTINGS_TAB_PEEK) {
    scroller.scrollLeft -= row.left + SETTINGS_TAB_PEEK - left;
  } else if (right > row.right - SETTINGS_TAB_PEEK) {
    scroller.scrollLeft += right - (row.right - SETTINGS_TAB_PEEK);
  }
  markSettingsTabEdges();
}

function markSettingsTabEdges() {
  const row = els.settingsTabs;
  const end = row.scrollWidth - row.clientWidth;
  row.classList.toggle("more-before", row.scrollLeft > 1);
  row.classList.toggle("more-after", row.scrollLeft < end - 1);
}

// A tab picked by a press or a key; picking the tab shown changes nothing.
function pickSettingsTab(name) {
  if (name === shownSettingsTab()) {
    settingsTabs.find((tab) => tab.dataset.tab === name).focus();
    return;
  }
  const left = shownSettingsTab();
  showSettingsTab(name, { focus: true });
  // A field hidden with its tab is not always left with a blur; store the prompt as
  // if it was.
  if (left === "prompt") savePrompt();
  if (left === "sounds") soundTagText.save();
  if (left === "silence") silenceText.save();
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

function memoryShown() {
  return els.settings.open && shownSettingsTab() === "memory";
}

// The figures are read while their tab is shown: at once (showing the last reading
// until the answer comes) and then every 10 seconds, and not at all otherwise.
function watchMemory() {
  clearInterval(state.memoryTimer);
  state.memoryTimer = null;
  if (!memoryShown()) return;
  renderMemory();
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

function renderTranscript() {
  els.transcript.replaceChildren();
  const messages = state.session?.messages ?? [];
  if (!messages.length && !state.live) {
    const hint = el("li", "empty", "No messages yet. Press Call and start talking.");
    els.transcript.append(hint);
    return;
  }
  if (state.session?.summary) els.transcript.append(summaryNode(state.session.summary));
  for (const m of messages) {
    els.transcript.append(
      m.kind === "silence"
        ? silenceNode()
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

function scrollTranscript() {
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

// Live transcript: user speech as Whisper transcribes it, and the bot's reply as the
// LLM generates it. Text not yet spoken is shown muted; it turns solid as the
// server reports each sentence spoken. An interrupted reply keeps the spoken part.

function newLive() {
  // `cut`: the last reply, if it was interrupted, which can still go on.
  return { user: null, bot: null, cut: null };
}

function removeEmptyHint() {
  els.transcript.querySelector(".empty")?.remove();
}

function addUserText(text) {
  const live = state.live;
  if (!live || !text.trim()) return;
  if (live.bot) finishBotReply(false);
  live.cut = null;
  if (!live.user) {
    removeEmptyHint();
    live.user = messageNode("user", "");
    els.transcript.append(live.user);
  }
  const body = live.user.querySelector(".body");
  body.textContent = `${body.textContent} ${text.trim()}`.trim();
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
    live.bot = {
      node,
      generated: "",
      spoken: "",
      llmActive: false,
      reasoned: null,
      reasonedBefore: 0,
      answered: false,
      settled: false,
    };
    live.user = null;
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

// Whether the text of a reply that went on repeats the start of what came before it,
// word for word or in other words (as replies.restarted on the server): the model
// started the reply over. Null while too little of it has come to tell.
const RESTART_CHARS = 40;
const RETOLD_RUN = 5;
const RETOLD_SHORT_RUN = 3;
const RETOLD_SHORT_RUNS = 2;
const RETOLD_WITHIN = 30;
const SENTENCE_END = /[.!?…]+(?=[\s"”’')\]*]|$)/u;

function startedOver(reply) {
  const before = reply.before.replace(/\s+/g, "").slice(0, RESTART_CHARS);
  const text = reply.generated.slice(reply.before.length);
  const after = text.replace(/\s+/g, "");
  if (after.length >= before.length && after.startsWith(before)) return true;
  // A word still being written is left out until it is whole.
  const told = textWords(text);
  if (/[\p{L}\p{N}]$/u.test(text)) told.pop();
  if (retold(reply.before, told)) return true;
  if (after.length < before.length || told.length < RETOLD_WITHIN) return null;
  return false;
}

function textWords(text) {
  return text.match(/[\p{L}\p{N}]+/gu) ?? [];
}

// Word runs of `size` in `words`, from `start` on, as strings.
function wordRuns(words, size, start = 0) {
  const runs = new Set();
  for (let i = start; i + size <= words.length; i++) runs.add(words.slice(i, i + size).join(" "));
  return runs;
}

// Whether the words of a continuation tell `before` over in other words (as
// replies.retold): the same first word, with a capital, and soon five words in a row
// of the reply's first sentence, or two different runs of three of them.
function retold(before, again) {
  const first = textWords(before);
  if (!first.length || !again.length || again[0] !== first[0] || !/^\p{Lu}/u.test(again[0])) {
    return false;
  }
  const end = SENTENCE_END.exec(before);
  const opening = textWords(end ? before.slice(0, end.index + end[0].length) : before).map(
    (w) => w.toLowerCase(),
  );
  const told = again.slice(0, RETOLD_WITHIN).map((w) => w.toLowerCase());
  const long = wordRuns(told, RETOLD_RUN, 1);
  if ([...wordRuns(opening, RETOLD_RUN, 1)].some((run) => long.has(run))) return true;
  const short = wordRuns(told, RETOLD_SHORT_RUN);
  const shared = [...wordRuns(opening, RETOLD_SHORT_RUN)].filter((run) => short.has(run));
  return shared.length >= RETOLD_SHORT_RUNS;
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
  reply.node.querySelector(".body").textContent = reply.spoken;
  const tail = unspokenTail(reply.generated, reply.spoken);
  reply.node.querySelector(".pending").textContent = reply.spoken ? tail : tail.trimStart();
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
  reply.node.querySelector(".pending").remove();
  if (!reply.spoken.trim()) {
    reply.node.remove();
    return;
  }
  if (interrupted) {
    reply.node.classList.add("interrupted");
    reply.mark = el("span", "meta", "interrupted");
    reply.node.append(reply.mark);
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

function scheduleListening() {
  clearTimeout(state.listenTimer);
  state.listenTimer = setTimeout(() => {
    if (!replyInProgress()) setCallState("listening");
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
      if ((data.text ?? "").trim()) {
        reply.answered = true;
        // The model answers again: an error of an earlier reply (a model that was
        // refused, a server that was down) no longer holds.
        if (state.notices.has("call-llm")) setNotice("call-llm");
      }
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
      setCallState("speaking");
      break;
    case "bot-stopped-speaking":
      // Between sentences, keep "Speaking" while the reply has more to say.
      if (replyInProgress()) break;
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
      // A reply that waited for the fold is not marked: its prompt is unchanged, and
      // Ollama was seen to answer it from what it had already read.
      if (data.state === "done") showSummary(call, data.summary, data.summary_upto);
      break;
    case "switched":
      // The switch waits for a request under way, so a reply awaited now was asked
      // for after it; otherwise the next one is.
      if (awaitingReply() && state.live?.bot) state.rereading = true;
      else state.rereadNext = true;
      break;
  }
  renderStatus();
}

// Forget a fold with the call it ran in: a new call tells of its own.
function resetCompaction() {
  state.compacting = false;
  state.rereading = false;
  state.rereadNext = false;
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
      break;
    case "saved":
      showSaved(call);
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
      }
      break;
    case "silence":
      // The bot is told the user said nothing, and answers that.
      if (state.live.bot) finishBotReply(false);
      state.live.user = null;
      removeEmptyHint();
      els.transcript.append(silenceNode());
      scrollTranscript();
      setCallState("thinking");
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
    case "usage":
      // What a reply cost on OpenRouter (Ollama replies send none).
      addCallCost(data);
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
        endCall("Call ended", "error");
        // The reason replaces what the call reported on its way there.
        for (const key of state.notices.keys()) {
          if (key.startsWith("call-") || key === "warmup") state.notices.delete(key);
        }
        setNotice("call", "error", data.message ?? "The server ended the call.");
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

// Browsers only give pages on a secure origin (HTTPS or localhost) the microphone.
function micUnavailable() {
  if (window.isSecureContext && navigator.mediaDevices?.getUserMedia) return null;
  return (
    "The microphone is only available on a secure page. Open voicedm over HTTPS " +
    "(for example through a reverse proxy) or on localhost."
  );
}

// Pressing Call: the microphone, then a connection.
async function call() {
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
  state.callCost = null;
  renderCallCost();
  setCallState("connecting");
  state.live = newLive();
  state.call = { sessionId: state.session.id, pcId: null };
  renderCallControls();
  const call = state.call;
  let mic;
  try {
    mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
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
  try {
    await connect(call);
  } catch (err) {
    if (state.call !== call) return;
    if (err.status === 409) {
      endCall("Busy", "error");
      setNotice("call", "error", err.message);
      refreshHealth();
    } else if (err.status === 404) {
      endCall("Idle");
      sessionGone(err);
    } else {
      endCall("Call failed", "error");
      setNotice("call", "error", `The call could not be started: ${err.message}`);
    }
  }
}

// Open a peer connection for `call` and exchange the offer; on a reconnect the
// server ends the dropped call (`replaces`) before answering.
async function connect(call, replaces = null) {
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
  if (state.pc) {
    const peer = state.pc;
    state.pc = null;
    peer.close();
  }
  if (state.mic) {
    for (const track of state.mic.getTracks()) track.stop();
    state.mic = null;
  }
  finishBotReply(true);
  state.live = null;
  resetCompaction();
  setWarming([]);
  els.remote.srcObject = null;
  setCallState(stateName, message);
  renderCallControls();
  renderCallCost();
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
  if (state.session) renderSttEngine(state.session);
  if (h.call && !inCall()) loadSessions().catch(() => {});
  const down = h.status !== "ok" || !sessionServerUp(h);
  state.healthTimer = setTimeout(refreshHealth, down ? HEALTH_POLL_DOWN_MS : HEALTH_POLL_MS);
}

// Whether the Ollama server of the session shown answers (before a session is
// loaded: any of them).
// Whether the session's LLM server can take a call: each Ollama server's answer, and
// OpenRouter while a key is stored (the health check never asks OpenRouter itself).
function sessionServerUp(h) {
  const server = state.session ? sessionServer(state.session) : null;
  return h.llm_servers?.[server] ?? h.ollama_servers?.[server] ?? h.upstreams?.ollama;
}

function openrouterKeyMissing(h) {
  return Boolean(state.session) && isOpenRouter(sessionServer(state.session)) && h.openrouter_key === false;
}

function renderAvailability() {
  const h = state.health;
  const mic = micUnavailable();
  let reason = null;
  let action = null;
  if (!h) {
    reason = null;
  } else if (h.status !== "ok") {
    reason = "The voicedm server is not reachable.";
  } else if (openrouterKeyMissing(h)) {
    reason = "No OpenRouter key is stored, so a call on this OpenRouter model cannot start. Add one, or pick another model in Settings.";
    action = { label: "Add a key", run: () => openKey() };
  } else if (!sessionServerUp(h)) {
    const server = manyServers() && state.session ? ` at ${sessionServer(state.session)}` : "";
    reason = `The language model server (Ollama)${server} is not reachable, so a call cannot start. Checking again every few seconds.`;
  }
  if (!inCall()) {
    els.call.disabled = Boolean(reason || mic);
    els.call.title = reason ?? mic ?? "";
  }
  setNotice("ollama", "error", inCall() ? null : reason, action);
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
    const [models] = await Promise.all([api("GET", "/api/models"), loadSaved()]);
    if (request !== state.modelsRequest) return;
    state.models = models;
    state.modelsError = null;
    const answered = state.models.filter((entry) => !entry.error);
    if (!answered.length) {
      // No server could be asked: say why (each one names its server when several).
      const why = state.models.map((entry) => entry.error).join(" ");
      setNotice("models", "warn", `Cannot list the models: ${why}`);
    } else {
      const ollama = answered.filter((entry) => entry.kind !== "openrouter");
      const none = ollama.length > 0 && ollama.every((entry) => !entry.models.length);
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

// The saved OpenRouter models, key or not; from voicedm's database alone.
async function loadSaved() {
  try {
    state.saved = await api("GET", "/api/openrouter/saved");
  } catch {
    // Kept as they were; the model screen still lists what /api/models gives.
  }
}

// Whether a key is stored and its hint, from voicedm alone (OpenRouter is asked
// only with `check`, when a person opens the key's dialog or presses Check again).
async function loadKey({ check = false } = {}) {
  if (check) {
    state.keyChecking = true;
    renderKey();
  }
  try {
    state.key = await api("GET", `/api/openrouter/key${check ? "?check=true" : ""}`);
  } catch (err) {
    if (check) setKeyNote(`Cannot check the key: ${err.message}`, true);
  } finally {
    state.keyChecking = false;
  }
  renderKey();
  renderCatalogueKey();
  if (els.modelDialog.open) renderModelFoot();
  if (state.session) renderModels(state.session);
}

// Shown in Settings, not among the page's notices: nothing asks again once Settings
// is closed, so a notice would stay after the voice server is back.
async function loadVoices() {
  try {
    state.voices = await api("GET", "/api/voices");
    state.voicesError = state.voices.length ? null : "Chatterbox lists no voices.";
  } catch (err) {
    state.voices = null; // not known, so none is marked as gone
    state.voicesError = `Cannot list the voices: ${err.message}`;
  }
  if (state.session) renderSettings();
}

// -- OpenRouter in the model screen: the way to the catalogue and the key, and the
// saved models with Remove buttons --

// The foot of the model screen: "Browse OpenRouter models" always (the one way in
// for a setup without OpenRouter), the key's button once there is something to use
// it for, "Edit saved" while models are saved, and a line on what to do next.
function renderModelFoot() {
  const stored = keyStored();
  const count = state.saved.length;
  let note = "";
  if (!stored && count) {
    note = `${count === 1 ? "1 saved OpenRouter model is" : `${count} saved OpenRouter models are`} not listed, as no OpenRouter key is stored. Add a key to use ${count === 1 ? "it" : "them"}.`;
  }
  els.modelOrNote.textContent = state.savedEditing ? "" : note;
  els.openKeyFromModels.hidden = !(stored || count) || state.savedEditing;
  els.openKeyFromModels.textContent = stored ? "OpenRouter key" : "Add a key";
  els.editSaved.hidden = !count && !state.savedEditing;
  els.editSaved.textContent = state.savedEditing ? "Done editing" : "Edit saved";
  els.editSaved.setAttribute("aria-pressed", String(state.savedEditing));
  els.openCatalogue.hidden = state.savedEditing;
}

function renderSavedEdit() {
  els.savedEdit.hidden = !state.savedEditing;
  if (!state.savedEditing) return;
  const focused = els.savedEditList.contains(document.activeElement)
    ? document.activeElement.dataset.id
    : null;
  const rows = state.saved.map((model) => {
    const item = el("li", "saved-edit-item");
    const text = el("span", "model-text");
    text.append(el("span", "model-name", model.title ?? model.name));
    text.append(el("span", "model-facts", model.name));
    const remove = el("button", "button small danger", "Remove");
    remove.type = "button";
    remove.dataset.id = model.name;
    remove.setAttribute("aria-label", `Remove ${model.title ?? model.name} from the saved models`);
    remove.disabled = state.catalogueBusy.has(model.name);
    remove.addEventListener("click", () => removeSaved(model.name));
    item.append(text, remove);
    return item;
  });
  els.savedEditList.replaceChildren(...rows);
  if (!rows.length) els.savedEditList.append(el("li", "model-problem", "No models are saved."));
  if (focused) {
    const again = els.savedEditList.querySelector(`[data-id="${CSS.escape(focused)}"]`);
    (again ?? els.editSaved).focus();
  }
}

function toggleSavedEdit() {
  state.savedEditing = !state.savedEditing;
  renderModelScreen({ reveal: !state.savedEditing });
  if (!state.savedEditing) (activeOption() ?? els.editSaved).focus();
}

// The focus goes to the next model's Remove button (or the one before), so a
// keyboard user can go on removing.
async function removeSaved(id) {
  const at = state.saved.findIndex((m) => m.name === id);
  await setSaved(id, false);
  if (!state.saved.length && state.savedEditing) {
    toggleSavedEdit();
    return;
  }
  const buttons = [...els.savedEditList.querySelectorAll("button")];
  (buttons[Math.min(at, buttons.length - 1)] ?? els.editSaved).focus();
}

// Save a model of the catalogue for the model screen, or take it off. One request
// at a time per model; the screens show the outcome.
async function setSaved(id, save) {
  if (state.catalogueBusy.has(id)) return false;
  state.catalogueBusy.add(id);
  renderCatalogueRow(id);
  if (els.modelDialog.open) renderSavedEdit();
  const name = catalogueName(id);
  let ok = true;
  try {
    await api(save ? "PUT" : "DELETE", `/api/openrouter/saved/${modelPath(id)}`);
    setCatalogueNote(save ? `Saved “${name}” for the model screen.` : `Took “${name}” off the model screen.`);
  } catch (err) {
    // Unsaving one that is not saved any more (from another page) is done all the same.
    ok = !save && err.status === 404;
    if (!ok) setCatalogueNote(`${save ? "Not saved" : "Not removed"}: ${err.message}`, true);
  }
  state.catalogueBusy.delete(id);
  const model = state.catalogue?.models.find((m) => m.id === id);
  if (model && ok) model.saved = save;
  await loadModels();
  renderCatalogueRow(id);
  if (els.catalogueDialog.open) renderCatalogue();
  return ok;
}

// A model id in a path: each part percent-encoded (ids hold ":" and "~"), the "/"
// kept, as the server takes the id with its slash.
function modelPath(id) {
  return id.split("/").map(encodeURIComponent).join("/");
}

function catalogueName(id) {
  return (
    state.catalogue?.models.find((m) => m.id === id)?.name ??
    state.saved.find((m) => m.name === id)?.title ??
    id
  );
}

// -- the OpenRouter catalogue: every model OpenRouter lists for a chat in text, to
// search, filter, sort, save for the model screen or use now --

// Where the person was when they opened it, to go back there after "Use now".
let catalogueOpener = null;

function openCatalogue() {
  catalogueOpener = document.activeElement;
  state.catalogueNote = null;
  // Filters are tucked away on a phone, shown on a wider screen.
  els.catalogueFilters.open = window.matchMedia("(min-width: 721px)").matches;
  els.catalogueDialog.showModal();
  // Saved or used elsewhere since the rows were made.
  for (const [id, entry] of state.catalogueRows) {
    entry.model.saved = state.saved.some((m) => m.name === id);
    renderCatalogueRow(id);
  }
  renderCatalogue();
  renderCatalogueKey();
  els.catalogueSearch.focus();
  // voicedm reads it from OpenRouter only when its copy is an hour old.
  loadCatalogue();
  loadKey();
}

async function loadCatalogue({ refresh = false } = {}) {
  const request = ++state.catalogueRequest;
  state.catalogueLoading = true;
  renderCatalogue();
  try {
    const catalogue = await api("GET", `/api/openrouter/catalogue${refresh ? "?refresh=true" : ""}`);
    if (request !== state.catalogueRequest) return;
    state.catalogue = catalogue;
    state.catalogueError = null;
    buildCatalogueRows();
  } catch (err) {
    if (request !== state.catalogueRequest) return;
    state.catalogueError = err.message;
  }
  state.catalogueLoading = false;
  renderCatalogue();
}

const STAR_ICON =
  '<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M12 3.5l2.6 5.4 5.9.8-4.3 4.1 1 5.9L12 16.9l-5.2 2.8 1-5.9-4.3-4.1 5.9-.8z" ' +
  'stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg>';

// The rows are made once per reading of the catalogue and kept: a search or filter
// only picks and orders them, so typing stays smooth with a few hundred models.
function buildCatalogueRows() {
  state.catalogueRows = new Map();
  for (const model of state.catalogue.models) {
    const row = el("li", "catalogue-row");
    const text = el("div", "catalogue-text");
    const name = el("span", "catalogue-name", model.name);
    const id = el("span", "catalogue-id", model.id);
    const facts = el("span", "model-facts");
    const context = tokensLabel(model.context_length);
    const parts = [model.provider, context ? `${context} context` : null, priceLabel(model)];
    facts.append(el("span", null, parts.filter(Boolean).join(" · ")));
    const badge = reasoningBadge(model.reasoning);
    if (badge) facts.append(el("span", "model-mark reasoning", badge));
    const current = el("span", "model-mark current", "current");
    facts.append(current);
    text.append(name, id, facts);
    const actions = el("div", "catalogue-actions");
    const star = el("button", "star-button");
    star.type = "button";
    star.innerHTML = STAR_ICON;
    star.append(el("span", "visually-hidden", `Save ${model.name}`));
    star.addEventListener("click", () => setSaved(model.id, !model.saved));
    const use = el("button", "button small use-button", "Use now");
    use.type = "button";
    use.setAttribute("aria-label", `Use ${model.name} now`);
    use.addEventListener("click", () => useNow(model));
    actions.append(star, use);
    row.append(text, actions);
    const search = `${model.name} ${model.id} ${model.provider ?? ""}`.toLowerCase();
    state.catalogueRows.set(model.id, { row, model, star, use, current, search });
    renderCatalogueRow(model.id);
  }
}

function sessionOnModel(id) {
  const s = state.session;
  return Boolean(s) && s.model === id && sessionServer(s) === OPENROUTER;
}

function renderCatalogueRow(id) {
  const entry = state.catalogueRows.get(id);
  if (!entry) return;
  const { model, star, use, current } = entry;
  star.setAttribute("aria-pressed", String(model.saved));
  star.classList.toggle("saved", model.saved);
  star.title = model.saved ? "Saved for the model screen; press to take it off" : "Save for the model screen";
  star.disabled = state.catalogueBusy.has(id);
  const inUse = sessionOnModel(id);
  current.hidden = !inUse;
  use.disabled = inUse;
}

// The catalogue's filters, as set now.
function catalogueFilters() {
  return {
    text: els.catalogueSearch.value.trim().toLowerCase(),
    free: els.filterFree.checked,
    reasons: els.filterReasons.checked,
    off: els.filterOff.checked,
    saved: els.filterSaved.checked,
    price: els.filterPrice.value === "" ? null : Number(els.filterPrice.value),
    context: els.filterContext.value === "" ? null : Number(els.filterContext.value),
    sort: els.catalogueSort.value,
  };
}

function catalogueMatches(entry, f) {
  const m = entry.model;
  if (f.text && !f.text.split(/\s+/).every((word) => entry.search.includes(word))) return false;
  if (f.free && !m.free) return false;
  if (f.reasons && !m.reasoning) return false;
  if (f.off && !m.reasoning_choices.includes("off")) return false;
  if (f.saved && !m.saved) return false;
  if (f.price !== null && (m.completion_price === null || m.completion_price > f.price)) return false;
  if (f.context !== null && (m.context_length ?? 0) < f.context) return false;
  return true;
}

const CATALOGUE_ORDER = {
  // Output price first, as replies are mostly what is paid for; unknown prices last.
  price: (a, b) =>
    (a.completion_price ?? Infinity) - (b.completion_price ?? Infinity) ||
    (a.prompt_price ?? Infinity) - (b.prompt_price ?? Infinity),
  context: (a, b) => (b.context_length ?? 0) - (a.context_length ?? 0),
  newest: (a, b) => (b.created ?? 0) - (a.created ?? 0),
  name: (a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }),
};

function renderCatalogue() {
  const catalogue = state.catalogue;
  const f = catalogueFilters();
  const active = [f.free, f.reasons, f.off, f.saved, f.price !== null, f.context !== null].filter(Boolean).length;
  els.catalogueFiltersSummary.textContent = active ? `Filters and order (${active} on)` : "Filters and order";
  els.refreshCatalogue.disabled = state.catalogueLoading;
  let problem = null;
  let action = null;
  if (!catalogue && state.catalogueLoading) {
    problem = "Loading the models from OpenRouter…";
  } else if (!catalogue && state.catalogueError) {
    problem = `Cannot load the models: ${state.catalogueError}`;
    action = ["Try again", () => loadCatalogue({ refresh: true })];
  }
  let shown = [];
  if (catalogue) {
    const order = CATALOGUE_ORDER[f.sort] ?? CATALOGUE_ORDER.price;
    shown = [...state.catalogueRows.values()]
      .filter((entry) => catalogueMatches(entry, f))
      .sort((a, b) => order(a.model, b.model) || a.model.name.localeCompare(b.model.name));
    if (!shown.length) {
      problem = "No model matches the search and filters.";
      action = ["Clear search and filters", clearCatalogueFilters];
    }
  }
  els.catalogueProblem.hidden = !problem;
  els.catalogueProblem.classList.toggle("error", Boolean(state.catalogueError && !catalogue));
  els.catalogueProblemText.textContent = problem ?? "";
  els.catalogueProblemAction.hidden = !action;
  if (action) {
    els.catalogueProblemAction.textContent = action[0];
    els.catalogueProblemAction.onclick = action[1];
  }
  els.catalogueList.replaceChildren(...shown.map((entry) => entry.row));
  renderCatalogueCount(shown.length);
}

// The line above the list: how many are shown, how old the list is, and a stale
// copy's reason, or the outcome of the last action.
function renderCatalogueCount(count) {
  const catalogue = state.catalogue;
  const note = state.catalogueNote;
  els.catalogueCount.classList.toggle("error", Boolean(note?.error || catalogue?.stale));
  if (note) {
    els.catalogueCount.textContent = note.text;
  } else if (!catalogue) {
    els.catalogueCount.textContent = state.catalogueLoading ? "Loading…" : "";
  } else {
    const total = catalogue.models.length;
    const shown = count === total ? `${total} models` : `${count} of ${total} models`;
    const read = catalogue.fetched_at ? ` · list read ${relativeTime(catalogue.fetched_at)}` : "";
    const stale = catalogue.stale
      ? `. This list is old, as OpenRouter could not be asked again: ${catalogue.error ?? "no reason was given."}`
      : "";
    els.catalogueCount.textContent = state.catalogueLoading ? `${shown} · checking…` : `${shown}${read}${stale}`;
  }
}

function setCatalogueNote(text, error = false) {
  state.catalogueNote = text ? { text, error } : null;
  if (els.catalogueDialog.open) renderCatalogue();
  else if (els.modelDialog.open) els.modelOrNote.textContent = text ?? "";
}

function clearCatalogueFilters() {
  els.catalogueSearch.value = "";
  for (const box of [els.filterFree, els.filterReasons, els.filterOff, els.filterSaved]) box.checked = false;
  els.filterPrice.value = "";
  els.filterContext.value = "";
  renderCatalogue();
  els.catalogueSearch.focus();
}

// A search is applied a moment after the typing pauses, so each key stays quick.
let catalogueSearchTimer = null;
function searchCatalogue() {
  clearTimeout(catalogueSearchTimer);
  catalogueSearchTimer = setTimeout(() => {
    state.catalogueNote = null;
    renderCatalogue();
  }, 120);
}

function renderCatalogueKey() {
  const stored = keyStored();
  const hint = state.key?.hint;
  if (stored) els.catalogueKeyText.replaceChildren(...keyNodes("An OpenRouter key", hint));
  else els.catalogueKeyText.textContent = "No OpenRouter key is stored. Browsing and saving need none; using a model does.";
  els.openKeyFromCatalogue.textContent = stored ? "Key and credit" : "Add a key";
}

// "Use now": the session's model becomes this one, at once, and the screens close
// back to where the person was. Without a key, the key's dialog opens first and the
// model is used once a key is stored.
async function useNow(model) {
  if (!state.session) return;
  if (!keyStored()) {
    openKey({ purpose: model });
    return;
  }
  const s = state.session;
  const pick = { sessionId: s.id, server: OPENROUTER, model: model.id };
  state.modelPick = pick;
  setCatalogueNote(`Switching to “${model.name}”…`);
  const ok = await patchSession({ model: model.id, llm_server: OPENROUTER });
  if (state.modelPick === pick) state.modelPick = null;
  if (state.session) renderModels(state.session);
  if (!ok) {
    setCatalogueNote(els.settingsNote.textContent || "Not saved.", true);
    return;
  }
  state.catalogueNote = null;
  els.catalogueDialog.close();
  if (els.modelDialog.open) els.modelDialog.close();
  else catalogueOpener?.focus?.();
}

// -- the OpenRouter key: a setting of the whole app, in a dialog of its own, opened
// from the model screen, the catalogue, the Model tab and the notice of a session
// that cannot call without one --

let keyOpener = null;

function openKey({ purpose = null } = {}) {
  keyOpener = document.activeElement;
  state.keyPurpose = purpose;
  setKeyNote(null);
  els.keyInput.value = "";
  renderKey();
  els.keyDialog.showModal();
  els.keyInput.focus();
  // A person opened the place that shows the credit: the one time it is asked.
  loadKey({ check: true });
}

// "A key ending in …7e2d is stored.", the hint kept on one line.
function keyNodes(start, hint) {
  return hint ? [`${start} ending in `, el("span", "nowrap", hint), " is stored."] : [`${start} is stored.`];
}

function setKeyNote(text, error = false) {
  els.keyNote.textContent = text ?? "";
  els.keyNote.classList.toggle("error", error);
}

// What the check of the key said, in plain words.
function keyCheckText(check) {
  if (!check) return { text: "", error: false };
  if (check.valid === false) return { text: check.error, error: true };
  if (!check.checked) return { text: check.error, error: true };
  const parts = ["It works."];
  if (check.limit_remaining !== null && check.limit_remaining !== undefined) {
    const of = check.limit !== null ? ` of ${money(check.limit)}` : "";
    const reset = check.limit_reset ? `, renewed ${check.limit_reset}` : "";
    parts.push(`Credit left: ${money(check.limit_remaining)}${of}${reset}.`);
  } else if (check.limit === null) {
    parts.push("The key has no spending limit.");
  }
  if (check.usage !== null && check.usage !== undefined) parts.push(`Spent with it so far: ${money(check.usage)}.`);
  if (check.is_free_tier) parts.push("It is a free-tier key.");
  if (check.expires_at) parts.push(`It expires on ${localTime(check.expires_at)}.`);
  return { text: parts.join(" "), error: false };
}

function renderKey() {
  const key = state.key;
  const stored = keyStored();
  const purpose = state.keyPurpose;
  els.keyPurpose.hidden = !purpose;
  if (purpose) els.keyPurpose.textContent = `To use “${purpose.name}”, add an OpenRouter key first. The model is used as soon as the key is stored.`;
  if (stored) els.keyStateTitle.replaceChildren(...keyNodes("A key", key?.hint));
  else els.keyStateTitle.textContent = "No key is stored.";
  const { text, error } = state.keyChecking
    ? { text: "Checking it with OpenRouter…", error: false }
    : keyCheckText(stored ? key?.check : null);
  els.keyCheck.textContent = text;
  els.keyCheck.classList.toggle("error", error);
  els.keyStoredActions.hidden = !stored;
  els.checkKey.disabled = state.keyChecking || state.keyBusy;
  els.removeKey.disabled = state.keyBusy;
  els.keyLabel.textContent = stored ? "Replace it with another key" : "Paste a key";
  els.storeKey.textContent = state.keyBusy ? "Checking…" : stored ? "Replace" : "Store";
  els.storeKey.disabled = state.keyBusy;
  els.keyInput.disabled = state.keyBusy;
}

async function storeKey(event) {
  event.preventDefault();
  if (state.keyBusy) return;
  const key = els.keyInput.value;
  if (!key.trim()) {
    setKeyNote("Paste an OpenRouter key.", true);
    return;
  }
  state.keyBusy = true;
  setKeyNote("Checking the key with OpenRouter…");
  renderKey();
  let stored = false;
  try {
    state.key = await api("PUT", "/api/openrouter/key", { key });
    stored = true;
    els.keyInput.value = "";
    const unchecked = state.key.check && !state.key.check.checked;
    setKeyNote(unchecked ? state.key.check.error : "The key is stored.", unchecked);
  } catch (err) {
    setKeyNote(err.message, true);
  }
  state.keyBusy = false;
  renderKey();
  if (stored) await keyChanged();
  else els.keyInput.focus();
  const purpose = state.keyPurpose;
  if (stored && purpose) {
    state.keyPurpose = null;
    els.keyDialog.close();
    await useNow(purpose);
  }
}

async function removeKey() {
  if (state.keyBusy) return;
  const question =
    "Remove the OpenRouter key? Sessions on OpenRouter models cannot answer until a key is added again.";
  if (!confirm(question)) return;
  state.keyBusy = true;
  renderKey();
  try {
    await api("DELETE", "/api/openrouter/key");
    state.key = { set: false, hint: null, check: null };
    setKeyNote("The key is removed. OpenRouter models cannot be used until a key is added.");
  } catch (err) {
    setKeyNote(err.message, true);
  }
  state.keyBusy = false;
  renderKey();
  await keyChanged();
}

// The key came or went: OpenRouter's server comes and goes with it.
async function keyChanged() {
  if (state.health) state.health = { ...state.health, openrouter_key: keyStored() };
  renderCatalogueKey();
  await Promise.all([loadModels(), refreshHealth()]);
}

// -- what a call costs on OpenRouter --

function renderCallCost() {
  const cost = state.callCost;
  els.callCost.hidden = !cost;
  if (!cost) return;
  const replies = cost.replies === 1 ? "1 reply" : `${cost.replies} replies`;
  const what = inCall() ? "What this call has cost on OpenRouter so far" : "What the last call cost on OpenRouter";
  els.callCost.replaceChildren(el("span", "visually-hidden", `${what}: `), money(cost.cost));
  els.callCost.title = `${what} (${replies})`;
}

function addCallCost(data) {
  if (typeof data.cost !== "number") return;
  const cost = state.callCost ?? { cost: 0, replies: 0 };
  state.callCost = { cost: cost.cost + data.cost, replies: cost.replies + 1 };
  renderCallCost();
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

els.call.addEventListener("click", () => (inCall() ? hangUp() : call()));
els.mute.addEventListener("click", () => {
  state.muted = !state.muted;
  applyMute();
});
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
els.silenceTimeout.addEventListener("change", () =>
  patchSession({ silence_timeout: Number(els.silenceTimeout.value) }),
);
els.reasoning.addEventListener("change", () => patchSession({ reasoning: els.reasoning.value }));
els.fastProvider.addEventListener("change", () =>
  patchSession({ fast_provider: els.fastProvider.checked }),
);
els.modelKey.addEventListener("click", () => openKey());
els.editSaved.addEventListener("click", toggleSavedEdit);
els.openKeyFromModels.addEventListener("click", () => openKey());
els.openCatalogue.addEventListener("click", openCatalogue);
els.closeCatalogue.addEventListener("click", () => els.catalogueDialog.close());
els.catalogueDialog.addEventListener("close", () => {
  clearTimeout(catalogueSearchTimer);
  if (els.modelDialog.open) els.openCatalogue.focus();
});
els.openKeyFromCatalogue.addEventListener("click", () => openKey());
els.catalogueSearch.addEventListener("input", searchCatalogue);
for (const control of [
  els.filterFree,
  els.filterReasons,
  els.filterOff,
  els.filterSaved,
  els.filterPrice,
  els.filterContext,
  els.catalogueSort,
]) {
  control.addEventListener("change", () => {
    state.catalogueNote = null;
    renderCatalogue();
  });
}
els.refreshCatalogue.addEventListener("click", () => {
  state.catalogueNote = null;
  loadCatalogue({ refresh: true });
});
els.closeKey.addEventListener("click", () => els.keyDialog.close());
els.keyDialog.addEventListener("close", () => {
  state.keyPurpose = null;
  els.keyInput.value = "";
  if (keyOpener?.isConnected && keyOpener.closest("dialog")?.open !== false) keyOpener.focus();
});
els.keyForm.addEventListener("submit", storeKey);
els.checkKey.addEventListener("click", () => loadKey({ check: true }));
els.removeKey.addEventListener("click", removeKey);
// A press on the backdrop closes these too, as for the settings.
for (const dialog of [els.catalogueDialog, els.keyDialog]) {
  let outside = false;
  dialog.addEventListener("pointerdown", (event) => {
    outside = event.target === dialog;
  });
  dialog.addEventListener("click", (event) => {
    if (outside && event.target === dialog) dialog.close();
    outside = false;
  });
}
els.unloadModels.addEventListener("click", unloadModels);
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
els.closeSettings.addEventListener("click", () => els.settings.close());
els.settings.addEventListener("close", savePrompt);
els.settings.addEventListener("close", soundTagText.save);
els.settings.addEventListener("close", silenceText.save);
els.settings.addEventListener("close", watchMemory);
els.settingsTabs.addEventListener("scroll", markSettingsTabEdges, { passive: true });
window.addEventListener("resize", markSettingsTabEdges);
els.settingsTabs.addEventListener("click", (event) => {
  const tab = event.target.closest('[role="tab"]');
  if (tab) pickSettingsTab(tab.dataset.tab);
});
// Left and right go to the tab before and after (round the ends), Home and End to the
// first and last.
els.settingsTabs.addEventListener("keydown", (event) => {
  const at = settingsTabs.indexOf(event.target);
  const count = settingsTabs.length;
  const to = { ArrowLeft: at - 1 + count, ArrowRight: at + 1, Home: 0, End: count - 1 }[event.key];
  if (at < 0 || to === undefined) return;
  event.preventDefault();
  pickSettingsTab(settingsTabs[to % count].dataset.tab);
});
// Escape in the name field closes the field, not the panel; on another tab, where
// the field is out of sight, it closes the panel.
els.settings.addEventListener("cancel", (event) => {
  if (state.naming === null || shownSettingsTab() !== "prompt") return;
  event.preventDefault();
  stopNaming();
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
      renderMemory();
    });
  });
}
els.settings.addEventListener("click", (event) => {
  if (pressedOutside && event.target === els.settings) els.settings.close();
  pressedOutside = false;
});

els.openMessage.addEventListener("click", openMessage);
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
  if (id && id !== state.session?.id && !inCall()) openSession(id).catch(showLoadError);
});

async function init() {
  renderAvailability();
  await Promise.all([loadModels(), loadPrompts(), refreshHealth()]);
  try {
    await openSession(Number(location.hash.slice(1)));
    renderAvailability();
  } catch (err) {
    setCallState("error", "Cannot load sessions");
    setNotice("sessions", "error", `Cannot load sessions: ${err.message}`);
  }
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
