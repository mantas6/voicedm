import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import httpx
import pytest
from fakes import FakeBot
from fastapi.testclient import TestClient

from voicedm import app as app_module
from voicedm.config import CONTEXT_MAX, CONTEXT_SIZES, REASONINGS, VAD_LEVELS, Config
from voicedm.photos import (
    CAMERA_INTRO,
    PHOTO_END,
    PHOTO_INTRO,
    PHOTO_KEEP_ALIVES,
    PHOTO_PROMPT_LENGTH,
    PHOTO_WORDING_LENGTH,
)

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))


def client() -> TestClient:
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    return TestClient(app_module.create_app(CONFIG, transport=transport, bot=FakeBot()))


@pytest.mark.parametrize("path", ["/", "/app.js", "/style.css"])
def test_page_files_are_checked_on_every_load(path):
    with client() as c:
        response = c.get(path)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["etag"]
    # A modification time would let a browser guess how long its copy stays fresh.
    assert "last-modified" not in response.headers


def test_unchanged_file_is_not_sent_again():
    with client() as c:
        etag = c.get("/app.js").headers["etag"]
        again = c.get("/app.js", headers={"if-none-match": etag})
    assert again.status_code == 304
    assert again.headers["etag"] == etag
    assert again.headers["cache-control"] == "no-cache"
    assert again.content == b""


def test_new_version_with_same_time_and_size_is_sent(tmp_path, monkeypatch):
    """Installed files can share one modification time across versions."""
    static = tmp_path / "static"
    static.mkdir()
    script = static / "app.js"
    monkeypatch.setattr(app_module, "STATIC_DIR", static)

    def install(content: str) -> None:
        script.write_text(content)
        os.utime(script, (1, 1))

    install("let version = 1;")
    with client() as c:
        old = c.get("/app.js").headers["etag"]
        install("let version = 2;")
        response = c.get("/app.js", headers={"if-none-match": old})
    assert response.status_code == 200
    assert response.text == "let version = 2;"
    assert response.headers["etag"] != old


# -- the headset button (the page's side; a press itself needs a browser and a phone)


def function_body(script: str, name: str) -> str:
    """The text of a top-level function of app.js, up to the closing brace at the
    start of a line."""
    start = re.search(rf"^(?:async )?function {name}\(", script, re.M)
    assert start, name
    return script[start.start() : script.index("\n}\n", start.start())]


def test_headset_setting_is_off_until_turned_on_and_says_what_it_depends_on():
    with client() as c:
        page = c.get("/").text
    listening = page.split('<div id="panel-listening"', 1)[1].split('<div id="panel-', 1)[0]
    field = listening.split('<input id="headset-mute"', 1)[1].split("</label>", 1)[0]
    tag = field.split(">", 1)[0]
    assert 'type="checkbox"' in tag
    assert "checked" not in tag
    text = " ".join(field.split(">", 1)[1].split())
    assert "Headset button mutes the microphone" in text
    assert "phone and headset" in text


def test_headset_handlers_and_silence_last_only_as_long_as_the_call():
    with client() as c:
        script = c.get("/app.js").text
    actions = re.search(r"const HEADSET_ACTIONS = \[(.*?)\];", script).group(1)
    assert actions == '"play", "pause", "togglemicrophone"'
    stop = function_body(script, "stopHeadset")
    assert "setActionHandler(action, null)" in stop
    assert "navigator.mediaSession.metadata = null" in stop
    assert 'navigator.mediaSession.playbackState = "none"' in stop
    assert "silence.pause()" in stop and 'removeAttribute("src")' in stop
    assert "cues?.close()" in stop
    # Every end of a call goes through endCall; it starts with the microphone.
    assert "stopHeadset();" in function_body(script, "endCall")
    call = function_body(script, "call")
    assert call.index("state.mic = mic;") < call.index("startHeadset();")
    # The sounds' audio is made before the first wait, while the press is handled.
    assert call.index("prepareCues();") < call.index("await ")


def test_silence_is_long_enough_for_chrome_to_let_the_media_keys_control_it():
    """Chrome lets the media keys control a media element longer than 5 seconds."""
    with client() as c:
        script = c.get("/app.js").text
    seconds = int(re.search(r"const SILENCE_SECONDS = (\d+);", script).group(1))
    assert seconds > 5


def test_the_system_media_player_shows_nothing_of_the_conversation():
    """The lock screen shows the app's name and the mute alone: a session's title is
    its last message."""
    with client() as c:
        script = c.get("/app.js").text
    render = function_body(script, "renderHeadset")
    metadata = render.split("new MediaMetadata({", 1)[1].split("});", 1)[0]
    fields = dict(re.findall(r"^\s*(\w+): (.*?),?$", metadata, re.M))
    assert fields.keys() == {"title", "artist", "artwork"}
    assert fields["title"] == '"voicedm"'
    assert fields["artist"] == 'state.muted ? "Microphone muted" : ""'
    assert "icon.svg" in fields["artwork"]
    assert "session" not in render and "message" not in render


def test_the_page_finds_photos_by_the_server_s_wording():
    """The page tells a photo's description in the transcript and in stored messages
    by the built-in wording (``photos.PHOTO_INTRO``), which a stored message keeps
    whatever wording the chat model got."""
    script = (Path(__file__).parent.parent / "src/voicedm/static/app.js").read_text()
    assert f"const PHOTO_INTRO =\n  {json.dumps(PHOTO_INTRO)};" in script
    assert f"const CAMERA_INTRO =\n  {json.dumps(CAMERA_INTRO)};" in script
    assert f"const PHOTO_END = {json.dumps(PHOTO_END)};" in script
    assert "const PHOTO_INTROS = [PHOTO_INTRO, CAMERA_INTRO];" in script
    assert "nextPhoto(rest)" in function_body(script, "photoParts")


def test_the_take_over_dialog_answers_while_the_press_is_handled():
    """The dialog's confirm button submits its form, and the yes comes from that
    submit, within the press, so that the call starts as if Call had been pressed
    (the headset's sounds need that); the offer then asks the server to take the
    running call over."""
    with client() as c:
        page, script = c.get("/").text, c.get("/app.js").text
    dialog = page.split('id="take-over-dialog"')[1].split("</dialog>")[0]
    assert '<form method="dialog"' in dialog
    assert 'type="submit"' in dialog
    ask = function_body(script, "confirmTakeOver")
    assert 'addEventListener("submit"' in ask
    # Asking comes before the call, whose first wait still follows the sounds.
    assert "await " not in function_body(script, "call").split("prepareCues();")[0]
    assert "call(true)" in function_body(script, "pressCall")
    assert "take_over: takeOver" in script


# -- Settings: a list of sections, beside the section shown or (on a phone) before it


class Tree(HTMLParser):
    """Each element of the page with an id: its tag, its attributes and the ids of the
    elements it is in, outermost first."""

    VOID = {"input", "img", "meta", "link", "br", "source", "path", "circle", "rect"}

    def __init__(self) -> None:
        super().__init__()
        self.open: list[tuple[str, str | None]] = []
        self.elements: dict[str, dict] = {}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            within = [i for _, i in self.open if i]
            self.elements[attributes["id"]] = {"tag": tag, "attrs": attributes, "within": within}
        if tag not in self.VOID:
            self.open.append((tag, attributes.get("id")))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.open.pop()

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        while self.open:
            if self.open.pop()[0] == tag:
                break


def page_elements() -> dict[str, dict]:
    with client() as c:
        page = c.get("/").text
    tree = Tree()
    tree.feed(page)
    return tree.elements


# What each section holds, in this order (the ids of its controls).
SECTIONS = {
    "prompt": [
        "saved-prompt",
        "system-prompt",
        "update-prompt",
        "save-new-prompt",
        "rename-prompt",
        "delete-prompt",
        "prompt-name",
        "save-name",
        "cancel-name",
    ],
    "model": ["change-model", "context-size", "keep-alive", "reasoning"],
    "photos": [
        "photo-model",
        "photo-reasoning",
        "photo-keep-alive",
        "photo-prompt",
        "reset-photo-prompt",
        "photo-wording",
        "reset-photo-wording",
        "camera-wording",
        "reset-camera-wording",
    ],
    "voice": [
        "voice-server",
        "voice",
        "expressions",
        "sound-tags",
        "sound-tag-prompt",
        "reset-sound-tags",
    ],
    "listening": [
        "stt-engine",
        "noise-filter",
        "vad-stop",
        "vad-level",
        "auto-gain",
        "headset-mute",
    ],
    "silence": ["silence-timeout", "silence-message", "reset-silence-message"],
    "random": [
        "random-on",
        "random-placement",
        "add-group",
        "group-back",
        "group-name",
        "group-chance",
        "add-message",
        "group-enabled",
        "remove-group",
        "save-group",
    ],
    "compaction": [
        "compact-now",
        "compaction",
        "compaction-keep",
        "compaction-prompt",
        "reset-compaction-prompt",
    ],
    "sessions": ["name-sessions"],
    "tools": [
        "tools-on",
        "add-tool",
        "tool-back",
        "tool-name",
        "tool-description",
        "tool-method",
        "tool-url",
        "add-parameter",
        "add-header",
        "tool-enabled",
        "try-tool",
        "remove-tool",
        "save-tool",
    ],
    "memory": ["unload-models", "refresh-memory"],
}


def test_every_section_has_a_row_and_a_panel_in_order():
    elements = page_elements()
    rows = [i for i, e in elements.items() if "settings-tab" in e["attrs"].get("class", "").split()]
    assert [elements[i]["attrs"]["data-section"] for i in rows] == list(SECTIONS)
    tablist = elements["settings-tabs"]["attrs"]
    assert tablist["role"] == "tablist" and tablist["aria-orientation"] == "vertical"
    for i in rows:
        row = elements[i]["attrs"]
        name = row["data-section"]
        assert i == f"tab-{name}" and row["role"] == "tab", i
        assert row["aria-controls"] == f"panel-{name}"
        # The state line the phone's list shows under the name.
        assert elements[f"tab-{name}-state"]["within"][-1] == i
        panel = elements[f"panel-{name}"]
        assert panel["attrs"]["role"] == "tabpanel"
        assert panel["attrs"]["aria-labelledby"] == i
        assert panel["within"][-1] == "settings"
    # Only the first is selected and in the Tab order before a script runs.
    selected = [i for i in rows if elements[i]["attrs"]["aria-selected"] == "true"]
    assert selected == ["tab-prompt"]
    assert [i for i in rows if elements[i]["attrs"]["tabindex"] == "0"] == ["tab-prompt"]
    shown = [name for name in SECTIONS if "hidden" not in elements[f"panel-{name}"]["attrs"]]
    assert shown == ["prompt"]


def test_every_section_s_row_has_one_icon_for_decoration():
    """An icon before the name, drawn as the page's other icons (24 units, a stroke
    of 2 in the text's colour), hidden from screen readers and never focused, so a
    row's name is its text alone."""
    with client() as c:
        page = c.get("/").text
    for name in SECTIONS:
        row = page.split(f'<button id="tab-{name}"', 1)[1].split("</button>", 1)[0]
        icons = re.findall(r"<svg\b[^>]*>", row)
        assert len(icons) == 1, name
        icon = icons[0]
        for attribute in (
            'class="settings-tab-icon"',
            'viewBox="0 0 24 24"',
            'width="20"',
            'height="20"',
            'aria-hidden="true"',
            'focusable="false"',
            'fill="none"',
            'stroke="currentColor"',
            'stroke-width="2"',
        ):
            assert attribute in icon, (name, attribute)
        # Shapes only: no text, no link, nothing fetched.
        drawing = row.split(icon, 1)[1].split("</svg>", 1)[0]
        assert re.fullmatch(r"(\s*<(path|rect|circle) [^<>]*/>)+\s*", drawing), name
        assert row.index("</svg>") < row.index('class="settings-tab-name"')


def test_every_field_sits_in_exactly_one_section():
    elements = page_elements()
    panels = {f"panel-{name}" for name in SECTIONS}
    controls = {
        i: e
        for i, e in elements.items()
        if e["tag"] in ("input", "select", "textarea", "button") and "settings" in e["within"]
    }
    outside = {"settings-back", "close-settings"} | {f"tab-{name}" for name in SECTIONS}
    for i, e in controls.items():
        sections = [w for w in e["within"] if w in panels]
        if i in outside:
            assert not sections, i
        else:
            assert len(sections) == 1, (i, sections)
    for name, ids in SECTIONS.items():
        found = [i for i, e in controls.items() if f"panel-{name}" in e["within"]]
        assert found == ids, name


def test_the_places_that_open_settings_name_sections_that_exist():
    script = (Path(__file__).parent.parent / "src/voicedm/static/app.js").read_text()
    named = re.findall(r'openSettingsAt\("(\w+)"\)', script)
    assert named, "no entry point found"
    assert set(named) <= set(SECTIONS)
    # The notice that no photo model is chosen leads to that choice.
    opened = function_body(script, "openPhotoSettings")
    assert 'openSettingsAt("photos")' in opened and "els.photoModel.focus()" in opened
    # Nothing else shows a section by name past them.
    shown = re.findall(r'showSection\("(\w+)"\)', script)
    assert set(shown) <= set(SECTIONS)


def test_a_section_is_left_as_a_field_is_and_kept_for_the_next_time():
    script = (Path(__file__).parent.parent / "src/voicedm/static/app.js").read_text()
    leave = function_body(script, "leaveSection")
    # Each text stored when left, under the section it is in.
    for name, save in [
        ("prompt", "savePrompt()"),
        ("voice", "soundTagText.save()"),
        ("silence", "silenceText.save()"),
        ("photos", "savePhotoTexts()"),
        ("compaction", "compactionText.save()"),
    ]:
        assert f'if (name === "{name}") {save};' in leave
    for name in ("pickSection", "backToSections"):
        assert "leaveSection(" in function_body(script, name)
    # Remembered under the key the tabs used, old tab names mapped to their section.
    assert 'const SETTINGS_SECTION_KEY = "voicedm-settings-tab";' in script
    old = re.search(r"const OLD_SECTIONS = \{(.*?)\};", script).group(1)
    assert set(re.findall(r': "(\w+)"', old)) <= set(SECTIONS)
    # The figures of Server memory are read only while it, or Model (for the notice
    # of a model that did not fit on the graphics card), is in sight.
    assert 'return sectionInSight("memory") || sectionInSight("model");' in function_body(
        script, "memoryShown"
    )


# -- the camera view (taking a photo itself needs a camera; see docs/plan.md, Photos)


def test_the_photo_button_opens_the_camera_view_and_no_file_picker():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    assert 'type="file"' not in page and "photoInput" not in script
    button = page.split('<button id="send-photo"', 1)[1].split(">", 1)[0]
    assert 'aria-controls="camera-dialog"' in button
    dialog = page.split('<dialog id="camera-dialog"', 1)[1].split("</dialog>", 1)[0]
    video = dialog.split("<video", 1)[1].split(">", 1)[0]
    # Inline on iOS, and silent: the camera's track has no sound anyway.
    assert "playsinline" in video and "muted" in video and "autoplay" in video
    for part in ('id="take-photo"', 'id="switch-camera"', 'id="close-camera"', 'id="camera-note"'):
        assert part in dialog
    assert "openCamera();" in function_body(script, "pickPhoto")


def test_the_camera_asks_for_video_alone_and_leaves_the_call_alone():
    with client() as c:
        script = c.get("/app.js").text
    start = function_body(script, "startCamera")
    assert "getUserMedia({ video, audio: false })" in start
    assert 'facingMode: { ideal: "environment" }' in start
    # Nothing of the call: its microphone, its peer connection.
    for name in ("startCamera", "stopCamera", "switchCamera", "takePhoto", "closeCamera"):
        body = function_body(script, name)
        assert "state.pc" not in body and "state.mic" not in body, name
    # The microphone is asked for by the call and, only if it was lost, again.
    asked = re.findall(r"getUserMedia\(\{([^}]*)\}\)", script)
    assert sorted(asked) == sorted(
        [" audio: micAudio() ", " audio: micAudio() ", " video, audio: false "]
    )
    recover = function_body(script, "recoverMic")
    assert "replaceTrack(track)" in recover and "applyMute()" in recover


def test_the_camera_is_on_only_while_the_view_is_open_and_in_sight():
    with client() as c:
        script = c.get("/app.js").text
    stop = function_body(script, "stopCamera")
    assert "track.stop()" in stop and "srcObject = null" in stop
    assert "stopCamera(camera)" in function_body(script, "closeCamera")
    # Taking the photo lets the camera go before the picture is sent (but not in
    # continuous mode, where the view stays open).
    take = function_body(script, "shoot")
    assert (
        take.index("cameraFrame(video, ") < take.index("closeCamera()") < take.index("sendPhoto(")
    )
    assert "if (state.camera) shoot(state.camera);" in function_body(script, "takePhoto")
    assert "closeCamera();" in function_body(script, "endCall")
    visibility = function_body(script, "cameraVisibility")
    assert "document.hidden" in visibility and "stopCamera(camera)" in visibility
    for listener in (
        'els.cameraDialog.addEventListener("close", closeCamera)',
        'document.addEventListener("visibilitychange", cameraVisibility)',
        'window.addEventListener("pagehide", closeCamera)',
    ):
        assert listener in script
    # A late camera (closed, or out of sight, meanwhile) is let go at once.
    start = function_body(script, "startCamera")
    assert "camera.request !== request || document.hidden" in start


def test_the_camera_switch_says_where_it_goes():
    with client() as c:
        script = c.get("/app.js").text
    render = function_body(script, "renderSwitch")
    for label in ('"Switch to the front camera"', '"Switch to the back camera"'):
        assert label in render
    assert "Switch to the next camera (this is ${at + 1} of ${count})" in render
    assert 'els.switchCamera.setAttribute("aria-label", label)' in render
    assert "renderSwitch(camera)" in function_body(script, "listCameras")


def test_the_camera_zooms_itself_where_it_can_else_the_photo_is_cut_to_the_view():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
        style = c.get("/style.css").text
    dialog = page.split('<dialog id="camera-dialog"', 1)[1].split("</dialog>", 1)[0]
    zoom = dialog.split('<div id="camera-zoom"', 1)[1].split("</div>", 1)[0]
    # Without a pinch: − and +, and a slider a keyboard moves, each named.
    assert re.search(r'<button id="zoom-out" type="button"[^>]*aria-label="Zoom out"', zoom)
    assert re.search(r'<button id="zoom-in" type="button"[^>]*aria-label="Zoom in"', zoom)
    assert re.search(r'<input id="zoom-level" type="range"[^>]*aria-label="Zoom"', zoom)
    assert '<output id="zoom-factor"' in zoom
    render = function_body(script, "renderZoom")
    assert 'els.zoomLevel.setAttribute("aria-valuetext", text)' in render
    assert "els.zoomFactor.textContent = text" in render
    # The camera's own zoom where the track offers it, within its range and steps.
    own = function_body(script, "cameraZoom")
    assert "track.getCapabilities?.().zoom" in own
    assert "track.applyConstraints({ advanced: [{ zoom: zoom.value }] })" in function_body(
        script, "applyCameraZoom"
    )
    # Else digital: the view scaled, and the photo cut to what it shows, then scaled
    # to the long side.
    assert "transform: scale(var(--zoom, 1))" in style
    frame = function_body(script, "cameraFrame")
    assert frame.index("shownPart(video, zoom)") < frame.index("PHOTO_SIDE")
    assert "cameraFrame(video, digitalZoom(camera))" in function_body(script, "shoot")
    assert "if (zoom <= 1) return { x: 0, y: 0, width, height };" in function_body(
        script, "shownPart"
    )
    # Pinch on the picture, not on the page.
    assert 'els.cameraView.addEventListener("pointerdown", pinchDown)' in script
    assert "touch-action: none" in style.split(".camera-view {", 1)[1].split("}", 1)[0]
    # It starts over with each camera: when the view opens and on a switch.
    assert "camera.zoom = null;" in function_body(script, "stopCamera")
    assert "camera.zoom = cameraZoom(track);" in function_body(script, "startCamera")


# -- continuous photos: one taken by itself each time the bot has answered


def test_continuous_mode_is_a_switch_in_the_camera_view_that_starts_off():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    dialog = page.split('<dialog id="camera-dialog"', 1)[1].split("</dialog>", 1)[0]
    switch = dialog.split('<input id="continuous-photos"', 1)[1].split(">", 1)[0]
    assert 'type="checkbox"' in switch and 'role="switch"' in switch
    assert "checked" not in switch.replace('role="switch"', "")
    assert 'aria-describedby="continuous-state"' in switch
    assert '<p id="continuous-state"' in dialog
    opened = function_body(script, "openCamera")
    assert "continuous: null," in opened and "els.continuousPhotos.checked = false;" in opened
    assert "els.continuousPhotos.checked = false;" in function_body(script, "closeCamera")
    # It says what it does now.
    render = function_body(script, "renderCamera")
    assert "els.continuousState.textContent = `Continuous · ${CONTINUOUS_STATES[now]}`" in render


def test_continuous_mode_takes_the_next_photo_when_a_reply_has_ended():
    with client() as c:
        script = c.get("/app.js").text
    # The page's signal that the bot went quiet after a reply, and a turn that ended
    # without one (speech without words, with no reply to go on).
    listening = function_body(script, "scheduleListening")
    assert listening.index('setCallState("listening")') < listening.index("replyEnded()")
    unheard = script.split('case "unheard":', 1)[1].split("break;\n    case", 1)[0]
    assert "replyEnded();" in unheard.split("} else {", 1)[1]
    assert "auto.due = true;" in function_body(script, "replyEnded")
    # Never two photos at once, never over the bot's reply, and not while the call
    # reconnects, the camera is off or another dialog covers the view.
    wait = function_body(script, "continuousWait")
    for part in (
        "state.describing",
        "!canType()",
        '["thinking", "speaking"].includes(state.callState) || replyInProgress()',
        "otherDialogOpen()",
        "document.hidden || !camera.stream",
    ):
        assert part in wait, part
    tick = function_body(script, "continuousTick")
    assert "if (auto?.due && !continuousWait()) shoot(camera, { continuous: true });" in tick
    # A reply that ended while a photo was described does not make another one due.
    sent = function_body(script, "sendPhoto")
    assert "state.camera.continuous.due = false" in sent
    assert "`/api/sessions/${call.sessionId}/photos${query}`" in sent
    # The first photo of a run goes as one the person took.
    assert "const wording = continuous && Boolean(auto?.seen);" in function_body(script, "shoot")


def test_continuous_mode_stops_rather_than_trying_again():
    with client() as c:
        script = c.get("/app.js").text
    sent = function_body(script, "sendPhoto")
    catch = sent.split("} catch (err) {", 1)[1]
    assert "stopContinuous(`the photo was not described. ${err.message}`)" in catch
    error = script.split('case "error":\n      setNotice(`call-${data.service}`', 1)[1]
    error = error.split("break;", 1)[0]
    assert 'if (data.service === "llm") stopContinuous("the bot could not answer.");' in error
    assert "showCameraNote(`Continuous photos stopped: ${why}`)" in function_body(
        script, "stopContinuous"
    )


def test_the_pictures_kept_for_the_dialog_are_bounded():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    kept = int(re.search(r"const KEPT_PICTURES = (\d+);", script).group(1))
    note = page.split('<p id="photo-dialog-note"', 1)[1].split("</p>", 1)[0]
    assert f"last {kept} pictures" in " ".join(note.split())
    assert "keepPicture(preview);" in function_body(script, "sendPhoto")
    keep = function_body(script, "keepPicture")
    assert "while (state.photoPictures.length > KEPT_PICTURES)" in keep
    drop = function_body(script, "dropPicture")
    assert "URL.revokeObjectURL(url)" in drop and "image.replaceWith(photoSign())" in drop


def test_a_photo_in_the_owner_s_wording_is_shown_as_a_photo_in_the_transcript():
    """The call says how a photo on its way is shown before its text comes through
    the pipeline; the page shows it so, and then finds the photo as in a stored
    message."""
    root = Path(__file__).parent.parent / "src/voicedm"
    script = (root / "static/app.js").read_text()
    bot = (root / "bot.py").read_text()
    typed = bot.split("async def type_text(", 1)[1].split("\n\n", 1)[0]
    told = typed.index('send({"type": "shown-as", "text": text, "shown": shown})')
    assert told < typed.index("await typed.send(text)")
    assert "recorder.expect(text, kind, shown)" in typed
    on_message = function_body(script, "onAppMessage")
    assert 'case "shown-as":' in on_message and "state.live?.shownAs.push(" in on_message
    add = function_body(script, "addUserText")
    assert add.index("text = shownText(text);") < add.index("nextPhoto(text)")
    assert "shownAs: []" in function_body(script, "newLive")
    # Each once, so a second photo with the same words is shown too.
    assert "live.shownAs.splice(" in function_body(script, "shownText")


def test_the_wordings_the_bot_gets_are_photo_texts_beside_the_prompt():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text

    def hint(field_id: str) -> str:
        found = re.search(rf'<small id="{field_id}-hint"[^>]*>(.*?)</small>', page, re.S)
        return " ".join(found.group(1).split())

    for key, field_id, length in [
        ("prompt", "photo-prompt", PHOTO_PROMPT_LENGTH),
        ("wording", "photo-wording", PHOTO_WORDING_LENGTH),
        ("camera_wording", "camera-wording", PHOTO_WORDING_LENGTH),
    ]:
        assert re.search(rf'<textarea id="{field_id}" [^>]*maxlength="{length}"', page)
        assert f'key: "{key}",' in script
        assert f'id="reset-{field_id}"' in page
    told = hint("photo-wording")
    for words in (
        "goes to the bot, the model you talk with, not to the photo model",
        "put where {description} is, which must be in it once",
        "applies from the next photo",
    ):
        assert words in told, words
    assert "for each photo after the first: the first one of a run goes with the text above" in (
        hint("camera-wording")
    )
    # Shown, stored and reset as the prompt always was, all three alike.
    assert "for (const text of PHOTO_TEXTS) text.show(photo);" in function_body(
        script, "renderPhotoSettings"
    )
    assert 'els.settings.addEventListener("close", savePhotoTexts);' in script
    made = function_body(script, "photoText")
    assert "patchPhotoSettings({ [key]: typed })" in made
    assert "patchPhotoSettings({ [key]: null })" in made


def test_the_photo_model_keep_alive_is_offered_as_the_server_takes_it():
    with client() as c:
        page = c.get("/").text
    field = page.split('<select id="photo-keep-alive"', 1)[1].split("</select>", 1)[0]
    values = [int(v) for v in re.findall(r'<option value="(-?\d+)"', field)]
    assert values == list(PHOTO_KEEP_ALIVES)
    assert re.search(r'<option value="300"[^>]*>5 minutes<', field)


def test_the_photo_model_s_reasoning_is_offered_as_the_chat_s():
    """The same three choices, in the same words, as the chat model's Reasoning."""
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text

    def options(select_id: str) -> list[tuple[str, str]]:
        field = page.split(f'<select id="{select_id}"', 1)[1].split("</select>", 1)[0]
        return re.findall(r'<option value="([^"]*)">([^<]*)<', field)

    assert options("photo-reasoning") == options("reasoning")
    assert [value for value, _ in options("photo-reasoning")] == list(REASONINGS)
    assert "patchPhotoSettings({ reasoning: els.photoReasoning.value })" in script
    assert "els.photoReasoning.value = photo.reasoning;" in function_body(
        script, "renderPhotoSettings"
    )


# -- a photo in the transcript: one small item; its description in a dialog


def test_a_photo_in_the_transcript_is_a_button_without_its_description():
    with client() as c:
        script = c.get("/app.js").text
    node = function_body(script, "photoNode")
    assert 'el("button", "photo-item")' in node and 'button.type = "button"' in node
    assert "openPhotoDialog(item)" in node
    # The description is kept on the item for the dialog, never written into it.
    assert not re.search(r"el\([^)]*description", node)
    assert "textContent" not in node
    state_ = function_body(script, "setPhotoState")
    assert '"Photo: read the description"' in state_ and '"Looking at the photo…"' in state_
    assert "item.dataset.description = text" in state_
    assert 'button.disabled = kind !== "described"' in state_
    # A failure keeps its reason in sight.
    assert 'el("p", "photo-reason", text)' in state_
    described = function_body(script, "showDescribed")
    assert 'setPhotoState(node, "described", description)' in described
    assert "textContent = description" not in described


def test_the_photo_dialog_shows_the_picture_if_kept_and_the_description():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    dialog = page.split('<dialog id="photo-dialog"', 1)[1].split("</dialog>", 1)[0]
    for part in ('id="close-photo"', 'id="photo-dialog-image"', 'id="photo-dialog-text"'):
        assert part in dialog
    opened = function_body(script, "openPhotoDialog")
    assert "els.photoDialogText.textContent = description" in opened
    assert "els.photoDialogImage.hidden = !thumb" in opened
    assert "els.photoDialogNote.hidden = Boolean(thumb)" in opened
    assert "els.photoDialog.showModal()" in opened
    # Close, and a press on the backdrop (Escape is the dialog's own).
    assert 'els.closePhoto.addEventListener("click", () => els.photoDialog.close())' in script
    assert "photoPressedOutside && event.target === els.photoDialog" in script


def test_a_photo_taken_while_the_bot_speaks_leaves_its_reply_going():
    """The call interrupts the reply only when the description arrives."""
    with client() as c:
        script = c.get("/app.js").text
    assert "finishBotReply" not in function_body(script, "sendPhoto")
    assert "if (live.bot) finishBotReply(false);" in function_body(script, "addPhotoText")


# -- noise suppression on the server (Listening) --


def test_noise_suppression_shows_as_unavailable_where_the_server_has_none():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    listening = page.split('<div id="panel-listening"', 1)[1].split('<div id="panel-', 1)[0]
    assert 'id="noise-filter" type="checkbox"' in listening
    render = function_body(script, "renderNoiseFilter")
    # Offered as the health check says, and off and not to be ticked where it is not.
    assert "state.health?.noise_filter" in render
    assert "els.noiseFilter.disabled = !available" in render
    assert "els.noiseFilter.checked = available && s.noise_filter" in render
    # Rendered with the settings and again when the health check comes in.
    assert "renderNoiseFilter(s)" in function_body(script, "renderSettings")
    assert "renderNoiseFilter(state.session)" in script


def test_noise_suppression_is_stored_and_said_to_apply_at_once():
    with client() as c:
        script = c.get("/app.js").text
    assert "patchSession({ noise_filter: els.noiseFilter.checked })" in script
    assert 'if ("noise_filter" in changes) when = "now";' in function_body(script, "patchSession")


# -- speech detection level (Listening) --


def test_the_speech_detection_levels_are_offered_with_what_each_ignores():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    listening = page.split('<div id="panel-listening"', 1)[1].split('<div id="panel-', 1)[0]
    # Right after the pause, with the server's levels in order, the default first.
    assert listening.index('id="vad-stop"') < listening.index('id="vad-level"')
    options = listening.split('id="vad-level"', 1)[1].split("</select>", 1)[0]
    assert re.findall(r'<option value="(\w+)"', options) == list(VAD_LEVELS)
    assert "(default)" in options.split("</option>", 1)[0]
    # Each level has its own hint, shown for the session's level.
    hints = script.split("const VAD_LEVEL_HINTS = {", 1)[1].split("};", 1)[0]
    assert re.findall(r"^  (\w+):$", hints, re.M) == list(VAD_LEVELS)
    render = function_body(script, "renderSettings")
    assert "els.vadLevel.value = s.vad_level;" in render
    assert "VAD_LEVEL_HINTS[s.vad_level]" in render


def test_the_speech_detection_level_is_stored_and_applies_from_the_next_speech():
    with client() as c:
        script = c.get("/app.js").text
    assert "patchSession({ vad_level: els.vadLevel.value })" in script
    body = function_body(script, "patchSession")
    assert 'if ("vad_level" in changes) when = "from the next thing you say";' in body


# -- automatic microphone level (Listening; a setting of the browser) --


def test_automatic_microphone_level_is_on_until_turned_off_in_this_browser():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    listening = page.split('<div id="panel-listening"', 1)[1].split('<div id="panel-', 1)[0]
    field = listening.split('<input id="auto-gain"', 1)[1].split("</label>", 1)[0]
    tag = field.split(">", 1)[0]
    assert 'type="checkbox"' in tag and "checked" in tag
    text = " ".join(field.split(">", 1)[1].split())
    assert "Automatic microphone level" in text and "this browser only" in text
    # Kept in the browser, stored only when off; read before anything opens the mic.
    assert 'const AUTO_GAIN_KEY = "voicedm-auto-gain";' in script
    assert 'localStorage.getItem(AUTO_GAIN_KEY) !== "off"' in function_body(
        script, "storedAutoGain"
    )
    assert "autoGain.on = storedAutoGain();" in script
    assert 'els.autoGain.addEventListener("change", () => setAutoGain(els.autoGain.checked));' in (
        script
    )


def test_every_microphone_the_page_opens_asks_for_the_set_level():
    with client() as c:
        script = c.get("/app.js").text
    assert "MIC_AUDIO" not in script
    assert "autoGainControl: autoGain.on" in function_body(script, "micAudio")
    for name in ("call", "recoverMic"):
        assert "getUserMedia({ audio: micAudio() })" in function_body(script, name), name
    # The camera asks for video alone, so no other place opens a microphone.
    assert script.count("getUserMedia(") == 3
    # Muting only switches the track, and leaves the level alone.
    assert "applyConstraints" not in function_body(script, "applyMute")


def test_a_change_during_a_call_is_applied_where_the_browser_can_else_said_to_wait():
    with client() as c:
        script = c.get("/app.js").text
    body = function_body(script, "setAutoGain")
    assert "await track.applyConstraints(micAudio());" in body
    assert "track.getSettings().autoGainControl === on" in body
    assert "applies now" in body and "applies from the next call" in body


def test_the_stricter_detection_levels_point_to_the_microphone_level():
    with client() as c:
        script = c.get("/app.js").text
    hints = script.split("const VAD_LEVEL_HINTS = {", 1)[1].split("};", 1)[0]
    texts = dict(re.findall(r"^  (\w+):\n(.*?)(?=^  \w+:|\Z)", hints, re.M | re.S))
    assert list(texts) == ["normal", "lower", "lowest"]
    assert "Automatic microphone" not in texts["normal"]
    assert "Automatic microphone " in texts["lower"] and "Automatic microphone" in texts["lowest"]


# -- the voice server (Voice) --


def test_the_voice_server_is_chosen_above_the_voice_only_when_there_are_several():
    with client() as c:
        page = c.get("/").text
        script = c.get("/app.js").text
    voice = page.split('<div id="panel-voice"', 1)[1].split('<div id="panel-', 1)[0]
    assert voice.index('id="voice-server"') < voice.index('id="voice"')
    assert '<div id="voice-server-field" class="wide size-field" hidden>' in voice
    render = function_body(script, "renderVoiceServer")
    assert "els.voiceServerField.hidden = names.length < 2;" in render
    # Named and marked down as the Ollama servers are in the model screen.
    assert "`${label} (not reachable)`" in render
    assert "`${label} (not reachable)`" in function_body(script, "renderModelScreen")
    assert "hostLabel(name, voiceServers())" in function_body(script, "voiceServerLabel")
    assert "hostLabel(name, servers())" in function_body(script, "serverLabel")
    # The servers come from the health check, which does not ask them anything.
    assert "state.health?.chatterbox_servers" in function_body(script, "voiceServers")
    assert "renderVoiceServer(s)" in function_body(script, "renderSettings")


def test_only_the_session_s_voice_server_is_asked_for_its_voices():
    with client() as c:
        script = c.get("/app.js").text
    load = function_body(script, "loadVoices")
    assert "sessionVoiceServer(state.session)" in load
    assert "`?server=${encodeURIComponent(server)}`" in load
    assert "/api/voices${query}" in load
    # A list of another server is not shown as the session's.
    assert "state.voicesServer === sessionVoiceServer(session)" in function_body(
        script, "voicesOfSession"
    )
    # A server whose voices could not be listed is marked; one that answers is not.
    assert "state.voiceServersDown.add(server)" in load
    assert "state.voiceServersDown.delete(server)" in load


def test_a_voice_server_picked_says_when_the_voice_changed_and_applies_from_the_next_reply():
    with client() as c:
        script = c.get("/app.js").text
    choose = function_body(script, "chooseVoiceServer")
    assert "patchSession({ chatterbox_server: server })" in choose
    assert "state.session.voice !== before" in choose
    assert "so this session now speaks with" in choose
    assert "await loadVoices();" in choose
    assert "chooseVoiceServer(els.voiceServer.value)" in script
    body = function_body(script, "patchSession")
    assert 'if ("chatterbox_server" in changes) when = "from the next reply";' in body
    # A session whose server was removed says which one it speaks with instead.
    assert "is no longer configured, so it speaks with" in function_body(
        script, "renderVoiceServer"
    )


def test_the_settings_button_names_the_voice_server_when_there_are_several():
    with client() as c:
        script = c.get("/app.js").text
    assert "voiceLabel(s)" in function_body(script, "renderSettings")
    assert "lines.voice = voiceLabel(s);" in function_body(script, "renderSectionStates")
    assert "voiceServerLabel(sessionVoiceServer(session))" in function_body(script, "voiceLabel")


# -- the context size and its Max --


def test_max_is_offered_after_the_fixed_context_sizes():
    with client() as c:
        page = c.get("/").text
    field = page.split('<select id="context-size"', 1)[1].split("</select>", 1)[0]
    values = [int(v) for v in re.findall(r'<option value="(-?\d+)"', field)]
    assert values == [*CONTEXT_SIZES, CONTEXT_MAX]
    assert f'<option value="{CONTEXT_MAX}">Max</option>' in field
    assert 'aria-describedby="context-hint context-memory"' in page
    model = page.split('<div id="panel-model"', 1)[1].split('<div id="panel-', 1)[0]
    assert '<p id="context-memory" class="context-memory" role="status"></p>' in model


def test_max_shows_the_number_it_comes_to_and_what_it_costs():
    with client() as c:
        script = c.get("/app.js").text
    assert f"const CONTEXT_MAX = {CONTEXT_MAX};" in script
    refresh = function_body(script, "refreshContext")
    assert "`/api/sessions/${s.id}/context`" in refresh
    # Asked again when the session, its model or server, its choice or the call changed.
    key = function_body(script, "contextKey")
    assert "[s.id, sessionServer(s), s.model, s.context_size, inCall()]" in key
    assert "refreshContext();" in function_body(script, "renderSettings")
    assert 'if (sectionInSight("model")) refreshContext(true);' in function_body(
        script, "watchMemory"
    )
    render = function_body(script, "renderContext")
    assert "`Max (${tokenCount(info.limit)} tokens)`" in render
    assert "`Max (not found, ${shortTokens(info.tokens)} used)`" in render
    assert "parts.push(info.problem);" in render
    assert "parts.push(MAX_MEMORY);" in render
    # The cost in plain words: memory whether used or not, the graphics card, the CPU.
    memory = script.split("const MAX_MEMORY =", 1)[1].split(";", 1)[0]
    for words in (
        "whether the conversation fills it",
        "graphics card",
        "on the CPU",
        "much slower",
        'does " +\n  "not load',
    ):
        assert words in memory, words
    assert "lines.model = `${shortModel(shownModel(s).name)} · ${contextLabel(s)}`;" in (
        function_body(script, "renderSectionStates")
    )
    assert "patchSession({ context_size: Number(els.contextSize.value) })" in script


def test_a_model_not_wholly_on_the_graphics_card_is_shown_beside_the_context_size():
    """From the readings of Server memory, whatever the context size."""
    with client() as c:
        script = c.get("/app.js").text
    notice = function_body(script, "renderContextMemory")
    assert "e.server === sessionServer(s)" in notice
    assert "loaded.name === s.model" in notice
    assert "m.vram < m.size" in notice
    assert "Math.floor((m.vram / m.size) * 100)" in notice
    assert "memoryPlace(m.size, m.vram)" in notice
    assert "none of it on a graphics" in notice
    assert "context_size" not in notice  # for any size, not only Max
    assert "renderContextMemory();" in function_body(script, "refreshMemory")


# -- Tools: a list with a switch each and one for all, a screen to edit one, Try it,
# and a call of one in the transcript (the requests themselves: test_tools.py)


def tools_panel() -> str:
    with client() as c:
        page = c.get("/").text
    return page.split('<div id="panel-tools"', 1)[1].split('<div id="panel-memory"', 1)[0]


def editor_method(script: str, name: str) -> str:
    """One of the methods that the screens to edit a tool and a group share."""
    editor = function_body(script, "sectionEditor")
    return re.split(rf"\n    (?:async )?{name}\(", editor)[1].split("\n    },\n", 1)[0]


def page_script() -> str:
    with client() as c:
        return c.get("/app.js").text


def test_the_tools_section_has_one_switch_for_all_a_list_and_a_screen_to_edit_one():
    panel = tools_panel()
    elements = page_elements()
    switch = elements["tools-on"]["attrs"]
    assert switch["type"] == "checkbox" and switch["role"] == "switch"
    # The list first; a tool's screen is hidden until one is chosen, with its own Back.
    assert "hidden" in elements["tool-editor"]["attrs"]
    assert "hidden" not in elements["tools-list-view"]["attrs"]
    assert panel.index('id="tool-list"') < panel.index('id="add-tool"')
    assert "tool-editor" in elements["tool-back"]["within"]
    assert elements["tool-back"]["attrs"]["aria-label"] == "Back to the tools"
    # An empty list says what a tool is; the notes say what a change costs and that
    # an answer is read like any text.
    text = " ".join(panel.split())
    assert "No tools yet. A tool is one web request the model can make" in text
    assert "makes the next reply read the whole conversation again, once" in text
    assert "The model reads a tool's answer like anything else it is told" in text
    assert "Tools are turned off on this server (VOICEDM_TOOLS)." in text
    # The methods the server takes, GET first.
    methods = re.findall(r"<option>(\w+)</option>", panel.split('id="tool-method"', 1)[1])
    assert methods[:5] == ["GET", "POST", "PUT", "PATCH", "DELETE"]


def test_each_tool_in_the_list_opens_its_screen_and_switches_at_once():
    script = page_script()
    assert "return listRow(toolEditor, tool, {" in function_body(script, "toolRow")
    assert "onSwitch: switchTool," in function_body(script, "toolRow")
    row = function_body(script, "listRow")
    assert 'el("button", "tool-open")' in row and "editor.open(item.id)" in row
    assert 'toggle.setAttribute("role", "switch")' in row
    assert 'toggle.setAttribute("aria-label", `Use ${item.name}`)' in row
    assert "onSwitch(item, toggle.checked)" in row
    switch = function_body(script, "switchTool")
    assert 'api("PATCH", `/api/tools/${tool.id}`, { enabled: on })' in switch
    assert 'api("PATCH", "/api/app-settings", { tools: on })' in function_body(script, "setToolsOn")
    # The phone's list says how many are on, or that they are off.
    line = function_body(script, "toolsStateLine")
    for words in ('"Off on this server"', '"Off"', '"None"', "`${on} on`"):
        assert words in line
    assert "lines.tools = toolsStateLine();" in function_body(script, "renderSectionStates")
    # A model that lists its capabilities without tools gets none, and the page says so.
    note = function_body(script, "renderToolsModelNote")
    assert 'model.capabilities.includes("tools")' in note and "cannot use tools" in note


def test_a_screen_to_edit_a_tool_or_a_group_never_loses_changes_silently():
    script = page_script()
    # One implementation for both.
    for name in ("toolEditor", "groupEditor"):
        assert f"const {name} = sectionEditor({{" in script
    editor = function_body(script, "sectionEditor")
    question = editor_method(script, "mayDrop")
    assert "if (!editor.changed()) return true;" in question and "confirmAction(" in question
    assert '"Discard changes"' in question and '"Keep editing"' in question
    assert "await editor.mayDrop()" in editor_method(script, "leave")
    # Back, and Escape in Settings, both go through it; leaving the page asks too.
    assert 'back.addEventListener("click", editor.leave);' in editor
    cancel = script.split('els.settings.addEventListener("cancel"', 1)[1].split("\n});", 1)[0]
    assert "editorShown() && sectionInSight(state.settingsSection)" in cancel
    assert "editorShown().leave();" in cancel
    assert "if (editorChanged()) event.preventDefault();" in script
    # Settings closes in one place, which asks first: for Done, a tap beside it, and
    # Escape from another section, where the changes are out of sight.
    close = function_body(script, "closeSettings")
    assert close.index("await editor.mayDrop()") < close.index("els.settings.close();")
    assert "openSettingsAt(editor.section)" in close
    assert script.count("els.settings.close()") == 1
    assert 'els.closeSettings.addEventListener("click", closeSettings);' in script
    assert "if (pressedOutside && event.target === els.settings) closeSettings();" in script
    assert (
        "} else if (editorChanged()) {\n    event.preventDefault();\n    closeSettings();" in cancel
    )
    # Closed by the browser all the same, it asks after.
    assert 'els.settings.addEventListener("close", settingsClosed);' in script
    assert "if (editorChanged()) await closeSettings();" in function_body(script, "settingsClosed")
    # What is typed while a save is on its way keeps the screen open.
    save = editor_method(script, "store")
    assert save.index("edit.saved = JSON.stringify(sent);") < save.index("if (editor.changed()) {")
    # Another section shown keeps the screen as it was typed.
    for name in ("openSettings", "leaveSection"):
        assert not re.search(r"[eE]ditor\.(close|edit)\b", function_body(script, name))
    # One Back at a time on a phone.
    assert "els.settingsBack.hidden = !inSection || editorShown() !== undefined;" in function_body(
        script, "renderSettingsLayout"
    )
    # Removing asks first.
    remove = editor_method(script, "drop")
    assert "await confirmAction(" in remove and 'api("DELETE", `${path}/${edit.id}`)' in remove


def test_save_stays_in_sight_and_says_whether_there_is_something_to_save():
    with client() as c:
        page, style, script = c.get("/").text, c.get("/style.css").text, c.get("/app.js").text
    # Save alone in the bar, with its note: Remove is not beside it.
    bars = [bar.split("</div>", 1)[0] for bar in page.split('<div class="tool-bar">')[1:]]
    assert [re.findall(r'id="([\w-]+)"', bar) for bar in bars] == [
        ["group-note", "save-group"],
        ["tool-note", "save-tool"],
    ]
    assert all('type="submit" class="button call"' in bar for bar in bars)
    assert "position: sticky;" in style.split("\n.tool-bar {", 1)[1].split("}", 1)[0]
    assert '"Changes not saved"' in editor_method(script, "showNote")
    assert 'for (const type of ["input", "change", "click"]) form.addEventListener(' in script
    # Saved, it says whether the model can use the tool now.
    saved = function_body(script, "savedToolText")
    assert "if (!tool.enabled)" in saved and "if (state.toolsOn === false)" in saved


def test_a_tool_s_problems_show_at_their_fields():
    elements = page_elements()
    script = page_script()
    for field in ("tool-name", "tool-url"):
        slot = elements[field]["attrs"]["data-problem"]
        assert slot in elements and slot in elements[field]["attrs"]["aria-describedby"].split()
    row = function_body(script, "problemSlot")
    assert "input.dataset.problem = slot.id;" in row and '"aria-describedby", slot.id' in row
    # The page's rules for names are the server's; the server has the last word.
    from voicedm import tools

    problems = function_body(script, "toolProblems")
    assert f"/^{tools.NAME.pattern}$/" in problems
    assert f"/^{tools.HEADER_NAME.pattern}$/" in problems
    # Save goes to the first of them instead of asking the server.
    save = editor_method(script, "store")
    assert save.index("wrong.focus();") < save.index("await api(")
    # A line that comes in while a press is held would move what is pressed.
    assert "if (!edit || state.pressing) return;" in editor_method(script, "showProblems")
    # A parameter named in the URL can be added from there.
    assert "addParameters(missing)" in problems


# -- Random messages: a switch for all, where one goes, a list of groups with a switch
# each, a screen to edit one, and a random message in the transcript (the drawing and
# the requests themselves: test_random_messages.py)


def test_the_random_messages_section_has_one_switch_the_placement_and_the_groups():
    with client() as c:
        page = c.get("/").text
    panel = page.split('<div id="panel-random"', 1)[1].split('<div id="panel-compaction"', 1)[0]
    elements = page_elements()
    switch = elements["random-on"]["attrs"]
    # Off, and not to be pressed, until the server has said.
    assert switch["type"] == "checkbox" and switch["role"] == "switch" and "disabled" in switch
    options = panel.split('id="random-placement"', 1)[1].split("</select>", 1)[0]
    assert re.findall(r'<option value="(\w+)"', options) == ["before", "after"]
    assert "hidden" in elements["group-editor"]["attrs"]
    assert "hidden" not in elements["random-list-view"]["attrs"]
    assert panel.index('id="group-list"') < panel.index('id="add-group"')
    assert elements["group-back"]["attrs"]["aria-label"] == "Back to the groups"
    assert re.search(r'<p id="groups-loading" class="[^"]*">Loading the groups…</p>', page)
    script = page_script()
    assert "loadGroups();" in function_body(script, "openSettings")
    shown = function_body(script, "renderGroups")
    assert "els.groupsLoading.hidden" in shown and "state.groupsError" in shown
    # Both settings apply at once, as does each group's switch.
    settings = '"PATCH", "/api/app-settings", '
    assert f"api({settings}{{ random_messages: on }})" in function_body(script, "setRandomOn")
    placed = function_body(script, "setRandomPlacement")
    assert f"api({settings}{{ random_placement: placement }})" in placed
    switched = function_body(script, "switchGroup")
    assert 'api("PATCH", `/api/random-groups/${group.id}`, { enabled: on })' in switched
    line = function_body(script, "randomStateLine")
    for words in ('"Off"', '"None"', "`${on} on`"):
        assert words in line
    assert "lines.random = randomStateLine();" in function_body(script, "renderSectionStates")


def test_a_group_s_problems_show_at_their_fields():
    elements = page_elements()
    for field in ("group-name", "group-chance"):
        slot = elements[field]["attrs"]["data-problem"]
        assert slot in elements and slot in elements[field]["attrs"]["aria-describedby"].split()
    script = page_script()
    assert "problemSlot(input)" in function_body(script, "groupMessageRow")
    problems = function_body(script, "groupProblems")
    for words in (
        "A name is needed.",
        "A whole number from 0 to 100.",
        "A group needs at least one message.",
        "Write the message, or remove it.",
    ):
        assert words in problems
    # Saved, it says whether the group can come up now.
    saved = function_body(script, "savedGroupText")
    for reason in (
        "if (!group.enabled)",
        "if (group.chance === 0)",
        "if (state.randomOn === false)",
    ):
        assert reason in saved


def test_a_random_message_in_the_transcript_is_told_from_what_was_said():
    script = page_script()
    shown = function_body(script, "renderTranscript")
    assert 'm.kind === "random"' in shown and "randomNode(m.content, m.random_group)" in shown
    assert 'el("li", "random")' in function_body(script, "randomNode")
    assert '"Random message"' in function_body(script, "randomNode")
    # In a call it comes with its own message from the server.
    assert 'case "random-message":\n      addRandomMessage(data);' in script
    with client() as c:
        assert "\n.random {" in c.get("/style.css").text


def test_a_header_s_value_is_typed_hidden_and_never_shown_again():
    script = page_script()
    row = function_body(script, "headerRow")
    assert 'value.type = "password";' in row
    assert 'value.autocomplete = "off";' in row
    # The value field starts empty: the API gives no value back, only whether one is set.
    assert "value.value" not in row
    assert "header?.set" in row and "blank keeps it" in row
    panel = tools_panel()
    assert "A value is never shown again once saved; leave it blank to keep it." in " ".join(
        panel.split()
    )


def test_try_it_sends_the_tool_as_it_stands_with_the_arguments_typed():
    script = page_script()
    tried = function_body(script, "tryTool")
    assert 'api("POST", "/api/tools/try", {' in tried
    assert "tool: toolFields()," in tried and "id: edit.id," in tried
    assert "arguments: tryArguments()," in tried
    # A late answer for a screen left meanwhile is not shown.
    assert "if (request !== state.toolTryRequest) return;" in tried
    shown = function_body(script, "tryResultNodes")
    assert 'el("pre", "tool-text", readableResult(answer.result))' in shown
    assert "answer.cut" in shown
    # Arguments typed as the parameter's type.
    arguments = function_body(script, "tryArguments")
    assert 'p.type === "number"' in arguments and 'value === "yes"' in arguments


def test_a_tool_call_in_the_transcript_is_an_item_between_the_bot_s_words():
    script = page_script()
    shown = function_body(script, "renderTranscript")
    assert 'm.role === "tool"' in shown and "toolNode(m.tool" in shown
    # A reply that only called tools has no words to show.
    assert 'm.role === "assistant" && m.tool_calls && !m.content.trim()' in shown
    node = function_body(script, "toolNode")
    assert 'el("button", "tool-item")' in node and 'button.type = "button"' in node
    assert 'button.setAttribute("aria-haspopup", "dialog")' in node
    assert "openToolDialog(item)" in node
    opened = function_body(script, "openToolDialog")
    assert "JSON.stringify(args, null, 2)" in opened
    assert "els.toolDialogResult.textContent = item.toolResult" in opened
    assert "els.toolDialog.showModal()" in opened
    state_ = function_body(script, "setToolState")
    assert '"Asking…"' in state_ and "`Tool ${info.name}: ${text}`" in state_
    with client() as c:
        page = c.get("/").text
    dialog = page.split('<dialog id="tool-dialog"', 1)[1].split("</dialog>", 1)[0]
    for part in ('id="close-tool"', 'id="tool-dialog-arguments"', 'id="tool-dialog-result"'):
        assert part in dialog


def test_a_tool_running_splits_the_reply_and_is_said_in_the_status():
    script = page_script()
    assert 'case "tool":\n      onToolMessage(data);' in script
    told = function_body(script, "onToolMessage")
    assert 'data.state === "running"' in told and "splitReply(reply, item)" in told
    assert "state.toolRunning = data.name;" in told
    assert "state.toolRunning = null;" in told
    status = function_body(script, "renderStatus")
    assert "`Using ${tool}…`" in status and "`(using ${tool})`" in status
    # A reply cut off while its tool runs leaves the item marked as the server stores it.
    finished = function_body(script, "finishBotReply")
    assert 'outcome: "interrupted"' in finished and "TOOL_CUT_OFF" in finished
    # Its words stay with their bubble: the spoken text is shared out by bubble.
    assert "replyParts(reply)" in function_body(script, "renderBotReply")
    # A reply split by a tool does not go on after a cut: what comes is a new one.
    assert "reply.segments.length > 1" in function_body(script, "resumeBotReply")


def test_the_outcome_words_cover_every_outcome_the_server_gives():
    from voicedm import tools

    script = page_script()
    outcomes = script.split("const TOOL_OUTCOMES = {", 1)[1].split("};", 1)[0]
    named = set(re.findall(r'^\s*"?([\w-]+)"?:', outcomes, re.M))
    assert named == {
        tools.OK,
        tools.ERROR,
        tools.FAILED,
        tools.REFUSED,
        tools.NOT_RUN,
        tools.CUT_OFF,
    }
    # The page's own text for a call cut off is the server's.
    cut = script.split("const TOOL_CUT_OFF =", 1)[1].split(";", 1)[0]
    assert "".join(re.findall(r'"([^"]*)"', cut)) == tools.INTERRUPTED


# -- loading


def test_the_page_says_it_is_loading_before_the_script_runs():
    with client() as c:
        page = c.get("/").text
        style = c.get("/style.css").text
    sessions = page.split('<ul id="sessions"', 1)[1].split("</ul>", 1)[0]
    transcript = page.split('<ol id="transcript"', 1)[1].split("</ol>", 1)[0]
    for part, text in ((sessions, "Loading sessions…"), (transcript, "Loading the conversation…")):
        assert 'aria-busy="true"' in part and text in part
        # Only once it takes a while, so a quick start does not flash it.
        assert re.search(r'class="[^"]*\blate\b', part)
    assert '<span id="status" role="status"><span class="late">Loading…</span></span>' in page
    assert re.search(r"\.late \{\s*animation: late 0\.15s ease-out 0\.3s backwards;", style)
    assert "const LOADING_DELAY_MS = 300;" in page_script()
    # Nothing that needs a session can be pressed before there is one.
    for button in ("new-session", "title", "open-settings", "call"):
        tag = page.split(f'<button id="{button}"', 1)[1].split(">", 1)[0]
        assert re.search(r"\bdisabled\b", tag), button
    # Without the script the page itself says that it did not load.
    failed = page.split('<script src="app.js" onerror="', 1)[1].split('"></script>', 1)[0]
    assert "page-failed" in failed
    assert "location.reload()" in page.split('<template id="page-failed">', 1)[1]


def test_nothing_looks_empty_before_the_start_has_an_answer():
    script = page_script()
    shown = function_body(script, "renderTranscript")
    assert shown.index("if (!state.session)") < shown.index("No messages yet")
    assert "startNode()" in shown
    listed = function_body(script, "renderSessions")
    assert '"Loading sessions…"' in listed and '"Not loaded"' in listed
    assert "inCall() || !state.session" in listed
    assert "!state.session" in function_body(script, "renderAvailability")


def test_a_start_that_fails_or_takes_long_says_so_and_can_be_tried_again():
    script = page_script()
    start = function_body(script, "init")
    assert 'state.start = "failed";' in start and 'state.start = "slow";' in start
    assert 'setNotice("sessions", "error", `Cannot load sessions: ${err.message}`)' in start
    assert "clearTimeout(slow);" in start
    node = function_body(script, "startNode")
    assert '"Try again"' in node and "retryStart" in node
    assert '"Reload the page"' in node and "location.reload()" in node
    again = function_body(script, "retryStart")
    assert 'state.start = "loading";' in again and "await init();" in again
    # Longer than the server gives an Ollama server to list its models.
    from voicedm import upstream

    slow = int(re.search(r"const START_SLOW_MS = (\d+);", script).group(1))
    assert slow > upstream.LIST_TIMEOUT * 1000


def test_settings_say_what_is_still_loading():
    script = page_script()
    with client() as c:
        page = c.get("/").text
    assert re.search(r'<p id="tools-loading" class="[^"]*">Loading the tools…</p>', page)
    assert "els.toolsLoading.hidden" in function_body(script, "renderTools")
    assert "Loading the voices…" in function_body(script, "renderVoiceNote")
    prompts = function_body(script, "renderSavedPrompts")
    assert "Loading the saved prompts…" in prompts and "Saved prompts not loaded" in prompts
    assert "disabled" in page.split('<input id="name-sessions"', 1)[1].split(">", 1)[0]
    assert "els.nameSessions.disabled = false;" in function_body(script, "loadAppSettings")
