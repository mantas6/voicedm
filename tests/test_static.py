import json
import os
import re
from pathlib import Path

import httpx
import pytest
from fakes import FakeBot
from fastapi.testclient import TestClient

from voicedm import app as app_module
from voicedm.config import Config
from voicedm.photos import PHOTO_END, PHOTO_INTRO, PHOTO_KEEP_ALIVES

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_url="http://tts.test")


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
    speech = page.split('<div id="panel-speech"', 1)[1].split('<div id="panel-', 1)[0]
    field = speech.split('<input id="headset-mute"', 1)[1].split("</label>", 1)[0]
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
    by the wording the chat model gets (``photos.PHOTO_INTRO``)."""
    script = (Path(__file__).parent.parent / "src/voicedm/static/app.js").read_text()
    assert f"const PHOTO_INTRO =\n  {json.dumps(PHOTO_INTRO)};" in script
    assert f"const PHOTO_END = {json.dumps(PHOTO_END)};" in script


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
        [" audio: MIC_AUDIO ", " audio: MIC_AUDIO ", " video, audio: false "]
    )
    recover = function_body(script, "recoverMic")
    assert "replaceTrack(track)" in recover and "applyMute()" in recover


def test_the_camera_is_on_only_while_the_view_is_open_and_in_sight():
    with client() as c:
        script = c.get("/app.js").text
    stop = function_body(script, "stopCamera")
    assert "track.stop()" in stop and "srcObject = null" in stop
    assert "stopCamera(camera)" in function_body(script, "closeCamera")
    # Taking the photo lets the camera go before the picture is sent.
    take = function_body(script, "takePhoto")
    assert take.index("cameraFrame(video)") < take.index("closeCamera()") < take.index("sendPhoto(")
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


def test_the_photo_model_keep_alive_is_offered_as_the_server_takes_it():
    with client() as c:
        page = c.get("/").text
    field = page.split('<select id="photo-keep-alive"', 1)[1].split("</select>", 1)[0]
    values = [int(v) for v in re.findall(r'<option value="(-?\d+)"', field)]
    assert values == list(PHOTO_KEEP_ALIVES)
    assert re.search(r'<option value="300"[^>]*>5 minutes<', field)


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
