"""
Speech-to-text helpers.

Pulls the audio track out of an uploaded video and transcribes it.

Two recognition backends are supported:
  - "google"  : SpeechRecognition's free Google Web Speech API.
                No API key needed, but requires outbound internet access
                from the server.
  - "sphinx"  : CMU PocketSphinx, fully offline. Lower accuracy, but works
                with zero internet access / no external quota. Only used
                automatically as a fallback if "google" fails and
                `pocketsphinx` is installed.
"""

import os

import speech_recognition as sr

try:
    from moviepy.editor import VideoFileClip
except Exception:  # pragma: no cover - import guarded so app still boots
    VideoFileClip = None


def extract_audio(video_path, audio_path):
    """Pulls the audio track from a video into a 16kHz mono WAV file.

    Returns True on success, False if the video has no audio track.
    Raises RuntimeError if moviepy/ffmpeg is unavailable.
    """
    if VideoFileClip is None:
        raise RuntimeError(
            "moviepy is not installed correctly (it needs ffmpeg). "
            "Install with `pip install moviepy` and make sure ffmpeg is on PATH."
        )

    clip = VideoFileClip(video_path)
    try:
        if clip.audio is None:
            return False
        clip.audio.write_audiofile(
            audio_path, fps=16000, nbytes=2, codec="pcm_s16le", logger=None
        )
        return True
    finally:
        clip.close()


def transcribe_audio(audio_path):
    """Returns (transcript_text, error_message). Exactly one is None."""
    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
    except Exception as exc:
        return None, f"Could not read extracted audio: {exc}"

    # Primary: free Google Web Speech API (needs internet, no key required)
    try:
        text = recognizer.recognize_google(audio_data)
        return text, None
    except sr.UnknownValueError:
        return None, "Speech was inaudible or unclear — no transcript could be produced."
    except sr.RequestError:
        pass  # fall through to offline backend below

    # Fallback: fully offline PocketSphinx, if installed
    try:
        text = recognizer.recognize_sphinx(audio_data)
        return text, None
    except Exception:
        return None, (
            "Speech-to-text service unavailable (no internet access for the "
            "online recognizer, and the offline `pocketsphinx` fallback isn't "
            "installed). Install it with `pip install pocketsphinx` for offline use."
        )


def video_to_transcript(video_path, tmp_dir):
    """Full pipeline: extract audio -> transcribe. Returns (transcript, error)."""
    audio_path = os.path.join(tmp_dir, "extracted_audio.wav")
    try:
        has_audio = extract_audio(video_path, audio_path)
    except RuntimeError as exc:
        return None, str(exc)

    if not has_audio:
        return None, "This video has no audio track to transcribe."

    try:
        return transcribe_audio(audio_path)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)
