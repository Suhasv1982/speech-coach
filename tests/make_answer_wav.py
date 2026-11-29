"""Regenerate tests/fixtures/answer.wav: a short spoken interview answer (Windows only).

Uses Windows' built-in speech synthesis (System.Speech, via PowerShell) to speak SENTENCE
into a 16 kHz mono 16-bit WAV. The file is committed, so tests on any OS just read it; run
this script only to change the sentence.
"""

import os
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).parent / "fixtures" / "answer.wav"
SENTENCE = (
    "I led the migration of our reporting platform to the cloud. "
    "We cut the nightly batch from six hours to two, and reports now arrive before nine."
)

SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = 0
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
$s.SetOutputToWaveFile($env:ANSWER_WAV, $format)
$s.Speak($env:ANSWER_TEXT)
$s.Dispose()
"""


def main() -> None:
    if sys.platform != "win32":
        sys.exit("make_answer_wav.py needs Windows (System.Speech).")
    OUT.parent.mkdir(exist_ok=True)
    env = {"ANSWER_WAV": str(OUT), "ANSWER_TEXT": SENTENCE}
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", SCRIPT],
        check=True,
        env={**os.environ, **env},
    )
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
