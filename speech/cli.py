"""Process-boundary entry point for the speech pipeline (GPL isolation).

The shippable app invokes this as a SUBPROCESS (`python -m speech.cli <wav> ...`)
and reads a `SpeechAnalysis` as JSON from stdout, so no GPL code is linked into
the app process. Errors go to stderr with a non-zero exit; the app adapter then
degrades to encouragement + re-record.
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="speech.cli", description="Analyze a WAV -> SpeechAnalysis JSON")
    ap.add_argument("wav", help="path to a 16 kHz mono WAV")
    ap.add_argument("--target-text", default=None, help="reference text for scripted tasks")
    ap.add_argument("--dialect", default="latam_general")
    ap.add_argument("--enable-phoneme", action="store_true", help="(gated off in Stage 1)")
    args = ap.parse_args(argv)
    try:
        from speech import pipeline  # imported here so --help works without GPL deps

        analysis = pipeline.analyze(args.wav, args.target_text, args.dialect, args.enable_phoneme)
        sys.stdout.write(analysis.model_dump_json())
        sys.stdout.flush()
        return 0
    except Exception as e:  # noqa: BLE001 — boundary process: report and let the app degrade
        sys.stderr.write(f"speech pipeline error: {type(e).__name__}: {e}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
