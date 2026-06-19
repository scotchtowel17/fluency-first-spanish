"""Speech layer — GPL-ISOLATED process.

This package may import GPL code (praat-parselmouth, the de Jong & Wempe syllable
nuclei method) and research models. It MUST NOT be imported by the shippable
proprietary app (`app/`): the main app talks to it ONLY across a process boundary
(`python -m speech.cli`), so no GPL/copyleft code is linked into the app process.

License notes (see LICENSES_SPEECH.md): Parselmouth/Praat and the de Jong syllable
script are GPL (copyleft) — process-isolated here; MFA model weights are CC BY 4.0
(attribution, when used); openSMILE is intentionally NOT used (research-only for
products); faster-whisper is MIT (optional adapter).
"""
__version__ = "0.1.0"
