#!/usr/bin/env python3
"""
Drop-in CLI wrapper around `exllamav3.conversion.convert_model` with EXL3-v5 enabled.
Usage: identical to `python -m exllamav3.conversion.convert_model ...`

Unlike a plain `runpy` wrapper this imports the converter as a module, so the
QEP ordering hooks (gate/up quantized before down_proj) can be installed into
the namespace that actually runs.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_v5_patch

exl3_v5_patch.apply_exl3_v5_patch()

from exllamav3.conversion import convert_model as cm

exl3_v5_patch.install_qep_converter_hooks(cm)

_args = cm.parser.parse_args()
_in_args, _job_state, _ok, _err = cm.prepare(_args)
if not _ok:
    print(f" !! Error: {_err}")
else:
    cm.main(_in_args, _job_state)
