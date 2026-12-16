#!/usr/bin/env python3
"""
Drop-in CLI wrapper around `exllamav3.conversion.convert_model` with EXL3-v5 enabled.
Usage: identical to `python -m exllamav3.conversion.convert_model ...`
"""
import os, sys, runpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_v5_patch

exl3_v5_patch.apply_exl3_v5_patch()
runpy.run_module("exllamav3.conversion.convert_model", run_name="__main__")
