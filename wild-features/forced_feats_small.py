"""forced_feats.py with Whisper small.en (MIT weights) instead of base.en (issue #21). Same arguments and outputs."""
import os
import runpy
import sys

os.environ["WHISPER_NAME"] = "openai/whisper-small.en"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "forced_feats.py"), run_name="__main__")
