import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from tiny_qwen35 import LLAMA_CPP  # noqa: E402

if os.path.isdir(os.path.join(LLAMA_CPP, "gguf-py")):
    sys.path.insert(0, os.path.join(LLAMA_CPP, "gguf-py"))
