"""convert_hf_to_gguf for a pruned Qwen3.5 tokenizer: the converter identifies the pre-tokenizer by hashing token
ids of a test string, which change with the vocabulary although the pre-tokenizer (regex, NFC, byte level) is
unchanged; on that one failure the pre-tokenizer name of the original Qwen3.5 tokenizer is used.
Usage: python conv.py SRC_DIR OUT.gguf"""
import sys
sys.path.insert(0, "/workspace/tok/llama.cpp/gguf-py")
sys.path.insert(0, "/workspace/tok/llama.cpp")
import convert_hf_to_gguf as C
from transformers import AutoTokenizer

src, dst = sys.argv[1], sys.argv[2]
base_tok = AutoTokenizer.from_pretrained("/workspace/tok/base")
mods = [m for k, m in list(sys.modules.items()) if k == "convert_hf_to_gguf" or k.startswith("conversion")]
classes = {id(c): c for m in mods for c in vars(m).values() if isinstance(c, type)}
for cls in classes.values():
    if "get_vocab_base_pre" in vars(cls):
        orig = vars(cls)["get_vocab_base_pre"]

        def patched(self, tokenizer, _orig=orig):
            try:
                return _orig(self, tokenizer)
            except NotImplementedError:
                r = _orig(self, base_tok)
                print("PRE_TOKENIZER_FROM_ORIGINAL", r, flush=True)
                return r
        setattr(cls, "get_vocab_base_pre", patched)
sys.argv = ["convert_hf_to_gguf.py", src, "--outtype", "bf16", "--outfile", dst]
C.main()
