"""CPU read-only comparison of saved token embedding and language head."""
import argparse
import inspect
import json

import torch
from transformers import PaliGemmaForConditionalGeneration
from transformers.models.auto import CONFIG_MAPPING

parser = argparse.ArgumentParser()
parser.add_argument("full_weights")
args = parser.parse_args()
saved = torch.load(args.full_weights, map_location="cpu", mmap=True, weights_only=True)
keys = [key for key in saved if "embed_tokens.weight" in key or "lm_head.weight" in key]
result = {"keys": {key: {"shape": list(saved[key].shape), "dtype": str(saved[key].dtype)} for key in keys}, "pairs": []}
config = CONFIG_MAPPING["paligemma"]()
result["hf_constructor"] = inspect.getsource(PaliGemmaForConditionalGeneration.__init__)
result["hf_tied_weight_keys"] = repr(getattr(PaliGemmaForConditionalGeneration, "_tied_weights_keys", None))
result["hf_tie_word_embeddings"] = getattr(config, "tie_word_embeddings", None)
result["hf_text_tie_word_embeddings"] = getattr(config.text_config, "tie_word_embeddings", None)
for index, left in enumerate(keys):
    for right in keys[index + 1:]:
        a, b = saved[left], saved[right]
        if a.shape != b.shape:
            continue
        stride = max(1, a.numel() // 65536)
        delta = (a.reshape(-1)[::stride].float() - b.reshape(-1)[::stride].float()).abs()
        result["pairs"].append({"left": left, "right": right,
                                "same_storage": a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr(),
                                "exactly_equal": torch.equal(a, b),
                                "sample_max_abs_delta": float(delta.max()),
                                "sample_differences": int(torch.count_nonzero(delta))})
print(json.dumps(result, indent=2))
