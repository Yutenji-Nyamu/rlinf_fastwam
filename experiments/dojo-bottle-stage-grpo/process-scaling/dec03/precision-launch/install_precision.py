"""Install the single opt-in precision change in the copied active source."""
from pathlib import Path
import shutil
import sys

source = Path(sys.argv[1])
ops = Path(__file__).resolve().parent
target = source / 'rlinf/hybrid_engines/fsdp/strategy/fsdp.py'
text = target.read_text()
anchor = '        backward_prefetch = get_backward_prefetch_strategy(\n'
block = '''        if self.cfg.fsdp_config.get("fp32_master_native", False):
            from rlinf.hybrid_engines.fsdp.fp32_master_policy import fp32_master_native_policy

            assert str(self.cfg.model.model_type) == "openpi"
            assert self.cfg.model.openpi.train_expert_only
            assert not self.cfg.fsdp_config.amp_autocast.enabled
            assert all(x is None for x in (param_dtype, reduce_dtype, buffer_dtype))
            auto_wrap_policy, mixed_precision = fp32_master_native_policy(
                model, auto_wrap_policy
            )

'''
if 'fp32_master_native_policy' not in text:
    assert text.count(anchor) == 1
    text = text.replace(anchor, block + anchor)
    compile(text, str(target), 'exec')
    target.write_text(text)
shutil.copy2(ops/'fp32_master_policy.py', source/'rlinf/hybrid_engines/fsdp/fp32_master_policy.py')
target = source / 'rlinf/models/embodiment/openpi/openpi_action_model.py'
text = target.read_text()
anchor = '''        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,'''
block = '''        # FSDP master storage is FP32; retain the original Gemma activation dtype.
        compute_dtype = getattr(self, "_fp32_master_expert_compute_dtype", None)
        if compute_dtype is not None:
            suffix_embs = suffix_embs.to(compute_dtype)

'''
if '_fp32_master_expert_compute_dtype' not in text:
    assert text.count(anchor) == 1
    text = text.replace(anchor, block + anchor)
    compile(text, str(target), 'exec')
    target.write_text(text)
print('FP32 native-compute policy installed')
