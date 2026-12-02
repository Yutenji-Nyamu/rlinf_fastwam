"""CPU reproduction of the observed BF16 projection / FP32 MSE backward error."""
import json

import torch
import torch.nn.functional as F

from rlinf.models.embodiment.openpi import _sft_projection_output_fp32

torch.manual_seed(1000)
projection = torch.nn.Linear(4, 3, dtype=torch.bfloat16)
state_keys = list(projection.state_dict())
inputs = torch.ones(2, 4, dtype=torch.bfloat16)
target = torch.ones(2, 3, dtype=torch.float32)
result = {"device": "cpu"}
try:
    prediction = projection(inputs)
    F.mse_loss(target, prediction, reduction="none").mean().backward()
except RuntimeError as error:
    result["before_error"] = str(error)
    assert "dtype" in str(error) and "BFloat16" in str(error)
else:
    raise AssertionError("Expected the observed mixed-dtype MSE backward failure")

projection.zero_grad(set_to_none=True)
projection.register_forward_hook(_sft_projection_output_fp32)
prediction = projection(inputs)
loss = F.mse_loss(target, prediction, reduction="none").mean()
loss.backward()
assert prediction.dtype == target.dtype == torch.float32
assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
           for parameter in projection.parameters())
assert list(projection.state_dict()) == state_keys
result.update(after_loss=float(loss.detach()), prediction_dtype=str(prediction.dtype),
              projection_parameter_dtype=str(projection.weight.dtype),
              gradient_dtype=str(projection.weight.grad.dtype), backward_finite=True,
              state_dict_keys_unchanged=True)
print(json.dumps(result))
