# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.model_executor.layers.quantization.auto_gptq import (
    AutoGPTQConfig,
    AutoGPTQLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    gptq_pack,
    gptq_quantize_weights,
    pack_cols,
)
from vllm.scalar_type import scalar_types


def test_mps_gptq_linear_matches_the_quantized_weight():
    """The MPS path dequantizes the checkpoint once and multiplies densely."""
    torch.manual_seed(0)
    input_size = 64
    output_size = 16
    group_size = 32
    weight_ref, qweight_unpacked, scales = gptq_quantize_weights(
        torch.randn(input_size, output_size, dtype=torch.float32),
        scalar_types.uint4b8,
        group_size,
    )
    qzeros = pack_cols(
        torch.full(
            (input_size // group_size, output_size),
            scalar_types.uint4b8.bias - 1,
            dtype=torch.int32,
        ),
        4,
        input_size // group_size,
        output_size,
    )

    layer = torch.nn.Module()
    layer.params_dtype = torch.float32
    for name, tensor in (
        ("qweight", gptq_pack(qweight_unpacked, 4, input_size, output_size)),
        ("scales", scales),
        ("qzeros", qzeros),
    ):
        layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))

    config = AutoGPTQConfig(
        weight_bits=4,
        group_size=group_size,
        desc_act=False,
        is_sym=True,
        lm_head_quantized=False,
        dynamic={},
        full_config={"bits": 4, "group_size": group_size, "desc_act": False},
    )
    method = AutoGPTQLinearMethod(config)
    method._use_mps_dequant = True
    method.process_weights_after_loading(layer)

    x = torch.randn(3, input_size, dtype=torch.float32)
    torch.testing.assert_close(method.apply(layer, x), x @ weight_ref)
