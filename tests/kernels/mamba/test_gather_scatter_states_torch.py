# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The state gather/scatter ops on devices without Triton (MPS, CPU)."""

import torch

from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states_torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


def test_gather_initial_states_zeroes_rows_without_initial_state():
    pool = torch.randn(6, 2, 3, 4)
    # Without an initial state the index is not a real slot.
    indices = torch.tensor([4, -1, 2], dtype=torch.int32)
    has = torch.tensor([True, False, True])

    got = gather_initial_states(pool, indices, has, dtype=torch.float64)

    want = torch.stack([pool[4], torch.zeros_like(pool[0]), pool[2]]).double()
    torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_scatter_states_torch_skips_null_block_rows():
    pool = torch.randn(6, 2, 3, 4)
    src = torch.randn(3, 2, 3, 4, dtype=torch.float64)
    indices = torch.tensor([5, NULL_BLOCK_ID, 1], dtype=torch.int32)

    want = pool.clone()
    want[5], want[1] = src[0].float(), src[2].float()
    scatter_states_torch(pool, src, indices)
    torch.testing.assert_close(pool, want, atol=0, rtol=0)
