# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reject A5 AIV native chunking without changing other device/mode choices."""

import pytest
import torch

from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.platforms import npu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("mode,chunks,a5", [(None, 7, True), (2, 7, True), (3, 0, True), (3, 7, True), (3, 7, False)])
def test_a5_aiv_native_overlap_is_rejected_before_group_creation(monkeypatch, mode, chunks, a5):
    monkeypatch.setattr(parallel_state.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(npu, "is_a5", lambda _device: a5)
    if mode == 3 and chunks > 0 and a5:
        with pytest.raises(ValueError, match="not performance-qualified"):
            parallel_state.validate_hccl_overlap_config(mode, chunks, torch.device("cpu"))
    else:
        parallel_state.validate_hccl_overlap_config(mode, chunks, torch.device("cpu"))
