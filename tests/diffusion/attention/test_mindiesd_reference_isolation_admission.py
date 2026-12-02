# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reference isolation must not be bypassed by the complete SDK executor."""

from types import SimpleNamespace

import pytest

from tests.diffusion.attention.test_minimax_h3_mindiesd_parallel import run
from vllm_omni.diffusion.data import MindIEParallelConfig
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION
from vllm_omni.diffusion.models.minimax_h3.attention.rf_reorder_hoist import maybe_hoist_branch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]
pytest_plugins = ["tests.diffusion.attention.test_minimax_h3_mindiesd_parallel"]


def test_reference_isolation_declines_before_sdk_state_or_communication(adapter):
    adapter.metadata.extra[REFERENCE_ISOLATION] = (object(), False)
    assert run(adapter) is None
    assert adapter.calls == []
    assert adapter.states == []


def test_isolated_request_rejects_rf_hoist_before_relabel(adapter):
    adapter.impl.rainfusion.parallel = MindIEParallelConfig(rainfusion_reorder_hoist=True)
    branch = SimpleNamespace(static_kwargs={"video_token_layout": SimpleNamespace(pre_rearranged=False)})
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=SimpleNamespace(attention=adapter.attention))])
    model.od_config = SimpleNamespace(kv_isolate=True, kv_offload_config=None)
    with pytest.raises(ValueError, match="isolated request"):
        maybe_hoist_branch(branch, model)
    assert branch.static_kwargs["video_token_layout"].pre_rearranged is False
