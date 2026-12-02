# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reference isolation must not be bypassed by the complete SDK executor."""

import pytest
from types import SimpleNamespace

from tests.diffusion.attention.test_minimax_h3_mindiesd_parallel import (  # noqa: F401
    HELPER_NAME,
    MODEL_DIR,
    adapter,
    load_module,
    run,
)
from vllm_omni.diffusion.data import MindIEParallelConfig
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def test_reference_isolation_declines_before_sdk_state_or_communication(adapter):
    adapter.metadata.extra[REFERENCE_ISOLATION] = (object(), False)
    assert run(adapter) is None
    assert adapter.calls == []
    assert adapter.states == []
    assert adapter.coordinator.resources._resources == {}


def test_absent_reference_isolation_preserves_sdk_admission(adapter):
    adapter.metadata.extra[REFERENCE_ISOLATION] = None
    assert run(adapter) is not None
    assert len(adapter.calls) == 1


def test_isolated_request_rejects_rf_hoist_before_relabel(adapter, monkeypatch):
    helper = load_module(
        monkeypatch,
        HELPER_NAME.replace("rainfusion_sdk_dispatch", "rf_reorder_hoist"),
        MODEL_DIR / "attention/rf_reorder_hoist.py",
    )
    adapter.impl.rainfusion.parallel = MindIEParallelConfig(rainfusion_reorder_hoist=True)
    branch = SimpleNamespace(static_kwargs={"video_token_layout": SimpleNamespace(pre_rearranged=False)})
    model = SimpleNamespace(
        blocks=[SimpleNamespace(attn=SimpleNamespace(attention=adapter.attention))],
        od_config=SimpleNamespace(kv_isolate=True, kv_offload_config=None),
    )
    with pytest.raises(ValueError, match="isolated request"):
        helper.maybe_hoist_branch(branch, model)
    assert branch.static_kwargs["video_token_layout"].pre_rearranged is False
    assert adapter.states == []
