# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP MoE dispatch / combine switch (`DP_MOE_A2A_ENV`).

Off by default; `fp4` or `bf16` builds the stock `NVLinkOneSided` strategy over the attention-DP
group where the layout and the platform allow it, and declines with one warning elsewhere. A trunk
MoE launch dispatches when the group's padded row count is within the workspace's rows. The
dispatch itself is collective and runs on GPUs; the engine's `DP_MOE_A2A_CHECK_ENV` compares it
with the round trip there. No kernel runs here.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
    modeling as M,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "value, expected",
    [(None, None), ("", None), ("0", None), ("off", None), ("FP4", "fp4"), (" bf16 ", "bf16")],
)
def test_switch_values(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(M.DP_MOE_A2A_ENV, raising=False)
    else:
        monkeypatch.setenv(M.DP_MOE_A2A_ENV, value)
    assert M._dp_a2a_mode() == expected


def test_switch_refuses_another_value(monkeypatch):
    monkeypatch.setenv(M.DP_MOE_A2A_ENV, "fp8")
    with pytest.raises(ValueError, match="one of 0, fp4, bf16"):
        M._dp_a2a_mode()


def test_off_builds_nothing(monkeypatch):
    monkeypatch.delenv(M.DP_MOE_A2A_ENV, raising=False)
    assert M._dp_a2a_build(SimpleNamespace(dp_size=8), None) is None


def _core(dp_size: int, world: int, ep: int):
    mapping = SimpleNamespace(world_size=world, moe_ep_size=ep)
    return SimpleNamespace(dp_size=dp_size, mapping=mapping, max_num_tokens=16384)


@pytest.mark.parametrize(
    "dp_size, world, ep, why",
    [
        (1, 4, 4, "attention-DP group"),
        (4, 8, 8, "whole world"),
        (8, 8, 4, "whole world"),
    ],
)
def test_declines_where_it_cannot_apply(monkeypatch, dp_size, world, ep, why):
    monkeypatch.setenv(M.DP_MOE_A2A_ENV, "fp4")
    warned = []
    monkeypatch.setattr(M.logger, "warning", warned.append)
    assert M._dp_a2a_build(_core(dp_size, world, ep), None) is None
    assert len(warned) == 1 and why in warned[0], warned


def test_declines_without_mpi(monkeypatch):
    monkeypatch.setenv(M.DP_MOE_A2A_ENV, "bf16")
    monkeypatch.setattr(M, "mpi_disabled", lambda: True)
    warned = []
    monkeypatch.setattr(M.logger, "warning", warned.append)
    assert M._dp_a2a_build(_core(8, 8, 8), None) is None
    assert len(warned) == 1 and "MPI" in warned[0], warned


def test_takes_up_to_the_workspace_rows():
    a2a = M._DpA2a(
        comm=SimpleNamespace(sentinel_max_tokens=159), fp4=True, max_rows=512, check=False
    )
    assert not a2a.takes(0)
    assert a2a.takes(1) and a2a.takes(384) and a2a.takes(512)
    assert not a2a.takes(513)


def test_decode_forms_entry():
    assert M._dp_a2a_form(None) == "off"
    a2a = M._DpA2a(
        comm=SimpleNamespace(sentinel_max_tokens=256), fp4=True, max_rows=512, check=False
    )
    assert M._dp_a2a_form(a2a) == "fp4 up to 512 rows, sentinel up to 256"
    a2a.fp4 = False
    assert M._dp_a2a_form(a2a).startswith("bf16 ")


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, set()),
        ("", set()),
        ("0", set()),
        ("order", {"order"}),
        (" Front , routed ", {"front", "routed"}),
        ("all", {"order", "front", "routed"}),
        ("routed, wide", {"routed", "wide"}),
        ("all,wide", {"order", "front", "routed", "wide"}),
        ("order,front,routed,fin,inject", {"order", "front", "routed", "fin", "inject"}),
        ("fin", {"fin"}),
    ],
)
def test_levers_values(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(M.DP_MOE_A2A_LEVERS_ENV, raising=False)
    else:
        monkeypatch.setenv(M.DP_MOE_A2A_LEVERS_ENV, value)
    assert M._dp_a2a_levers_wanted() == frozenset(expected)


def test_levers_refuse_another_name(monkeypatch):
    monkeypatch.setenv(M.DP_MOE_A2A_LEVERS_ENV, "order,fold")
    with pytest.raises(
        ValueError, match="a comma list of order, front, routed, wide, fin, inject or all"
    ):
        M._dp_a2a_levers_wanted()


def test_levers_off_build_nothing(monkeypatch):
    monkeypatch.delenv(M.DP_MOE_A2A_LEVERS_ENV, raising=False)
    a2a = M._DpA2a(None, True, 512, False)
    M._dp_a2a_levers_build(SimpleNamespace(), a2a, None)
    assert a2a.levers == frozenset() and a2a.front == {} and a2a.routed == frozenset()
    assert a2a.states == {}
    assert a2a.fold is None and a2a.fold_rows == {}


def test_wide_pins_cover_the_received_rows():
    """`wide`'s pins reach `IDS32_MAX_ROWS` received rows at the dep16 and dep8 windows."""
    for local in (32, 64):
        below, tactic = M._DP_A2A_WIDE_TACTICS[local][-1]
        assert below > M._ROUTE_FRONT_IDS32_MAX_ROWS and len(tactic) == 2


def test_fold_forms_only_where_built_and_captured():
    a2a = M._DpA2a(None, True, 512, False)
    site, operands = object(), (lambda: None)
    # nothing built: no form
    assert M._dp_a2a_fold_forms(None, a2a, 64, 0, site, operands) == frozenset()
    a2a.fold = object()
    a2a.fold_rows = {64: frozenset({"fin", "inject"})}
    # not under capture (this test): no form
    assert M._dp_a2a_fold_forms(None, a2a, 64, 0, site, operands) == frozenset()
