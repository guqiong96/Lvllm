"""The boot-time breakdown must report what the planner actually sizes the pool with.

The lines it replaced sized a group by `max_num_blocks_per_req(config, max_model_len)`;
the allocator sizes it by `max_allocated_blocks_per_request(config)`.  The control
below keeps the difference observable.
"""

import dataclasses

from tests.v1.core.utils import (
    new_kv_cache_group,
    new_kv_cache_spec,
    new_sliding_window_layer,
)
from vllm.config import ModelConfig, VllmConfig
from vllm.v1.core.kv_cache_planning import (
    _kv_group_needs,
    _max_memory_usage_bytes_from_groups,
    _pool_bytes_per_block_from_builder,
    get_kv_cache_config_builder,
)


def _config() -> VllmConfig:
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.cache_config.kv_cache_layout = "BLHNC"
    return config


def _groups() -> list:
    return [
        new_kv_cache_group(["a.0"], new_kv_cache_spec()),
        new_kv_cache_group(["s.0"], new_sliding_window_layer(sliding_window=64)),
    ]


def _bytes_per_block(config: VllmConfig, groups: list) -> int:
    return _pool_bytes_per_block_from_builder(
        get_kv_cache_config_builder(config), config, groups
    )


def test_group_needs_add_up_to_the_pool_the_planner_sizes():
    config = _config()
    groups = _groups()
    block = _bytes_per_block(config, groups)
    needs = [need for _, need in _kv_group_needs(config, groups, block)]
    total = _max_memory_usage_bytes_from_groups(
        get_kv_cache_config_builder(config), config, groups
    )
    assert sum(needs) == total > 0


def test_the_breakdown_line_is_built_from_the_group_it_ships(caplog):
    """No test ran this line once, so a removed helper killed the boot instead.

    The label must come out of the group's own spec listing.
    """
    import logging

    from vllm.v1.core.kv_cache_planning import _log_kv_group_breakdown

    config = _config()
    groups = _groups()
    assert not hasattr(groups[0], "distinct_specs")
    with caplog.at_level(logging.INFO):
        _log_kv_group_breakdown(config, groups, _bytes_per_block(config, groups))
    lines = [r.message for r in caplog.records if "[kv-spec]" in r.message]
    assert len(lines) == len(groups), lines
    named = {type(spec).__name__ for g in groups for spec in g.kv_cache_specs.values()}
    assert {line.split("[kv-spec]")[1].split()[0] for line in lines} == named


def test_two_layers_of_one_spec_are_named_once(caplog):
    """A group label lists spec kinds, not one entry per layer."""
    import logging

    from vllm.v1.core.kv_cache_planning import _log_kv_group_breakdown

    config = _config()
    group = new_kv_cache_group(["a.0", "a.1"], new_kv_cache_spec())
    with caplog.at_level(logging.INFO):
        _log_kv_group_breakdown(config, [group], _bytes_per_block(config, [group]))
    line = [r.message for r in caplog.records if "[kv-spec]" in r.message][0]
    label = line.split("[kv-spec]")[1].split()[0]
    assert "//" not in label and "/" not in label, line
    assert f"layers={len(group.kv_cache_specs)}" in line, line


def test_host_resident_group_owns_none_of_the_device_pool():
    config = _config()
    device, host = _groups()
    host = dataclasses.replace(host, host_resident=True)
    block = _bytes_per_block(config, [device, host])
    owners = _kv_group_needs(config, [device, host], block)
    assert owners == [(device, block * device.max_allocated_blocks_per_request(config))]


def test_the_context_width_would_underreport_the_sliding_window_group():
    config = _config()
    group = new_kv_cache_group(["s.0"], new_sliding_window_layer(sliding_window=64))
    block = _bytes_per_block(config, [group])
    [(_, need)] = _kv_group_needs(config, [group], block)
    stale = block * group.max_num_blocks_per_req(
        config, config.model_config.max_model_len
    )
    assert need != stale
