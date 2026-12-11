"""Lifecycle smoke tests for the uniray plugin skeleton (#297).

These use a fake in-memory descriptor and pose inputs; no MuJoCo model is
involved. Warp itself is required to create the caster and is skipped
appropriately.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from unisim.errors import BackendError, UnsupportedCapabilityError
from unisim.perception.ray_query import (
    RayCaster,
    RaySceneDescription,
    RayTraceOutputs,
    RayTraceTensorResult,
)

from ._tensor_helpers import _trace, _update_pose

wp = pytest.importorskip("warp", reason="warp-lang is required to create the caster")

import uniray  # noqa: E402
from uniray.warp_caster import WarpRayCaster  # noqa: E402


@pytest.fixture()
def scene() -> RaySceneDescription:
    return RaySceneDescription(
        num_bodies=2,
        geom_types=("plane", "sphere"),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0, 1]),
    )


@pytest.fixture()
def caster(scene: RaySceneDescription):
    caster = uniray.create_ray_caster(num_envs=2, num_rays=3)
    caster.materialize(scene)
    yield caster
    caster.close()


def _down_rays() -> tuple[np.ndarray, np.ndarray]:
    origins = np.array([[0.0, 0.0, 2.0], [4.0, 4.0, 2.0], [0.0, 0.0, 2.0]])
    directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    return origins, directions


def test_factory_entry_point_returns_ray_caster() -> None:
    caster = uniray.create_ray_caster(num_envs=1, num_rays=1)
    assert isinstance(caster, RayCaster)
    assert caster.caster_type == "uniray"
    assert caster.num_envs == 1 and caster.num_rays == 1
    caster.close()


def test_unisim_factory_discovers_uniray() -> None:
    from unisim.factory import create_ray_caster

    caster = create_ray_caster("uniray", num_envs=1, num_rays=1)
    assert isinstance(caster, RayCaster)
    caster.close()


def test_capabilities_are_declared_honestly() -> None:
    caster = uniray.create_ray_caster(num_envs=1, num_rays=1)
    capabilities = caster.get_ray_capabilities()
    assert capabilities.supports_per_env_rays
    assert capabilities.supports_device_output
    assert capabilities.supports_tensor_pose_sync
    assert capabilities.supports_tensor_rays
    assert capabilities.torch_devices == ("cpu", "cuda")
    assert capabilities.stream_event_ownership == "caller"
    caster.close()


def test_lifecycle_smoke(caster, scene: RaySceneDescription) -> None:
    origins, directions = _down_rays()
    result = _trace(caster,
        origins,
        directions,
        max_distance=10.0,
        outputs=RayTraceOutputs(hit_point=True, geom_id=True, body_id=True),
    )
    assert isinstance(result, RayTraceTensorResult)
    # Ray 0 hits the sphere at z=1.5 (dist 0.5); ray 1 hits the plane
    # (dist 2.0); ray 2 points up and misses.
    np.testing.assert_allclose(result.distance[0], [0.5, 2.0, 10.0], atol=1e-5)
    assert result.hit[0].tolist() == [True, True, False]
    assert result.geom_id[0].tolist() == [1, 0, -1]
    assert result.body_id[0].tolist() == [1, 0, -1]
    np.testing.assert_allclose(result.hit_point[0, 0], [0.0, 0.0, 1.5], atol=1e-5)

    # Pose sync: lift the sphere's body in env row 1 only; env 0 is unchanged.
    body_pos = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]])
    body_quat = np.array([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
    _update_pose(caster, body_pos, body_quat, env_ids=[1])
    moved = _trace(caster, origins, directions, max_distance=10.0)
    np.testing.assert_allclose(moved.distance[0], [0.5, 2.0, 10.0], atol=1e-5)
    # Env 1: the sphere moved up to z=6, so the down rays now hit the plane
    # (dist 2.0) and the up ray hits the lifted sphere (dist 3.5).
    np.testing.assert_allclose(moved.distance[1], [2.0, 2.0, 3.5], atol=1e-5)

    # Per-environment ray profile and selected rows.
    per_env_origins = np.broadcast_to(origins, (2, 3, 3))
    per_env_directions = np.broadcast_to(directions, (2, 3, 3))
    both = _trace(caster, per_env_origins, per_env_directions, max_distance=10.0)
    np.testing.assert_allclose(both.distance[1], [2.0, 2.0, 3.5], atol=1e-5)
    selected = _trace(caster,
        per_env_origins[1:], per_env_directions[1:], max_distance=10.0, env_ids=[1]
    )
    assert selected.distance.shape == (1, 3)
    np.testing.assert_allclose(selected.distance[0], [2.0, 2.0, 3.5], atol=1e-5)


def test_unisim_conformance_helper(caster) -> None:
    from unisim.conformance import assert_ray_caster_conformance

    fresh = uniray.create_ray_caster(num_envs=2, num_rays=4)
    try:
        assert_ray_caster_conformance(fresh)
    finally:
        fresh.close()


def test_materialize_twice_fails(caster, scene: RaySceneDescription) -> None:
    with pytest.raises(BackendError, match="already materialized"):
        caster.materialize(scene)


def test_trace_before_materialize_fails(scene: RaySceneDescription) -> None:
    caster = uniray.create_ray_caster(num_envs=1, num_rays=1)
    origins, directions = _down_rays()
    with pytest.raises(BackendError, match="materialized"):
        _trace(caster, origins[:1], directions[:1], max_distance=1.0)
    with pytest.raises(BackendError, match="materialized"):
        _update_pose(caster, np.zeros((1, 2, 3)), np.tile([1.0, 0.0, 0.0, 0.0], (1, 2, 1)))
    caster.close()


def test_close_is_idempotent_and_later_queries_fail(caster, scene: RaySceneDescription) -> None:
    caster.close()
    caster.close()
    origins, directions = _down_rays()
    with pytest.raises(BackendError, match="closed"):
        _trace(caster, origins, directions, max_distance=1.0)
    with pytest.raises(BackendError, match="closed"):
        caster.materialize(scene)


def test_mesh_geom_without_collision_descriptor_fails_closed() -> None:
    mesh_scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("mesh",),
        geom_sizes=np.zeros((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0]),
    )
    caster = uniray.create_ray_caster(num_envs=1, num_rays=1)
    with pytest.raises(UnsupportedCapabilityError, match="RayCollisionDescription"):
        caster.materialize(mesh_scene)
    caster.close()


def test_optional_normal_output_is_served(caster) -> None:
    origins, directions = _down_rays()
    result = _trace(caster,
        origins, directions, max_distance=10.0, outputs=RayTraceOutputs(normal=True)
    )
    assert result.normal is not None
    np.testing.assert_allclose(
        result.normal[0],
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        atol=1e-6,
    )


def test_undeclared_normal_output_fails_closed(scene: RaySceneDescription) -> None:
    class _NoTensorNormalCaster(WarpRayCaster):
        _ray_capabilities = dataclasses.replace(
            WarpRayCaster._ray_capabilities, supports_tensor_normal=False
        )

    caster = _NoTensorNormalCaster(num_envs=1, num_rays=1)
    try:
        caster.materialize(scene)
        origins = np.array([[0.0, 0.0, 2.0]])
        directions = np.array([[0.0, 0.0, -1.0]])
        with pytest.raises(UnsupportedCapabilityError, match="normal"):
            _trace(caster,
                origins,
                directions,
                max_distance=10.0,
                outputs=RayTraceOutputs(normal=True),
            )
    finally:
        caster.close()


def test_invalid_batch_arguments_fail_closed(caster) -> None:
    import torch

    origins, directions = _down_rays()
    with pytest.raises(ValueError, match="max_distance"):
        _trace(caster, origins, directions, max_distance=-1.0)
    if torch.device(caster._device).type == "cuda":
        _trace(caster, origins, directions, max_distance=10.0, env_ids=[5])
        with pytest.raises(ValueError, match="environment IDs"):
            caster.close()
    else:
        with pytest.raises(ValueError, match="environment IDs"):
            _trace(caster, origins, directions, max_distance=10.0, env_ids=[5])
        caster.close()


def test_result_buffers_are_reused_views(caster) -> None:
    import torch

    origins, directions = _down_rays()
    device = torch.device(caster._device)
    origins = torch.as_tensor(origins, dtype=torch.float32, device=device)
    directions = torch.as_tensor(directions, dtype=torch.float32, device=device)
    caster.bind_pose_layout(caster._scene.body_names)
    first = caster.trace_tensor(origins, directions, max_distance=10.0)
    second = caster.trace_tensor(origins, directions, max_distance=5.0)
    assert first.distance is second.distance
    assert first.hit is second.hit
    np.testing.assert_allclose(second.distance[0].cpu().numpy(), [0.5, 2.0, 5.0], atol=1e-5)


def test_create_validates_batch_shape() -> None:
    with pytest.raises(ValueError, match="positive"):
        uniray.create_ray_caster(num_envs=0, num_rays=1)
    with pytest.raises(TypeError, match="integer"):
        uniray.create_ray_caster(num_envs=1.5, num_rays=1)
