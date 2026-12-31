"""Dynamic per-row geometry state tests."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest
import torch

from ._tensor_helpers import _trace

pytest.importorskip("warp", reason="Warp is required for dynamic geometry tests")
from unisim.perception.ray_query import (
    MeshDescription,
    PoseTensorView,
    RayCollisionDescription,
    RayGeometryTensorView,
    RaySceneDescription,
)

import uniray


def _scene() -> RaySceneDescription:
    return RaySceneDescription(
        num_bodies=1,
        geom_types=("sphere",),
        geom_sizes=np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
        geom_local_pos=np.zeros((1, 3), dtype=np.float64),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        geom_body_ids=np.array([0], dtype=np.intp),
        body_names=("body",),
    )


def _prepare(caster, device: str = "cpu"):
    scene = _scene()
    caster.materialize(scene)
    caster.bind_pose_layout(scene.body_names)
    caster.update_pose_tensor(
        PoseTensorView(
            body_names=scene.body_names,
            pos_w=torch.zeros((2, 1, 3), device=device),
            quat_w=torch.broadcast_to(
                torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device),
                (2, 1, 4),
            ).contiguous(),
        )
    )


def test_tensor_geometry_without_hidden_copy() -> None:
    caster = uniray.create_ray_caster(num_envs=2, num_rays=1, device="cpu")
    _prepare(caster)
    caster.update_geometry_tensor(
        RayGeometryTensorView(
            geom_sizes=torch.tensor([[[0.5, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]),
            geom_local_pos=torch.zeros((2, 1, 3)),
            geom_local_quat=torch.broadcast_to(
                torch.tensor([1.0, 0.0, 0.0, 0.0]), (2, 1, 4)
            ).contiguous(),
            geom_enabled=torch.ones((2, 1), dtype=torch.bool),
            geom_mesh_ids=torch.full((2, 1), -1, dtype=torch.int32),
        )
    )
    result = caster.trace_tensor(
        torch.tensor([[[0.0, 0.0, 3.0]]] * 2),
        torch.tensor([[[0.0, 0.0, -1.0]]] * 2),
        10.0,
    )
    torch.testing.assert_close(result.distance, torch.tensor([[2.5], [2.0]]))
    caster.close()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_geometry_refit_can_be_deferred_to_pose_update(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    caster = uniray.create_ray_caster(num_envs=2, num_rays=1, device=device)
    try:
        _prepare(caster, device)
        refit_calls = 0
        original_refit = caster._refit_bvh

        def counted_refit() -> None:
            nonlocal refit_calls
            refit_calls += 1
            original_refit()

        monkeypatch.setattr(caster, "_refit_bvh", counted_refit)
        geometry = RayGeometryTensorView(
            geom_sizes=torch.tensor([[[0.5, 0.0, 0.0]], [[1.0, 0.0, 0.0]]], device=device),
            geom_local_pos=torch.zeros((2, 1, 3), device=device),
            geom_local_quat=torch.tensor(
                [[[1.0, 0.0, 0.0, 0.0]]] * 2, dtype=torch.float32, device=device
            ),
            geom_enabled=torch.ones((2, 1), dtype=torch.bool, device=device),
            geom_mesh_ids=torch.full((2, 1), -1, dtype=torch.int32, device=device),
        )
        pos = torch.zeros((2, 1, 3), device=device)
        pos[:, 0, 2] = 2.0
        quat = torch.zeros((2, 1, 4), device=device)
        quat[..., 0] = 1.0
        pose = PoseTensorView(caster._scene.body_names, pos, quat)
        origins = torch.tensor([[[0.0, 0.0, 5.0]]] * 2, device=device)
        directions = torch.tensor([[[0.0, 0.0, -1.0]]] * 2, device=device)
        expected = torch.tensor([[2.5], [2.0]], device=device)

        stream = torch.cuda.Stream(device=device) if device == "cuda:0" else None
        stream_context = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with stream_context:
            caster.update_geometry_tensor(geometry, refit=False)
            assert refit_calls == 0
            caster.update_pose_tensor(pose)
            assert refit_calls == 1
            result = caster.trace_tensor(origins, directions, 10.0)
        if stream is not None:
            stream.synchronize()
        torch.testing.assert_close(result.distance, expected)

        caster.update_geometry_tensor(geometry)
        assert refit_calls == 2
        default_result = caster.trace_tensor(origins, directions, 10.0)
        if device == "cuda:0":
            torch.cuda.synchronize()
        torch.testing.assert_close(default_result.distance, expected)
    finally:
        caster.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA Graph")
@pytest.mark.parametrize(("geoms", "rays"), [(1, 1), (58, 1024)])
def test_independent_graph_replays_geometry_pose_and_rays(geoms: int, rays: int) -> None:
    """独立的 Torch Graph 没有模拟器预先绑定的 Warp stream。"""
    device = "cuda:0"
    caster = uniray.create_ray_caster(num_envs=2, num_rays=rays, device=device)
    try:
        # 同时覆盖小场景及稠密相机建树。额外的球沿 x 轴均匀排布。
        offsets = np.zeros((geoms, 3))
        offsets[:, 0] = np.arange(geoms) * 3.0
        scene = RaySceneDescription(
            num_bodies=1,
            geom_types=("sphere",) * geoms,
            geom_sizes=np.tile([0.5, 0.0, 0.0], (geoms, 1)),
            geom_local_pos=offsets,
            geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (geoms, 1)),
            geom_body_ids=np.zeros(geoms, dtype=np.intp),
            body_names=("body",),
        )
        caster.materialize(scene)
        caster.bind_pose_layout(scene.body_names)
        centers = torch.zeros((2, 1, 3), device=device)
        quat = torch.zeros((2, 1, 4), device=device)
        quat[..., 0] = 1
        pose = PoseTensorView(scene.body_names, centers, quat)
        sizes = torch.zeros((2, geoms, 3), device=device)
        sizes[..., 0] = 0.5
        geometry = RayGeometryTensorView(
            geom_sizes=sizes,
            geom_local_pos=torch.tensor(offsets, device=device, dtype=torch.float32).repeat(
                2, 1, 1
            ),
            geom_local_quat=quat.repeat(1, geoms, 1),
            geom_enabled=torch.ones((2, geoms), dtype=torch.bool, device=device),
            geom_mesh_ids=torch.full((2, geoms), -1, dtype=torch.int32, device=device),
        )
        origins = torch.tensor([[[0.0, 0.0, 5.0]]] * 2, device=device)
        directions = torch.tensor([[[0.0, 0.0, -1.0]]] * 2, device=device)

        origins = origins.repeat(1, rays, 1)
        origins[:, :, 0] = (torch.arange(rays, device=device) % geoms) * 3.0
        directions = directions.repeat(1, rays, 1)

        def render() -> torch.Tensor:
            caster.update_geometry_tensor(geometry, refit=False)
            caster.update_pose_tensor(pose)
            return caster.trace_tensor(origins, directions, 10.0).distance.clone()

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            render()
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = render()
        for height, radius, z in ((1.0, 0.5, 5.0), (1.0, 1.0, 5.0), (2.0, 0.5, 6.5)):
            centers[0, 0, 2] = height
            sizes[0, 0, 0] = radius
            origins[0, 0, 2] = z
            graph.replay()
            expected = torch.full((2, rays), 4.5, device=device)
            expected[0, :] = 5.0 - height - 0.5
            expected[0, ::geoms] = 5.0 - height - radius
            expected[0, 0] = z - height - radius
            torch.testing.assert_close(result, expected)
    finally:
        caster.close()


def test_dynamic_geometry_selects_immutable_mesh_assets() -> None:
    points = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
    meshes = (
        MeshDescription(asset_id="mesh:low", points=points + [0, 0, 1], indices=indices),
        MeshDescription(asset_id="mesh:high", points=points + [0, 0, 2], indices=indices),
    )
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("mesh",),
        geom_sizes=np.ones((1, 3)),
        geom_local_pos=np.zeros((1, 3)),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0], dtype=np.intp),
        body_names=("body",),
    )
    collision = RayCollisionDescription(
        scene=scene,
        geom_names=("geom_0",),
        meshes=meshes,
        geom_mesh_ids=np.array([0], dtype=np.intp),
    )
    caster = uniray.create_ray_caster(num_envs=2, num_rays=1, collision=collision)
    caster.materialize(scene)
    caster.bind_pose_layout(scene.body_names)
    device = torch.device(caster._required_tensor_device())
    caster.update_geometry_tensor(
        RayGeometryTensorView(
            geom_sizes=torch.ones((2, 1, 3), device=device),
            geom_local_pos=torch.zeros((2, 1, 3), device=device),
            geom_local_quat=torch.broadcast_to(
                torch.tensor([1.0, 0.0, 0.0, 0.0], device=device), (2, 1, 4)
            ).contiguous(),
            geom_enabled=torch.ones((2, 1), dtype=torch.bool, device=device),
            geom_mesh_ids=torch.tensor([[0], [1]], dtype=torch.int32, device=device),
        )
    )
    result = _trace(caster,
        np.array([[[0.0, 0.0, 3.0]]] * 2),
        np.array([[[0.0, 0.0, -1.0]]] * 2),
        10.0,
    )
    np.testing.assert_allclose(result.distance, [[2.0], [1.0]], atol=1e-5)
    caster.close()
