"""CUDA graph capture and replay for the fixed-shape Warp tensor profile."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

wp = pytest.importorskip("warp", reason="warp-lang is required to create the caster")
torch = pytest.importorskip("torch", reason="torch is required for the tensor profile")

from unisim.perception.ray_query import (  # noqa: E402
    PoseTensorView,
    RayGeometryTensorView,
    RaySceneDescription,
)

import uniray  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture required")
@pytest.mark.parametrize("capture_requires_grad", [False, True])
def test_geometry_pose_trace_capture_and_changed_pose_replay(
    capture_requires_grad: bool,
) -> None:
    caster = uniray.create_ray_caster(num_envs=1, num_rays=2, device="cuda:0")
    scene = RaySceneDescription(
        num_bodies=1,
        geom_types=("sphere", "sphere"),
        geom_sizes=np.array([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        geom_body_ids=np.array([0, 0]),
        body_names=("body",),
    )
    caster.materialize(scene)
    caster.bind_pose_layout(scene.body_names)

    def differentiable(shape: tuple[int, ...]) -> Any:
        return torch.zeros(shape, device="cuda")

    pos = differentiable((1, 1, 3))
    pos[..., 2] = 1.0
    quat = differentiable((1, 1, 4))
    quat[..., 0] = 1.0
    sizes = differentiable((1, 2, 3))
    sizes[..., 0] = 0.5
    local_pos = differentiable((1, 2, 3))
    local_pos[..., 1, 0] = 2.0
    local_quat = differentiable((1, 2, 4))
    local_quat[..., 0] = 1.0
    origins = differentiable((1, 2, 3))
    origins[..., 2] = 3.0
    directions = differentiable((1, 2, 3))
    directions[..., 0, 2] = -1.0
    directions[..., 1, 2] = 1.0
    pose = PoseTensorView(scene.body_names, pos, quat)
    geometry = RayGeometryTensorView(
        geom_sizes=sizes,
        geom_local_pos=local_pos,
        geom_local_quat=local_quat,
        geom_enabled=torch.ones((1, 2), dtype=torch.bool, device="cuda"),
        geom_mesh_ids=torch.full((1, 2), -1, dtype=torch.int32, device="cuda"),
    )
    gradient_inputs = (pos, quat, sizes, local_pos, local_quat, origins, directions)
    for tensor in gradient_inputs:
        tensor.requires_grad_(True)

    def step() -> Any:
        caster.update_geometry_tensor(geometry)
        caster.update_pose_tensor(pose)
        result = caster.trace_tensor(origins, directions, 10.0)
        again = caster.trace_tensor(origins, directions, 10.0)
        assert again is result
        return result

    try:
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            result = step()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        expected_first = torch.tensor([[1.5, 10.0]], device="cuda")
        torch.testing.assert_close(result.distance, expected_first)

        # Drop the Torch references to Warp-created gradient storage. Without forward-only
        # aliases, replacing the retained pose wrappers now frees that storage in capture.
        for tensor in gradient_inputs:
            tensor.grad = None
            tensor.requires_grad_(capture_requires_grad)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_result = step()
        assert captured_result is result
        assert captured_result.distance.data_ptr() == result.distance.data_ptr()

        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured_result.distance, expected_first)

        with torch.no_grad():
            pos[..., 2] = 2.0
        eager_result = step()
        torch.cuda.synchronize()
        expected_second = torch.tensor([[0.5, 10.0]], device="cuda")
        torch.testing.assert_close(eager_result.distance, expected_second)

        graph.replay()
        torch.cuda.synchronize()
        assert captured_result is eager_result
        torch.testing.assert_close(captured_result.distance, expected_second)
    finally:
        caster.close()
