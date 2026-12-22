from __future__ import annotations

import numpy as np
import pytest
import torch

import uniray
from unisim.perception.ray_query import PoseTensorView, RaySceneDescription

pytest.importorskip("warp")


def _plane_scene() -> RaySceneDescription:
    return RaySceneDescription(
        num_bodies=1,
        body_names=("world",),
        geom_types=("plane",),
        geom_sizes=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        geom_local_pos=np.zeros((1, 3), dtype=np.float32),
        geom_local_quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        geom_body_ids=np.array([0], dtype=np.intp),
    )


@pytest.mark.parametrize("num_envs", [64, 1000, 1024])
def test_shared_ray_wave_width_and_non_multiple_fallback(num_envs: int) -> None:
    """64-wave batches and non-64 fallbacks must keep plane-hit distances correct."""
    scene = _plane_scene()
    caster = uniray.create_ray_caster(num_envs=num_envs, num_rays=3, device="cuda:0")
    try:
        caster.materialize(scene)
        caster.bind_pose_layout(scene.body_names)
        pos = torch.zeros((num_envs, 1, 3), device="cuda:0")
        quat = torch.zeros((num_envs, 1, 4), device="cuda:0")
        quat[..., 0] = 1.0
        caster.update_pose_tensor(PoseTensorView(scene.body_names, pos, quat))

        origins = torch.zeros((num_envs, 3, 3), device="cuda:0")
        origins[..., 2] = 2.0
        directions = torch.zeros((num_envs, 3, 3), device="cuda:0")
        directions[..., 2] = -1.0
        result = caster.trace_tensor(origins, directions, 10.0, min_distance=0.1)
        torch.testing.assert_close(
            result.distance,
            torch.full_like(result.distance, 2.0),
            rtol=0,
            atol=1e-5,
        )
    finally:
        caster.close()