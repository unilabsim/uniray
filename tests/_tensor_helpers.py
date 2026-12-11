"""Test-only conversion from NumPy fixtures to public tensor calls."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np


def _device(caster: Any) -> Any:
    import torch

    return torch.device(caster._device)


def _trace(
    caster: Any,
    origins: Any,
    directions: Any,
    max_distance: float,
    env_ids: Any = None,
    **kwargs: Any,
) -> Any:
    import torch

    if caster._tensor_layout is None and caster._scene is not None:
        caster.bind_pose_layout(caster._scene.body_names)
    device = _device(caster)
    origins = torch.as_tensor(origins, dtype=torch.float32, device=device)
    directions = torch.as_tensor(directions, dtype=torch.float32, device=device)
    if env_ids is not None:
        env_ids = torch.as_tensor(env_ids, dtype=torch.int64, device=device)
    result = caster.trace_tensor(origins, directions, max_distance, env_ids=env_ids, **kwargs)
    host_values = {}
    for name in ("distance", "hit", "hit_point", "normal", "geom_id", "body_id"):
        value = getattr(result, name, None)
        if value is not None:
            host_values[name] = value.detach().cpu().numpy()
    return replace(result, **host_values)


def _update_pose(caster: Any, body_pos: Any, body_quat: Any, env_ids: Any = None) -> None:
    import torch
    from unisim import PoseTensorView

    if caster._tensor_layout is None and caster._scene is not None:
        caster.bind_pose_layout(caster._scene.body_names)
    device = _device(caster)
    if env_ids is None:
        pos = torch.as_tensor(body_pos, dtype=torch.float32, device=device)
        quat = torch.as_tensor(body_quat, dtype=torch.float32, device=device)
    else:
        rows = np.arange(caster.num_envs) if env_ids is None else np.asarray(env_ids)
        pos_np = caster._body_xpos_dev.numpy()
        quat_np = caster._body_xquat_dev.numpy()
        pos_np[rows] = body_pos
        quat_np[rows] = body_quat
        pos = torch.as_tensor(pos_np, dtype=torch.float32, device=device)
        quat = torch.as_tensor(quat_np, dtype=torch.float32, device=device)
    body_names = caster._scene.body_names if caster._scene is not None else ("body_0",)
    caster.update_pose_tensor(PoseTensorView(body_names, pos, quat))
