<h1 align="center">uniray</h1>

<p align="center"><b>Warp-accelerated batched ray casting for the UniSim ray-query contract</b></p>

<p align="center">
  <a href="https://github.com/unilabsim/uniray"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-unilabsim%2Funiray-181717?logo=github"></a>
  <a href="https://pypi.org/project/uniray/"><img alt="PyPI" src="https://img.shields.io/pypi/v/uniray?logo=pypi&logoColor=white"></a>
  <a href="https://pypi.org/project/uniray/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/uniray?logo=python&logoColor=white"></a>
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-blue">
  &nbsp;&nbsp; 🌏&nbsp;<a href="README_zh.md">简体中文</a>
</p>

`uniray` is the Warp-accelerated ray caster plugin for the
[UniSim](https://github.com/unilabsim/unisim) ray-query contract
(`unisim.ray_query`), discovered through
`unisim.factory.create_ray_caster("uniray", ...)` with the `RayCaster`
lifecycle: `materialize` → `update_pose` → `trace` → `close`.

## ✨ Highlights

- ⚡ **Fixed-shape batching** over `(num_envs, num_rays)` with per-env BVH
  groups and persistent device/host buffers — no per-call allocation.
- 🎯 **Pose sync on device**: one Warp kernel rebuilds geom world poses from
  body `pos`/`wxyz quat` (`mj_kinematics` semantics) and refits the BVH; the
  hot path never parses XML or touches `mujoco.MjData`.
- 🧊 **Rich geometry**: analytic primitives (plane, sphere, box, cylinder,
  capsule, ellipsoid), static meshes, and height fields (triangulated once on
  the cold path into the closed solid `mj_ray` intersects). Per-frame dynamic
  meshes fail closed with a clear error.
- 🔎 **Rich queries**: geom/body/tag filters, inclusive `min_distance`, and
  optional world-space against-ray normals on host and tensor profiles.
- 🧰 **Cold-path rebuild**: `rebuild(...)` re-binds geometry from an updated
  descriptor or `MjModel` without recreating the caster — runtime geometry
  randomization stays cheap.
- 🔌 **Torch-native tensor profile**: aliases caller-owned pose views, traces
  on the caller's stream, returns persistent device-side results. Torch is
  imported lazily; plugin imports stay Torch-free.

## 🧩 Backends and profiles

| Profile | Entry point |
| :--- | :--- |
| 🦾 MuJoCo `MjModel` (mjbatch) | `uniray.backends.mjbatch.build_collision_description`, `rebuild_caster_from_model` |
| 🚀 mujoco-warp | `uniray.backends.mjwarp.build_collision_description`, `create_ray_caster`, `rebuild_caster_from_mjwarp` |
| 🔷 MotrixSim | `uniray.backends.motrix.build_collision_description` |

Capability details per profile are in [docs/backends.md](docs/backends.md).

## 📦 Install

Requires Python `>=3.11,<3.14`.

```bash
uv sync --extra warp --extra mujoco   # or just `uv sync` (dev group includes warp, mujoco, and motrix)
```

Local development uses the `third_party/unisim` Git submodule
(`[tool.uv.sources]`); clone with `git clone --recurse-submodules` or run
`git submodule update --init --recursive`.

## 🔌 Quickstart

```python
import uniray
from unisim.ray_query import RayTraceFilter, RayTraceOutputs

collision = backend.get_ray_collision_description()  # public detached descriptor

caster = uniray.create_ray_caster(num_envs=4, num_rays=64, collision=collision)
caster.materialize(collision.scene)
caster.update_pose(body_pos, body_quat)  # (rows, nbody, 3) / (rows, nbody, 4) wxyz
result = caster.trace(
    origins, directions,
    max_distance=10.0, min_distance=0.1,
    ray_filter=RayTraceFilter(excluded_body_ids=(attachment_body_id,)),
    outputs=RayTraceOutputs(normal=True),
)
print(result.distance, result.hit)
caster.close()
```

Equivalently via UniSim:
`create_ray_caster("uniray", num_envs=4, num_rays=64, collision=collision)`.

Notes:

- Result arrays are views into caster-owned buffers reused by the next
  `trace` — copy them if you retain results across calls.
- `min_distance` is inclusive, `max_distance` is exclusive; a filtered or
  too-near hit is a normal miss. Normals are world-space, oriented against
  the ray.
- The tensor profile requires float32 contiguous ray/`env_ids` tensors and
  traces on the caller's stream; invalid `env_ids` surface as a `ValueError`
  at the next cold boundary without synchronizing valid traces.
- To randomize geometry between episodes, mutate the model and rebuild:

```python
from uniray.backends.mjbatch import rebuild_caster_from_model

model.geom_size[geom_id] = [0.5, 0.4, 0.3]
rebuild_caster_from_model(caster, model)  # re-triangulates, re-uploads, rebuilds BVH
```

## 📚 Documentation

- 🧩 [Backends and capability audit](docs/backends.md)
- ✅ [Conformance and known semantics](docs/conformance.md)
- 📈 [Benchmark vs mujoco-warp](docs/benchmark-mjwarp.md)
- 🚀 [Release process](docs/release.md)

## 🧪 Example

`examples/visualize_pointcloud.py` streams a world-frame hit-point cloud to
the browser with [viser](https://github.com/nerfstudio-project/viser):

```bash
uv sync --extra warp --extra mujoco --extra viz
uv run python examples/visualize_pointcloud.py --num-envs 4 --num-rays 512
```

## 🛠️ Development

```bash
make check   # sync + lint + typecheck + test
```

## ⚖️ License

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) — see
[NOTICE](NOTICE) for third-party attributions, including
[MuJoCo-LiDAR](https://github.com/discoverse-dev/MuJoCo-LiDAR) (MIT), from
which the ray-primitive intersections and BVH/AABB trace kernels in
`src/uniray/geometry.py` and `src/uniray/kernels.py` are adapted.
