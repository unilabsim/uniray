<h1 align="center">uniray</h1>

<p align="center"><b>面向 UniSim 光线查询契约的 Warp 加速批量光线投射插件</b></p>

<p align="center">
  <a href="https://github.com/unilabsim/uniray"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-unilabsim%2Funiray-181717?logo=github"></a>
  <a href="https://pypi.org/project/uniray/"><img alt="PyPI" src="https://img.shields.io/pypi/v/uniray?logo=pypi&logoColor=white"></a>
  <a href="https://pypi.org/project/uniray/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/uniray?logo=python&logoColor=white"></a>
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-blue">
  &nbsp;&nbsp; 🌏&nbsp;<a href="README.md">English</a>
</p>

`uniray` 是 [UniSim](https://github.com/unilabsim/unisim) 光线查询契约
（`unisim.ray_query`）的 Warp 加速光线投射插件，通过
`unisim.factory.create_ray_caster("uniray", ...)` 惰性发现并构造，遵循
`RayCaster` 生命周期：`materialize` → `update_pose` → `trace` → `close`。

## ✨ 亮点

- ⚡ **固定形状批量追踪**：按 `(num_envs, num_rays)` 批量发射光线，每环境独立
  BVH 分组，设备/主机缓冲区常驻——无逐调用分配。
- 🎯 **设备端位姿同步**：一个 Warp kernel 由刚体位姿（`pos` / `wxyz` 四元数，
  `mj_kinematics` 语义）重建几何体世界位姿并重构 BVH；热路径从不解析 XML，也不触碰
  `mujoco.MjData`。
- 🧊 **丰富几何支持**：解析图元（平面、球体、长方体、圆柱体、胶囊体、椭球体）、
  静态网格，以及高度场（冷路径一次性三角化为 `mj_ray` 所相交的封闭实体）。逐帧动态
  网格会给出明确的错误并以安全方式失败。
- 🔎 **丰富查询**：支持几何体/刚体/标签过滤、含下界 `min_distance`，以及可选的
  世界坐标系反向法线，主机与张量两种调用形态均可用。
- 🧰 **冷路径重建**：`rebuild(...)` 可在不重建 caster 的情况下，从更新后的描述符或
  `MjModel` 重新绑定几何——运行时几何随机化的开销很低。
- 🔌 **Torch 原生张量形态**：直接别名复用调用方的位姿张量，在调用方的 CUDA 流上
  追踪，返回常驻的设备端结果。Torch 按需惰性导入；插件导入本身不依赖 Torch。

## 🧩 后端与形态

| 形态 | 入口 |
| :--- | :--- |
| 🦾 MuJoCo `MjModel`（mjbatch） | `uniray.backends.mjbatch.build_collision_description`、`rebuild_caster_from_model` |
| 🚀 mujoco-warp | `uniray.backends.mjwarp.build_collision_description`、`create_ray_caster`、`rebuild_caster_from_mjwarp` |
| 🔷 MotrixSim | `uniray.backends.motrix.build_collision_description` |

各形态的能力细节见 [docs/backends.md](docs/backends.md)。

## 📦 安装

要求 Python `>=3.11,<3.14`。

```bash
uv sync --extra warp --extra mujoco   # 或仅 `uv sync`（dev 组已包含 warp、mujoco 和 motrix）
```

本地开发使用 `third_party/unisim` Git 子模块（`[tool.uv.sources]`）；请用
`git clone --recurse-submodules` 克隆，或在已有检出中执行
`git submodule update --init --recursive`。

## 🔌 快速上手

```python
import uniray
from unisim.ray_query import RayTraceFilter, RayTraceOutputs

collision = backend.get_ray_collision_description()  # 公开的解耦描述符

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

也可以通过 UniSim 一行调用：
`create_ray_caster("uniray", num_envs=4, num_rays=64, collision=collision)`。

注意事项：

- 结果数组是 caster 持有缓冲区的视图，会被下一次 `trace` 复用——如需跨调用保留
  结果请自行拷贝。
- `min_distance` 为含下界，`max_distance` 为不含上界；被过滤或过近命中视为正常未
  命中。法线为世界坐标系下与光线反向的法线。
- 张量形态要求 float32 且连续的 ray/`env_ids` 张量，在调用方的 CUDA 流上追踪；
  非法 `env_ids` 会在下一个冷路径边界以 `ValueError` 抛出，合法调用不会因此同步。
- 若要在 episode 之间随机化几何，先修改模型再重建：

```python
from uniray.backends.mjbatch import rebuild_caster_from_model

model.geom_size[geom_id] = [0.5, 0.4, 0.3]
rebuild_caster_from_model(caster, model)  # 重新三角化、重新上传、重构 BVH
```

## 📚 文档

- 🧩 [后端与能力审计](docs/backends.md)
- ✅ [一致性与已知语义](docs/conformance.md)
- 📈 [与 mujoco-warp 的基准对比](docs/benchmark-mjwarp.md)
- 🚀 [发布流程](docs/release.md)

## 🧪 示例

`examples/visualize_pointcloud.py` 使用 [viser](https://github.com/nerfstudio-project/viser)
把世界坐标系下的命中点云实时推流到浏览器：

```bash
uv sync --extra warp --extra mujoco --extra viz
uv run python examples/visualize_pointcloud.py --num-envs 4 --num-rays 512
```

## 🛠️ 开发

```bash
make check   # sync + lint + typecheck + test
```

## ⚖️ 许可证

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)——第三方归属见
[NOTICE](NOTICE)，包括 [MuJoCo-LiDAR](https://github.com/discoverse-dev/MuJoCo-LiDAR)
（MIT）；`src/uniray/geometry.py` 与 `src/uniray/kernels.py` 中的光线-图元求交与
BVH/AABB 追踪 kernel 即改编自该项目。
