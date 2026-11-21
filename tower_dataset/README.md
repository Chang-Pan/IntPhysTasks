# 统一 MuJoCo 积木数据生成器

两种场景采样算法共用 JSON 配置、MuJoCo 仿真和 `[T,N,17]` 输出格式。生成器位于本仓库的 `tower_dataset/` 子目录。

- `stack`：逐层叠放，初始位置 XY 和 yaw 可随机采样。来源为原非对称 MuJoCo 生成器。
- `overhang`：在多个可用支撑层上沿 x 轴搭建，允许悬挑、分支和桥接。来源为 OverhangTower 随机生成路径。初始 y=0、yaw=0；只有 MuJoCo 判为稳定的前缀才继续搭建，倒塌候选也可保存。

## 运行

激活一个 Python 3.10+ 环境后，从 IntPhysTasks 的根目录运行下面的命令。依赖为 NumPy 和 MuJoCo。

```bash
cd tower_dataset
python -m pip install -r requirements.txt

# 小规模检查：每个块数各保存一个场景，保持六秒完整轨迹
python -m tower_dataset --config configs/stack.json --smoke
python -m tower_dataset --config configs/overhang.json --smoke

# 正式运行：数量由配置决定
python -m tower_dataset --config configs/stack.json
```

同名输出目录已经存在时会拒绝运行，避免覆盖；上述 smoke 和正式运行应使用不同 `dataset_name` 或 `--output-root`。第一版不支持续跑。相对输出路径按当前工作目录解释。

在同一目录运行测试。

```bash
python -m unittest discover -s tests -v
```

## 共用配置

示例：[stack.json](configs/stack.json)、[overhang.json](configs/overhang.json)。未知字段会报错。实际生效配置（包括默认值）写入输出目录的 `config.json`。

| 字段 | 含义与默认值 |
| --- | --- |
| `sampler` | `stack` 或 `overhang` |
| `seed` | 非负整数，默认 42 |
| `output_root` | 输出根目录，默认 `outputs`，可由 CLI 覆盖 |
| `dataset_name` | 单个目录名，默认与 sampler 相同 |
| `block_counts` | 需要保存的实际块数，默认 `[1,2,3]` |
| `scenes_per_count` | 每档最终场景数量，默认 40 |
| `max_attempts` | 路径数和仿真次数各自的全局上限，默认 10000 |
| `labels.allow` | 默认 `["stable","unstable"]`；可只选一个标签 |
| `labels.position_threshold` | 首尾最大质心位移阈值，默认 0.01 米 |
| `labels.rotation_threshold_deg` | 首尾最大旋转角阈值，默认 3 度 |

场景标签按完整轨迹首尾变化决定，任一积木超过任一阈值即 unstable。`scenes_per_count` 是两种标签的合计数量，不自动平衡。若需要各一半，可分别以 stable/unstable 标签过滤生成到两个目录。一块正常贴地积木通常稳定，只收集一块 unstable 会耗尽配额并报错。

Overhang 的块数按实际放置的积木数计算。即使一块档位已经收满，也会仿真其稳定前缀以继续搭建多块场景。初始类型序列按一次搭建路径抽取，倒塌时重试当前类型，前缀不随失败改变。

## 采样分布

连续参数统一接受以下对象：

```json
{"type": "constant", "value": 0}
{"type": "uniform", "low": -0.35, "high": 0.35}
{"type": "normal", "mean": 0, "std": 0.15, "low": -0.35, "high": 0.35}
{"type": "choice", "values": [-0.2, 0, 0.2], "weights": [1, 2, 1]}
```

每行是一个独立分布示例。normal 是**拒绝采样的截断正态**，不会把越界值裁剪到边界；单次最多 10000 次抽样，难以采到时明确报错。choice 未提供 weights 时等概率。

### Stack

| `sampling` 字段 | 默认值 |
| --- | --- |
| `size` | 全边长 `[0.5,1,1.5]`，所有块相同 |
| `base_x`, `base_y` | 各自 Uniform(-1,1) 米 |
| `offset_x`, `offset_y` | 相对上一块的各轴偏移，各自 Uniform(-0.35,0.35) 米 |
| `yaw` | Uniform(0,2π) 弧度 |
| `placement_attempts` | 每块寻找有重叠支撑的最大次数，256 |

底块贴地，上块底面贴合上一块顶面。初始仅支持水平 yaw；XY 随机数独立抽取。合法摆放失败会拒绝该场景，不把偏移静默替换为零。与旧脚本相比，默认不再强制过滤两块、三块的稳定场景。

### Overhang

| `sampling` 字段 | 默认值 |
| --- | --- |
| `sizes` | 与 stack 一致的全边长 `[[0.5,1.0,1.5]]`；仍可配置其他类型 |
| `type_weights` | 类型选择权重 `[1]` |
| `type_sequence` | 默认 null；提供类型下标序列后覆盖随机类型抽取，长度至少为最大块数 |
| `layer_height` | 1.5 米，所有块高须为其整数倍 |
| `layer_bias` | 0；层选择权重正比于 exp(bias × 层高/层单位)，正数偏高、负数偏低 |
| `position_u` | Uniform(0,1)；支持上述分布，取值须全部在 [0,1] 内 |
| `max_height` | 100 米，候选顶面高度上限 |
| `placement_attempts` | 200；几何提议的重试上限，也是每块稳定性尝试的上限；另受全局预算约束 |

第一块固定在 x=0 的地面。之后在有暴露支撑的层中选层，把 u 映射到该层的 `[支撑最左端-候选半长, 支撑最右端+候选半长]`。

底面与可用支撑区域有正面积交集即可进入仿真，不要求完全覆盖；在支撑间隙内没有实际接触的候选被拒绝。沿用原算法，排除与同层已有积木侧面接触，以及补进空隙后顶面触到已有积木底面的摆放。几何筛选不等于静力稳定性判断，后者由 MuJoCo 仿真决定。

## 共用物理与时间轴

`physics`：`timestep=0.0005`、`gravity=-9.81`、`mass=1` kg/块、`friction=0.5`、`solref=[0.02,1]`、`condim=3`、`ground_size=[100,100,1]`（全长）。MuJoCo 固定使用 implicitfast、真空介质和静止释放。地面中心 z=-厚度/2，上表面 z=0。所有初始积木足迹都必须位于地面范围内。

物理参数是可配置的共享确定值，当前没有随机质量、摩擦或阻尼分布接口。原 Bullet 材质密度和阻尼不自动迁移，因此不保证与原 Bullet 标签一致。

`export` 默认 `duration=6` 秒、`fps=1000`、`aligned_fps=25`。仿真频率必须是主 fps 的整数倍，主 fps 必须是 aligned fps 的整数倍，两种帧数都必须为整数。所有采样都是精确切片，不插值。

默认主轨迹 6000 帧，时间点为 0, 0.001, …, 5.999 秒。对齐轨迹取 `[0,40,...,5960]`，150 帧，最后时刻 5.96 秒。

## 输出

```text
outputs/<dataset_name>/
  stack_blocks_2_unstable_000001.npy
  stack_blocks_2_unstable_000001_aligned.npy
  ncon/stack_blocks_2_unstable_000001.npy
  manifest.csv
  _rows.npy
  config.json
  status.json
  readme.md
```

Overhang 的文件名前缀为 `overhang_blocks`。第三个下划线分段始终为实际块数，兼容现有 CrossEngineData 文件名解析。目录可以包含混合尺寸，不能把目录名当作尺寸真值。

主轨迹为 `float64 [T,N,17]`，N=块数+1。index 0 是地面，其余按摆放顺序；所有动态量是世界坐标系，尺寸为 body 坐标系全边长：

| 列 | 内容 |
| --- | --- |
| `0:3` | 质心位置 |
| `3:7` | 四元数 `(x,y,z,w)`，不做半球归一化 |
| `7:10` | 全边长 `(lx,ly,lz)`；MJCF 内部才除以二 |
| `10` | dynamic_mask，地面为 0、其余为 1 |
| `11:14` | 质心线速度 |
| `14:17` | 角速度 |

`manifest.csv` 包含标签、seed、路径编号及 seed、候选编号、初始积木参数 JSON、模型 hash 和接触计数摘要。`_rows.npy` 保存相同元数据的 JSON 字符串，读取不需要 pickle。

`status.json` 记录实际配额、路径/仿真次数、拒绝原因及完成状态。配额不可达时程序以非零退出，保留已写出的场景和元数据；不自动修改采样分布。配置错误和仿真异常会直接报告，不被当作随机失败吞掉。

## 分布控制的边界

配置控制**候选参数分布**。支撑/碰撞筛选、稳定前缀选择及标签筛选都会改变最终保留数据的分布；当前不实现最终边际分布匹配、变量相关性建模、混合分布或重要性加权。实际采样值保存在元数据中，便于检查最终数据。

不包含旧数据跨引擎重放、穷举最优塔搜索、reward 优化或原视频渲染功能。
