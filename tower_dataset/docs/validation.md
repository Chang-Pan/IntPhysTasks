# 验证记录

环境：Python 3.11，MuJoCo 3.10.0，NumPy 2.4.6；使用现有 data_gen 环境，无新增安装。

项目根目录运行：

```bash
/home/chang/miniconda3/envs/data_gen/bin/python -m unittest discover -s tests -v
```

结果：19 项测试全部通过，覆盖配置校验、分布复现、几何拒绝、真实 MuJoCo 导出、标签、配额失败元数据和防覆盖。新增回归测试验证首块高度上限、condim 整数要求、非法分布类型，以及原 OverhangTower 的顶面/侧面接触限制。

最终 CLI 验证：

```bash
/home/chang/miniconda3/envs/data_gen/bin/python -m tower_dataset --config configs/stack.json --smoke --output-root outputs/verified
/home/chang/miniconda3/envs/data_gen/bin/python -m tower_dataset --config configs/overhang.json --smoke --output-root outputs/verified
```

两个命令均以状态 0 完成。Stack 保存 1–3 块各一场，Overhang 保存 1–6 块各一场，包括稳定与倒塌样本。样例保留在 `outputs/verified/`。

对全部九场重新读取验证：主轨迹为 float64 `[6000,N,17]`，对齐轨迹为 `[150,N,17]` 且精确等于 `[::40]`，所有值有限，四元数单位化，地面恒定，初始速度为零，接触计数为 6000 帧，运行状态 complete。

独立代码审查和修复后复查均已完成，无剩余实质问题。没有运行正式批量数据生成或训练。旧项目代码和已有用户修改保持原状。

用户后续尺寸调整：Overhang 与 stack 统一为 (0.5,1,1.5)，层高 1.5。再次运行完整 19 项测试通过，并用 `--output-root outputs/matched_sizes` 生成 1–6 块各一场六秒轨迹，确认每块尺寸和初始单位四元数。先前 outputs/verified 的历史样例保留其原始配置，不被改写。
