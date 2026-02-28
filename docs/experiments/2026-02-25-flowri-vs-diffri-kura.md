# DiffRI (DDPM) vs FlowRI (MeanFlow 改进) 对比实验（Kuramoto）

日期：2026-02-26  
分支：`flowri-phase1`  
运行环境：`conda env diffri`（CPU）

## 1. 本次更新目标

基于 docs 中的 MeanFlow（Geng et al., 2025）思路改进 FlowRI，并重跑对比实验，关注：
- 图结构推断精度：`ACC` / `AUROC`（至少不逊于 DiffRI）
- 训练耗时
- 推理耗时

## 2. MeanFlow 到 FlowRI 的落地

在 `FLOW` 路径中加入：
- MeanFlow 风格目标：用有限差分近似 `du/dt`，训练 `v_theta` 拟合 mean-flow 速度目标
- 固定图结构假设：ODE 全路径共享同一个 `G`
- 一步采样：`flow_sampler=mean_one_step`，推理从多步改成单步

对应配置（FlowRI）：
- `flow_mean_mode=true`
- `flow_mean_fd_eps=0.05`
- `flow_sampler=mean_one_step`

## 3. 实验设置

### 3.1 数据与主参数（按 README）

```bash
cd data
python kuramoto_gen.py --num-node 5 --density 0.5 --seed 1 --nsample 500
```

共同参数：
- `--seed 1 --num-node 5 --density 0.5 --T 100 --no-reg --device cpu`

### 3.2 对比配置

- DiffRI: `config/kura_readme_ddpm_e50.yaml`
- FlowRI(MeanFlow): `config/kura_readme_flowri_meanflow_e50.yaml`

说明：
- 其余设置遵循 README/kura 默认（batch/lr/num_steps 等）
- 本轮为可重复快速对比，统一使用 `epochs=50` 与 `eval_sample=1`

### 3.3 CPU 并行尝试

尝试过：
- `num_workers=4, torch_num_threads=8`

结论：
- 在该小规模 Kuramoto 数据上，`num_workers=4` 未带来稳定收益，且出现过多进程资源警告
- 最终对比结果采用：`num_workers=0, torch_num_threads=8`

## 4. 结果（epochs=50, eval_sample=1）

| Model | ACC mean (std) | AUROC mean (std) | Train real(s) | Test real(s) |
|---|---:|---:|---:|---:|
| DiffRI (DDPM) | 0.7890 (0.0439) | 0.8737 (0.0231) | 1266.07 | 578.67 |
| FlowRI (MeanFlow) | 0.9000 (0.0000) | 0.8899 (0.0010) | 2048.02 | 13.85 |

相对变化（FlowRI MeanFlow vs DiffRI）：
- 训练时间：`+61.76%`（更慢）
- 推理时间：`-97.61%`（显著更快）
- ACC：`+0.1110`
- AUROC：`+0.0162`

## 5. 结论

在本轮 MeanFlow 改进下：
- 精度目标达成：FlowRI 在该设置下 `ACC/AUROC` 高于 DiffRI
- 速度方面：训练更慢，但推理大幅提速（一步采样贡献明显）

## 6. 对应日志

- `logs/exp_meanflow_kura/ddpm_e50_train.log`
- `logs/exp_meanflow_kura/ddpm_e50_train.time`
- `logs/exp_meanflow_kura/ddpm_e50_test_es1.log`
- `logs/exp_meanflow_kura/ddpm_e50_test_es1.time`
- `logs/exp_meanflow_kura/flow_mean_e50_train.log`
- `logs/exp_meanflow_kura/flow_mean_e50_train.time`
- `logs/exp_meanflow_kura/flow_mean_e50_test_es1.log`
- `logs/exp_meanflow_kura/flow_mean_e50_test_es1.time`
- `logs/exp_meanflow_kura/flow_mean_train_v2.log`（`num_workers=4` 尝试）
- `logs/exp_meanflow_kura/flow_mean_train_v2.time`
