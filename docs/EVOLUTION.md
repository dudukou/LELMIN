# 评分函数进化

[使用说明](USAGE.md) · [项目首页](../README.md)

Analyzer 根据代码、适应度、问题画像和迭代信息提出修改建议。Coder 读取代码、画像、迭代信息和建议，生成新的评分函数。

## HEN 评分接口

`repair_actions[i].destroy_id` 指向破坏动作。按 `destroy_id`、`id` 或默认列表位置找到动作后，从 `dropped` 读取换热边下标，再索引 `neighbor_scores`。例如，动作 0 移除边 3 和边 7 时，可将这两条边的平均分作为破坏分。热负荷和面积等数组见 `solver_context`。

联合评分记录可以按优先级排序，`repair_index` 始终指向原修复候选的位置。`joint_scores` 为空时，程序使用 `repair_scores`。

只有完成规定轮数、结果有限且最终解通过独立核验的运行才计入适应度。若初始化失败，程序会尝试构造纯公用工程网络。仍找不到可行起点时，程序停止并记录原因。

命令行从 `population_generation_N.json` 读取已完成的代数。调用 Python 接口时请传入 `resume_generation`。源码或评价设置发生变化时，可用 `--seed-code` 传入旧的评分函数重新评价。

## 自定义 Pyomo 模型与通用 MINLP

Waterno2 和 Autocorr 分开训练。先按[运行说明](USAGE.md)设置模型接口，每次运行使用独立目录。自定义 Pyomo 模型文件应导出 `model` 或 `build_model()`。

```bash
python scripts/run_minlp_evolution.py --problem waterno2 --cases waterno2_03 --seeds 42 43 --pop-size 4 --generations 5 --output-dir results/waterno2_evolution
python scripts/run_minlp_evolution.py --problem autocorr_bern --cases autocorr_bern20-03 --seeds 42 43 --pop-size 4 --generations 5 --output-dir results/autocorr_evolution
python scripts/run_minlp_evolution.py --models my_problem.py --seeds 42 --output-dir results/custom_evolution
```

省略 `--cases` 时使用全部训练算例。留出算例和参考算例不参与训练。

| 设置 | 默认 | `--paper-budget` |
|---|---:|---:|
| 种群大小 | 4 | 20 |
| 每代子代数 | 4 | 20 |
| 代数 | 5 | 100 |
| 起点种子数 | 5 | 5 |
| 每次评价轮数 | 1000 | 1000 |

IPOPT 每次调用最多使用 180 秒 CPU 时间。可用 `--evaluation-time-limit-sec` 限制单次评价的总时间，程序在子问题之间检查时限。

初始种群由 Coder 根据训练模型的画像与评分接口生成。程序直接从 Pyomo 约束提取 `d, Dmax, s, Smax, ccc, cca, ccm`。连续变量的影响范围取相关变量集合的并集，拓扑簇取离散变量共现图的连通分量。后续各代使用 Analyzer 和 Coder 改进评分函数。

模型应包含有界整数或二元决策和一个最小化目标。`compute_neighbor_score(model, discrete_names, base=1.0)` 按离散变量的顺序返回有限非负分数，决定释放变量的优先级。函数可以读取约束和变量值，须保持模型、边界和固定状态不变。破坏比例为 1%、5%、10% 或 20%，修复采用随机或贪心策略。

每组算例和种子对应一个共享起点。HiGHS 用随机线性目标处理纯离散线性约束，再固定离散决策，由 IPOPT 求连续变量。若找不到可行起点，程序保存记录并停止。可通过 `distinct_from_other_starts` 查看不同种子是否产生相同状态。

迭代信息包括分段下降速度、缓存命中率、NLP 可行率、成功迭代的平均改善、接受率和重复探索率。各组完成规定轮数且通过独立核验后，对 `(initial-best)/(abs(initial)+1e-12)` 取平均作为适应度。

## 续跑与使用评分函数

`best.py` 保存当前最佳评分函数。`pops/` 保存各代种群，`comparisons/` 记录每组算例和种子上的父子代差异。`initial_points.json`、`profile.json` 和 `protocol.json` 分别保存起点、画像和评价设置。

下面从第 5 代继续训练 5 代。续跑沿用原起点并核对源码、模型、种子和预算，结果写入新目录。

```bash
python scripts/run_minlp_evolution.py --problem waterno2 --cases waterno2_03 --seeds 42 43 --resume-population results/waterno2_evolution/pops/population_generation_5.json --generations 5 --output-dir results/waterno2_continued
```

要在留出算例上运行前 5 代得到的评分函数，可指定原目录下的 `best.py`。

```bash
python scripts/run_minlp.py --problem waterno2 --split test --score-code results/waterno2_evolution/best.py --iterations 100000000 --seconds 7200 --seed 42 --output results/waterno2_test.json
```

## 共享缓存

通过 `--state-cache-dir PATH` 或环境变量 `LELMIN_STATE_CACHE_DIR` 指定缓存目录。多个进程可以复用已求解的状态。每次搜索仍保留自己的内存缓存。

- HEN 按算例、拓扑、求解设置、源码、环境和时限匹配。读取时复核热负荷、分流比例、温度和 TAC。
- 通用 MINLP 还会核对模型表达式、变量域、边界、固定值、参数和连续初值。恢复连续解后，程序重新检查约束、边界、整数性和目标。
- 初始化还要匹配种子、方法、尝试次数及 Python 和 NumPy 的随机状态。命中后恢复初始化结束时的随机状态。依赖策略的重启会重新构造起点。

超时或求解失败不会被永久记作不可行。程序只读取搜索实际访问的状态。比较限时结果时，请为每种方法准备独立的空目录，或使用同一份初始缓存的副本。

HEN 的 `actual_state_evaluations` 和 `actual_nlp_calls` 分别记录实际计算的状态数和 NLP 求解次数。通用 MINLP 的 `shared_state_cache` 记录实际调用和缓存命中次数。
