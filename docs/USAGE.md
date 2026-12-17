# 使用说明

[首页](../README.md) · [数据目录](../lelmin_assets/benchmarks/README.md)

## 换热网络

```bash
lelmin run --cases example8 example9 example10 --seeds 42 --seconds 300 --output results/hen.json
```

时间按每个算例和种子分别计算。程序在两次求解之间检查时限。结果文件中的 `results` 逐项列出搜索结果，`result.best_tac` 为年总费用，`independent_verification` 给出最终网络的核算结果。

| 选项 | 用法 |
|---|---|
| `--cases` | 选择 `example1` 至 `example10`，可指定多个算例 |
| `--solver` | 默认 [ipopt](../lelmin_assets/configs/hen_ipopt.json)，无分流结构也可选 [fast_qopt](../lelmin_assets/configs/hen_fast_qopt.json) |
| `--profile` | 读取自定义 JSON 配置，与 `--solver` 二选一 |
| `--policy random` | 把 SI-G 换成随机评分 |
| `--dataset historical` | 选择算例 8–10 的另一组输入和起点，详见[数据目录](../lelmin_assets/benchmarks/README.md) |
| `--dry-run` | 查看本次计算的输入和配置 |

网络采用非等温混合（NISO），公用工程只在流股末端换热。`independent_verification.exchangers` 列出各台换热器的热负荷、分流比例、进出口温度和面积。年总费用按对数平均温差计算。

用 `--initial-states` 指定起点。文件按算例名存放结构编码，例如 `{"example8": {"state": [...]}}`。只提供结构时，程序会重新求解热负荷和分流比例。

## 使用自己的评分函数

[示例函数](../examples/minlp_score.py)给所有离散变量相同的优先级。修改返回的权重，就可以改变搜索时选择变量的偏好。分数须按 `discrete_names` 的顺序返回，且为有限非负数。

```bash
python scripts/run_minlp.py --problem autocorr_bern --cases autocorr_bern25-25 --split test --score-code examples/minlp_score.py --seed 42 --iterations 3 --output results/autocorr.json
```

省略 `--score-code` 使用内置评分。可把问题名换成 `waterno2`，并从对应的[算例清单](../lelmin_assets/benchmarks/minlp/waterno2/manifest.json)选择实例。

## 用大语言模型进化评分函数

通过环境变量 `LELMIN_LLM_ENDPOINT` 和 `LELMIN_LLM_MODEL` 指定兼容 OpenAI 的服务和模型。服务需要密钥时，设置 `LELMIN_LLM_API_KEY`。模型生成的 Python 代码会在本地运行，请在无敏感文件的隔离环境中执行。

```bash
python scripts/run_evolution.py --cases example1 --seeds 42 --pop-size 4 --generations 5 --output-dir results/hen_evolution
python scripts/run_minlp_evolution.py --problem waterno2 --cases waterno2_03 --seeds 42 --output-dir results/water_evolution
```

[自定义 Pyomo 模型、评分接口与续跑](EVOLUTION.md)

## 核算已有解

- `lelmin verify` 计算内置解的目标值和约束误差。
- `lelmin verify-figures --native` 读取算例 8–10 的 CSV，将网络代入非等温混合 SWS 方程。
- `lelmin resolve-waterno2 --source saved --start both` 固定 Waterno2 的离散决策，用 IPOPT 分别从模型默认初值和保存的连续解出发求解。指定 `--source si` 可使用补充材料中的离散决策。
