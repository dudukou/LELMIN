# LELMIN

[LELMIN](https://doi.org/10.1016/j.ces.2026.125669) 用大语言模型生成和改进自适应大邻域搜索的评分函数。可以直接用内置策略优化换热网络，也可以在 Waterno2、Autocorr 或自己的 Pyomo 模型上训练评分函数。

## 快速开始

需要 Python 3.10 或更高版本。在源码目录下安装后，可以先查看示例网络的设备数和年总费用。

```bash
python -m pip install .
python examples/hen_cost.py
```

换热网络采用非等温混合（NISO），公用工程放在流股末端。内置的 [SI-G](lelmin_assets/strategies/hen/si_g.py) 搜索网络结构，IPOPT 联合优化热负荷和分流比例。只有进化评分函数时才需要大语言模型。

安装 IPOPT 并将 `ipopt` 加入 `PATH` 后，运行算例 1。

```bash
lelmin run --cases example1 --seeds 42 --iterations 10 --output results/hen.json
```

默认使用 IPOPT。加上 `--solver fast_qopt` 可用序列线性规划和 SLSQP 求解无分流结构，有分流时仍使用 IPOPT。

[使用说明](docs/USAGE.md) · [自定义评分函数](examples/minlp_score.py) · [算例数据](lelmin_assets/benchmarks/README.md) · [引用](CITATION.cff) · [MIT 许可](LICENSE)
