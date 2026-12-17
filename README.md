# LELMIN

[English](#english) · [中文](#中文)

This repository provides the open-source implementation of the LELMIN framework introduced in the following paper.<br>
本仓库提供以下论文所提出的 LELMIN 框架的开源实现。

This work was carried out in collaboration with the [ZJUChEPSE](https://github.com/ZJUChEPSE) research group at Zhejiang University.

The source code is also available at [ZJUChEPSE/LELMIN](https://github.com/ZJUChEPSE/LELMIN).

> **[Large language model-driven adaptive large neighborhood search for designing large-scale heat exchanger networks](https://doi.org/10.1016/j.ces.2026.125669)**<br>
> Hangrui Yang, Xiaodong Hong, Jingdai Wang, Yongrong Yang, Zuwei Liao<br>
> *Chemical Engineering Science* **341** (2027), 125669. DOI [10.1016/j.ces.2026.125669](https://doi.org/10.1016/j.ces.2026.125669)

## English

LELMIN uses large language models (LLMs) to generate and refine scoring functions for adaptive large neighborhood search. You can optimize heat exchanger networks with the built-in [SI-G strategy](lelmin_assets/strategies/hen/si_g.py) or evolve scoring functions for Waterno2, Autocorr and your own Pyomo models. Only the evolution step requires an LLM.

### Quick start

With Python 3.10 or later, run these commands from the repository root to install LELMIN and check the exchanger counts and total annual costs of the bundled networks.

```bash
python -m pip install .
python examples/hen_cost.py
```

To run Example 1, install IPOPT and make sure `ipopt` is on your `PATH`.

```bash
lelmin run --cases example1 --seeds 42 --iterations 10 --output results/hen.json
```

The network model allows non-isothermal mixing (NISO) and places utilities only at stream ends. SI-G guides the search over network structures. By default, IPOPT jointly optimizes heat duties and split fractions. With `--solver fast_qopt`, networks without stream splits use sequential linear programming and SLSQP. Networks with splits still use IPOPT.

The [benchmark directory](lelmin_assets/benchmarks/README.md) includes the [corrected data and verification script for Examples 8–10](lelmin_assets/benchmarks/hen/corrected/).

If you use LELMIN in your research, please cite the paper above and the [software version](CITATION.cff) you used.

[User guide (Chinese)](docs/USAGE.md) · [Custom scoring example](examples/minlp_score.py) · [MIT License](LICENSE)

## 中文

LELMIN 用大语言模型生成和改进自适应大邻域搜索的评分函数。你可以直接用内置的 [SI-G 策略](lelmin_assets/strategies/hen/si_g.py) 优化换热网络，也可以在 Waterno2、Autocorr 或自己的 Pyomo 模型上进化评分函数。只有进化评分函数时才需要大语言模型。

### 快速开始

需要 Python 3.10 或更高版本。在仓库根目录运行以下命令，安装 LELMIN 并核算示例网络的换热器数量和年总费用。

```bash
python -m pip install .
python examples/hen_cost.py
```

安装 IPOPT 并将 `ipopt` 加入 `PATH` 后，即可运行算例 1。

```bash
lelmin run --cases example1 --seeds 42 --iterations 10 --output results/hen.json
```

换热网络模型允许非等温混合（NISO），公用工程仅在流股末端换热。SI-G 引导网络结构搜索，默认由 IPOPT 联合优化热负荷和分流比例。指定 `--solver fast_qopt` 后，无分流结构采用序列线性规划和 SLSQP 求解，有分流时仍使用 IPOPT。

[算例数据目录](lelmin_assets/benchmarks/README.md)中提供了[算例 8–10 的更正数据和校核脚本](lelmin_assets/benchmarks/hen/corrected/)。

如在研究中使用 LELMIN，请引用上方论文及所用的[软件版本](CITATION.cff)。

[使用说明](docs/USAGE.md) · [自定义评分函数示例](examples/minlp_score.py) · [MIT 许可](LICENSE)
