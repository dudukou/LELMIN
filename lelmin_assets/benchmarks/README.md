# 算例数据

## HEN

[算例清单](hen/manifest.json)包含 10 个网络问题。算例 1–7 共用一组输入。算例 8–10 默认使用更正数据，`--dataset historical` 可切换到原始变体。两套输入有各自的[默认起点](../configs/initial_states.json)和[变体起点](hen/historical/initial_states.json)。

| 算例 | 参数 | 默认值 | 原始变体 |
|---|---|---:|---:|
| 8 · H10C10 | C10 热容流率（kW/K） | 30 | 15 |
| 9 · H13C7 | H2 膜系数（kW/(m²·K)） | 0.06 | 0.6 |
| 10 · H22C17 | C1 入口温度（°C） | 40 | 120 |
| 10 · H22C17 | C2 热容流率（kW/K） | 35 | 23 |

算例 8–10 默认最小端温差为 1 K，原始变体依次为 5、8、1 K。算例 9 默认提供 9 个级位置，原始变体提供 7 个。

[网络文件](hen/bks/)包含算例 7–10 的换热器、热负荷和温度。[CSV 文件](hen/corrected/)提供算例 8–10 的分流和逐台数据。用 Python 标准库即可运行 `python lelmin_assets/benchmarks/hen/corrected/verify_figures.py`。

## 通用 MINLP

[Waterno2](minlp/waterno2/manifest.json) 和 [Autocorr](minlp/autocorr_bern/manifest.json) 的清单分别列出训练、留出及参考算例。[模型来源与许可](minlp/NOTICE.md)随模型提供。

Waterno2 提供两组数据，均可用 `lelmin resolve-waterno2` 固定离散决策后求解连续变量。

- `--source saved` 读取 [bks.json](minlp/waterno2/bks.json) 中的 8 份完整可行解。
- `--source si` 读取[补充材料第 I.3 节](../configs/si_discrete_states.json)中的 5 组离散决策。`objective` 是该节列出的目标值，`certificate_objective` 是对应连续解的核算值。
