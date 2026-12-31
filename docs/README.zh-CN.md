[English](../README.md) | [Русский](README.ru.md) | **简体中文**

# chronochem — 基于拟度量因果纤维丛的离线逆合成导航器 (QCFB)

基于冻结的 `MoLFormer-XL` 嵌入、紧致骨架基流形球面 $B \in \mathbb{S}^{127}$、化学计量/环境纤维 $F \in \mathbb{R}^{64}$、双线性 Ehresmann 联络 $\Gamma(db, f)$ 与区间拟度量嵌入 (IQE) 的轻量离线逆合成导航器。核心时间不对称引理已在纯 Lean 4 中完成形式化验证 (`formal/iqe_asymmetry.lean`)。

## 已验证的 Lean 4 引理
1. **包含锥（引理 1）：** $d_k(u, v) = 0$ 当且仅当 $I_k(u) \subseteq I_k(v)$ — 用于防止宽区间塌缩的 anti-hub 正则项。
2. **Hodge 上边缘分解（引理 2）：** $d_{\mathrm{IQE}}(u, v) - d_{\mathrm{IQE}}(v, u) = \Phi(u) - \Phi(v)$。
3. **可逆性判据（引理 3）：** $d_{\mathrm{IQE}}(u, v) = d_{\mathrm{IQE}}(v, u)$ 当且仅当 $\Phi(u) = \Phi(v)$。
4. **路径伸缩相消（引理 4）：** 闭合环路总不对称度为 0；在开路径 $c \to x \to a$ 上线性 $\Phi(x)$ 会相消，因此导航采用非线性因果锥惩罚项 $\mathrm{hinge}(x) = \mathrm{ReLU}(\Phi(c) - \Phi(x)) + \mathrm{ReLU}(\Phi(x) - \Phi(a))$。

## 基准测试（120 条未见 PaRoutes n1 两步真实路径，候选池=1650）

| 模型 | USPTO `fwd<rev` | AUC | $\Phi(a > b > c)$ (vs rev) | R@1 | R@5 | R@10 | MRR (`med`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2` (基线) | 57.7% | 0.8851 | 28.3% (10.0%) | 45.0% | 75.0% | 81.7% | 0.5858 (2) |
| `v3` (解冻 B) | 76.0% | **0.9263** | 49.2% (5.0%) | 45.0% | 70.8% | 78.3% | 0.5735 (2) |
| **`v4` (冻结 B + Gamma/Phi)** | **76.0%** | 0.9196 | **55.8%** (5.0%) | **48.3%** | **76.7%** | **81.7%** | **0.6081 (2)** |

Lean 4 恒等式在 `float32` 下的最大误差：$L_2\text{-err} = 2.38 \times 10^{-6}$，$L_4\text{-drift} = 1.91 \times 10^{-6}$。

## 离线单体文件 (`bundle_v4_full.qcfb`)
- 包含 **144,140** 个规范化分子（**13,645** 个原料库分子），体积 **65.6 MB**，`mmap` 零拷贝读取，图谱内检索无需 SQLite 与 PyTorch。
- 可从 [GitHub Releases](https://github.com/pigeondoves/chronochem/releases/tag/v0.1.0) 或 [Hugging Face](https://huggingface.co/dimpablo/chronochem) 下载，并用 `SHA256SUMS` 校验。

## 快速开始

    pip install -e .
    chronochem --lang zh --bundle /path/to/bundle_v4_full.qcfb --demo
    chronochem --lang zh --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    chronochem --lang zh --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1' --sb 2.0 --sg 0.5 --sh 0.25
    chronochem --lang zh --add 'CC(=O)Oc1ccccc1C(=O)O' --stock

## 精确全扫与可选两阶段预筛（重要）
默认情况下，`qcfb-nav` 对图谱中的全部 144k 分子执行 **精确全扫** (`--prefilter 0`)。
如需亚秒级交互响应（在相同 top-3 结果下桥接约 1.59 s / 原料检索约 0.59 s），可显式开启：

    chronochem --lang zh --prefilter 2048 --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    chronochem --lang zh --repl
    # 交互命令: /fast [K] | /exact | /lang en|ru|zh | /top N | /help | /q

## 许可与数据来源
本项目代码采用 MIT 许可证 (`LICENSE`)。外部数据集与预训练模型的许可声明见 `NOTICE`。


说明：原创代码与模型产物采用 BSL 1.1（`BUSL-1.1`），并将于 `2030-12-27` 转为 `Apache-2.0`。此前以 MIT 发布的版本仍遵循 MIT；第三方数据集保留原许可证（见 `NOTICE`）。

## 参与贡献与联系方式

欢迎参与贡献、合作交流，或咨询 BSL 1.1 商业授权：

- **Telegram:** [@pigeondoves](https://t.me/pigeondoves)
- **Email:** [dimpablo@yandex.ru](mailto:dimpablo@yandex.ru)

## chronoshelf：Vulkan RADV、三层试剂架与 `--helpAI`

集成 `chronoshelf.py`、`hardcode_audit.py`（显式盲区审计）、均衡索引 `vk_spirits/rr_fg_index.json`（`rhea` / `metanetx` / `uspto`）及纯 C Vulkan 计算着色器（`vk_spirits/`）：

- **Stage 1 (`qcfb_score.comp`, 3,424 B)：** `144,140` 分子全扫 **10.39 ms**；4 异步计算队列 **26.76 ms**（`max|gpu-cpu| = 1.91e-06`）。
- **Stage 2 (`qcfb_v4_tiled.comp`, 5,080 B)：** `K = 4,096` 精确 `dG1 + dG2` **250.15 ms**（较 NumPy **3.29×** 加速，`max|gpu-cpu| = 1.43e-06`）。

![chronoshelf audit and RADV RAVEN demo](assets/01_audit_demo.png)

![chronoshelf helpAI automation guide](assets/02_help_ai.png)

![chronoshelf strict lookup and pipe contract](assets/03_pipe_contract.png)
