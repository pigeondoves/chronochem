[English](../README.md) | [Русский](README.ru.md) | **简体中文**

# chronochem — 基于拟度量因果纤维丛的离线逆合成导航器 (QCFB)

基于冻结的 MoLFormer-XL 嵌入、紧致骨架基流形球面 B (S^127)、化学计量/环境纤维 F (R^64)、
双线性 Ehresmann 联络 Gamma(db, f) 与区间拟度量嵌入 (IQE) 的轻量离线逆合成导航器。
核心时间不对称引理已在纯 Lean 4 中完成形式化验证 (formal/iqe_asymmetry.lean)。

## 已验证的 Lean 4 引理
1. 包含锥（引理 1）：d_k(u, v) = 0 当且仅当 I_k(u) subseteq I_k(v) — 用于防止宽区间塌缩的 anti-hub 正则项。
2. Hodge 上边缘分解（引理 2）：d_IQE(u, v) - d_IQE(v, u) = Phi(u) - Phi(v)。
3. 可逆性判据（引理 3）：d_IQE(u, v) = d_IQE(v, u) 当且仅当 Phi(u) = Phi(v)。
4. 路径伸缩相消（引理 4）：闭合环路总不对称度为 0；在开路径 c -> x -> a 上线性 Phi(x) 会相消，
   因此导航采用非线性因果锥惩罚项：hinge = ReLU(Phi(c) - Phi(x)) + ReLU(Phi(x) - Phi(a))。

## 基准测试（120 条未见 PaRoutes n1 两步真实路径，候选池=1650）
- v2 (基线):              fwd<rev=57.7% | AUC=0.8851 | Phi(a>b>c)=28.3% | R@1=45.0% | R@5=75.0% | R@10=81.7% | MRR=0.5858 (med=2)
- v3 (解冻 B):            fwd<rev=76.0% | AUC=0.9263 | Phi(a>b>c)=49.2% | R@1=45.0% | R@5=70.8% | R@10=78.3% | MRR=0.5735 (med=2)
- v4 (冻结 B + G/Phi):    fwd<rev=76.0% | AUC=0.9196 | Phi(a>b>c)=55.8% | R@1=48.3% | R@5=76.7% | R@10=81.7% | MRR=0.6081 (med=2)

完整离线单体文件：bundle_v4_full.qcfb — 包含 144,140 个分子（13,645 个原料库分子），体积 65.6 MB，
图谱内检索无需 SQLite 与 PyTorch。二进制文件随 GitHub Releases 与 SHA256SUMS 一起发布。

## 快速开始

    pip install -e .
    qcfb-nav --lang zh --bundle /path/to/bundle_v4_full.qcfb --demo
    qcfb-nav --lang zh --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    qcfb-nav --lang zh --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1' --sb 2.0 --sg 0.5 --sh 0.25
    qcfb-nav --lang zh --add 'CC(=O)Oc1ccccc1C(=O)O' --stock

## 许可与数据来源
本项目代码采用 MIT 许可证 (LICENSE)。外部数据集与预训练模型的许可声明见 NOTICE。

## 精确全扫与可选两阶段预筛（重要）
默认情况下，qcfb-nav 对图谱中的全部 144k 分子执行 **精确全扫** (--prefilter 0)。
如需亚秒级交互响应，可显式开启可选预筛或进入交互模式：

    qcfb-nav --lang zh --prefilter 2048 --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    qcfb-nav --lang zh --repl
    # 交互命令: /fast [K] | /exact | /lang en|ru|zh | /top N | /help | /q
