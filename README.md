---
license: other
license_name: bsl-1.1
license_link: LICENSE
language:
  - en
  - ru
  - zh
tags:
  - chemistry
  - retrosynthesis
  - lean4
  - quasimetric
  - fiber-bundle
  - molecular-modeling
---

**English** | [Русский](docs/README.ru.md) | [简体中文](docs/README.zh-CN.md)

# chronochem — Quasimetric Causal Fiber Bundle Retrosynthesis Navigator (QCFB)

A compact offline retrosynthesis navigator built on frozen `MoLFormer-XL` embeddings, a compact base scaffold sphere $B \in \mathbb{S}^{127}$, a stoichiometric/environment fiber $F \in \mathbb{R}^{64}$, a bilinear Ehresmann connection $\Gamma(db, f)$, and an Interval Quasimetric Embedding (IQE) with core asymmetry lemmas formally verified in pure Lean 4 (`formal/iqe_asymmetry.lean`).

## Verified Lean 4 Lemmas
1. **Inclusion cone (Lemma 1):** $d_k(u, v) = 0 \iff I_k(u) \subseteq I_k(v)$ — motivates anti-hub interval-width regularization.
2. **Hodge coboundary (Lemma 2):** $d_{\mathrm{IQE}}(u, v) - d_{\mathrm{IQE}}(v, u) = \Phi(u) - \Phi(v)$.
3. **Reversibility criterion (Lemma 3):** $d_{\mathrm{IQE}}(u, v) = d_{\mathrm{IQE}}(v, u) \iff \Phi(u) = \Phi(v)$.
4. **Path telescoping (Lemma 4):** closed cycles have zero total asymmetry; on open paths $c \to x \to a$ linear $\Phi(x)$ cancels out, so navigation uses the nonlinear cone penalty $\mathrm{hinge}(x) = \mathrm{ReLU}(\Phi(c) - \Phi(x)) + \mathrm{ReLU}(\Phi(x) - \Phi(a))$.

## Benchmarks (120 unseen 2-step PaRoutes n1 trees, pool=1650)

| Model | USPTO `fwd<rev` | AUC | $\Phi(a > b > c)$ (vs rev) | R@1 | R@5 | R@10 | MRR (`med`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2` (baseline) | 57.7% | 0.8851 | 28.3% (10.0%) | 45.0% | 75.0% | 81.7% | 0.5858 (2) |
| `v3` (unfrozen B) | 76.0% | **0.9263** | 49.2% (5.0%) | 45.0% | 70.8% | 78.3% | 0.5735 (2) |
| **`v4` (frozen B + Gamma/Phi)** | **76.0%** | 0.9196 | **55.8%** (5.0%) | **48.3%** | **76.7%** | **81.7%** | **0.6081 (2)** |

Live `float32` Lean 4 residuals: $L_2\text{-err} = 2.38 \times 10^{-6}$, $L_4\text{-drift} = 1.91 \times 10^{-6}$.

## Offline Monolith (`bundle_v4_full.qcfb`)

![chronochem monolith overview](docs/assets/01_overview_en.png)
- **144,140** canonical molecules (**13,645** stock), **65.6 MB** self-contained binary `.qcfb` (`mmap`, zero SQLite/PyTorch at query time).
- Download from [GitHub Releases](https://github.com/pigeondoves/chronochem/releases/tag/v0.1.0) or [Hugging Face](https://huggingface.co/dimpablo/chronochem) and verify with `SHA256SUMS`.

## Quick Start

![chronochem live demo](docs/assets/02_demo_en.png)

![chronochem bridge search](docs/assets/04_bridge_en.png)

    pip install -e .
    chronochem --lang en --bundle /path/to/bundle_v4_full.qcfb --demo
    chronochem --lang en --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    chronochem --lang en --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1' --sb 2.0 --sg 0.5 --sh 0.25
    chronochem --lang en --add 'CC(=O)Oc1ccccc1C(=O)O' --stock

## Exact Full Scan vs Optional 2-Stage Prefilter (Important)

![chronochem stock search with prefilter 2048](docs/assets/03_stock_en.png)
By default, `qcfb-nav` performs an **exact full scan** (`--prefilter 0`) across all 144k molecules.
For sub-second interactive queries (same top-3 hits in our test: ~1.59 s bridge / ~0.59 s stock), opt in explicitly:

    chronochem --lang en --prefilter 2048 --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    chronochem --lang en --repl
    # Inside --repl: /fast [K] | /exact | /lang en|ru|zh | /top N | /help | /q

## License & Provenance
Code is released under the Business Source License 1.1 (`BUSL-1.1`) (`LICENSE`). Dataset and model attributions are documented in `NOTICE`.

## Contributing & Contact

Interested in contributing, collaborating, or commercial licensing under BSL 1.1?

- **Telegram:** [@pigeondoves](https://t.me/pigeondoves)
- **Email:** [dimpablo@yandex.ru](mailto:dimpablo@yandex.ru)

## chronoshelf: Vulkan RADV, 3-Layer Shelf & `--helpAI`

Experimental local workflow combining `chronoshelf.py`, `hardcode_audit.py` (with explicit blind-spot reporting), balanced `vk_spirits/rr_fg_index.json` (`rhea` / `metanetx` / `uspto`), and pure-C Vulkan compute shaders (`vk_spirits/`):

- **Stage 1 (`qcfb_score.comp`, 3,424 B):** 144,140 exact molecules (`B + hinge(Phi)`) in **10.39 ms** (`13.88 M mol/s`); 4 async compute queues (576,560 evals) in **26.76 ms** (`21.55 M mol/s`), `max|gpu-cpu| = 1.91e-06`.
- **Stage 2 (`qcfb_v4_tiled.comp`, 5,080 B):** exact bilinear Ehresmann defect `dG1 + dG2` on `K = 4,096` in **250.15 ms** (vs **822.75 ms** CPU NumPy, **3.29x faster**), `max|dG_gpu - dG_cpu| = 1.43e-06`, `top5_match = True`.
- **Strict lookup contract:** exact matches auto-accept (`[OK | source]`); partial SQLite `LIKE` matches always show `1..5` choices; unresolved names always emit `[?]` even in non-TTY pipe mode.

![chronoshelf audit and RADV RAVEN demo](docs/assets/01_audit_demo.png)

![chronoshelf helpAI automation guide](docs/assets/02_help_ai.png)

![chronoshelf strict lookup and pipe contract](docs/assets/03_pipe_contract.png)

Key references: IQE (`10.48550/arXiv.2211.15120`), PaRoutes (`10.1039/D2DD00015F`), RetroRules 2026 (`10.1093/nar/gkaf1261`), Gao et al. (`10.1021/acscentsci.8b00357`), ORD (`10.1021/jacs.1c09820`).
