**English** | [Русский](docs/README.ru.md) | [简体中文](docs/README.zh-CN.md)

# chronochem — Quasimetric Causal Fiber Bundle Retrosynthesis Navigator (QCFB)

A compact offline retrosynthesis navigator built on frozen MoLFormer-XL embeddings,
a compact base scaffold sphere B (S^127), a stoichiometric/environment fiber F (R^64),
a bilinear Ehresmann connection Gamma(db, f), and an Interval Quasimetric Embedding (IQE)
with core asymmetry lemmas formally verified in pure Lean 4 (formal/iqe_asymmetry.lean).

## Verified Lean 4 Lemmas
1. Inclusion cone (Lemma 1): d_k(u, v) = 0 iff I_k(u) subseteq I_k(v) — motivates anti-hub width regularization.
2. Hodge coboundary (Lemma 2): d_IQE(u, v) - d_IQE(v, u) = Phi(u) - Phi(v).
3. Reversibility criterion (Lemma 3): d_IQE(u, v) = d_IQE(v, u) iff Phi(u) = Phi(v).
4. Path telescoping (Lemma 4): closed cycles have zero total asymmetry; on open paths c -> x -> a
   linear Phi(x) cancels out, so navigation uses the nonlinear cone penalty:
   hinge = ReLU(Phi(c) - Phi(x)) + ReLU(Phi(x) - Phi(a)).

## Benchmarks (120 unseen 2-step PaRoutes n1 trees, pool=1650)
- v2 (baseline):            fwd<rev=57.7% | AUC=0.8851 | Phi(a>b>c)=28.3% | R@1=45.0% | R@5=75.0% | R@10=81.7% | MRR=0.5858 (med=2)
- v3 (unfrozen B):          fwd<rev=76.0% | AUC=0.9263 | Phi(a>b>c)=49.2% | R@1=45.0% | R@5=70.8% | R@10=78.3% | MRR=0.5735 (med=2)
- v4 (frozen B + Gamma/Phi):fwd<rev=76.0% | AUC=0.9196 | Phi(a>b>c)=55.8% | R@1=48.3% | R@5=76.7% | R@10=81.7% | MRR=0.6081 (med=2)

Full offline monolith: bundle_v4_full.qcfb — 144,140 molecules (13,645 stock), 65.6 MB, zero SQLite/PyTorch at query time.
Download the monolith from GitHub Releases and verify against SHA256SUMS.

## Quick Start

    pip install -e .
    qcfb-nav --lang en --bundle /path/to/bundle_v4_full.qcfb --demo
    qcfb-nav --lang en --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    qcfb-nav --lang en --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1' --sb 2.0 --sg 0.5 --sh 0.25
    qcfb-nav --lang en --add 'CC(=O)Oc1ccccc1C(=O)O' --stock

## License & Provenance
Code is released under MIT (LICENSE). Dataset and model attributions are documented in NOTICE.

## Exact vs Optional 2-Stage Prefilter (Important)
By default, qcfb-nav runs an **exact full scan** (--prefilter 0) over all molecules in the monolith.
For fast interactive queries on 144k molecules, opt in explicitly:

    qcfb-nav --lang en --prefilter 2048 --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    qcfb-nav --lang en --repl
    # Inside --repl: /fast [K] | /exact | /lang en|ru|zh | /top N | /help | /q
