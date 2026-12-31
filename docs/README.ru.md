[English](../README.md) | **Русский** | [简体中文](README.zh-CN.md)

# chronochem — Навигатор ретросинтеза на квазиметрическом причинном расслоении (QCFB)

Компактный оффлайн-навигатор ретросинтеза поверх замороженного `MoLFormer-XL`, компактной сферы скелетов $B \in \mathbb{S}^{127}$, слоя условий/стехиометрии $F \in \mathbb{R}^{64}$, билинейной связности Эресманна $\Gamma(db, f)$ и интервальной квазиметрики (IQE) с леммами асимметрии, формально проверенными в чистом Lean 4 (`formal/iqe_asymmetry.lean`).

## Проверенные леммы Lean 4
1. **Конус включения (лемма 1):** $d_k(u, v) = 0 \iff I_k(u) \subseteq I_k(v)$ — обосновывает anti-hub штраф ширин интервалов.
2. **Разложение Ходжа (лемма 2):** $d_{\mathrm{IQE}}(u, v) - d_{\mathrm{IQE}}(v, u) = \Phi(u) - \Phi(v)$.
3. **Критерий обратимости (лемма 3):** $d_{\mathrm{IQE}}(u, v) = d_{\mathrm{IQE}}(v, u) \iff \Phi(u) = \Phi(v)$.
4. **Телескопирование пути (лемма 4):** на замкнутом цикле асимметрия равна 0; на открытом пути $c \to x \to a$ линейный $\Phi(x)$ сокращается, поэтому штурман использует нелинейный конус $\mathrm{hinge}(x) = \mathrm{ReLU}(\Phi(c) - \Phi(x)) + \mathrm{ReLU}(\Phi(x) - \Phi(a))$.

## Замеры (120 невиданных 2-шаговых деревьев PaRoutes n1, пул=1650)

| Модель | USPTO `fwd<rev` | AUC | $\Phi(a > b > c)$ (vs rev) | R@1 | R@5 | R@10 | MRR (`med`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2` (база) | 57.7% | 0.8851 | 28.3% (10.0%) | 45.0% | 75.0% | 81.7% | 0.5858 (2) |
| `v3` (разморож. B) | 76.0% | **0.9263** | 49.2% (5.0%) | 45.0% | 70.8% | 78.3% | 0.5735 (2) |
| **`v4` (заморож. B + Gamma/Phi)** | **76.0%** | 0.9196 | **55.8%** (5.0%) | **48.3%** | **76.7%** | **81.7%** | **0.6081 (2)** |

Точность тождеств Lean 4 в `float32`: $L_2\text{-err} = 2.38 \times 10^{-6}$, $L_4\text{-drift} = 1.91 \times 10^{-6}$.

## Оффлайн-монолит (`bundle_v4_full.qcfb`)

![chronochem обзор монолита](assets/01_overview_ru.png)
- **144 140** канонических молекул (**13 645** стоковых), **65.6 MB** в едином бинарном `.qcfb` (`mmap`, без SQLite и PyTorch при поиске).
- Скачивается из [GitHub Releases](https://github.com/pigeondoves/chronochem/releases/tag/v0.1.0) или [Hugging Face](https://huggingface.co/dimpablo/chronochem) с проверкой по `SHA256SUMS`.

## Быстрый старт

![chronochem демо](assets/02_demo_ru.png)

![chronochem поиск моста](assets/04_bridge_ru.png)

    pip install -e .
    chronochem --lang ru --bundle /path/to/bundle_v4_full.qcfb --demo
    chronochem --lang ru --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    chronochem --lang ru --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1' --sb 2.0 --sg 0.5 --sh 0.25
    chronochem --lang ru --add 'CC(=O)Oc1ccccc1C(=O)O' --stock

## Точный режим vs опциональный предфильтр (важно)

![chronochem поиск стока с prefilter 2048](assets/03_stock_ru.png)
По умолчанию `qcfb-nav` делает **честный полный проход** (`--prefilter 0`) по всем 144k молекулам.
Для быстрого интерактивного отклика (~1.59 с мост / ~0.59 с поиск стока при том же топ-3) включайте 2-ступенчатый предфильтр явно:

    chronochem --lang ru --prefilter 2048 --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    chronochem --lang ru --repl
    # Внутри --repl: /fast [K] | /exact | /lang en|ru|zh | /top N | /help | /q

## Лицензия и источники
Код распространяется под лицензией MIT (`LICENSE`). Лицензии датасетов и базовой модели указаны в `NOTICE`.


Примечание: оригинальный код и артефакты распространяются под BSL 1.1 (`BUSL-1.1`) с переходом на `Apache-2.0` `2030-12-27`. Ранее опубликованные MIT-релизы остаются под MIT; сторонние датасеты — под своими лицензиями (см. `NOTICE`).

## Участие в проекте и контакты

Хотите поучаствовать в развитии проекта, обсудить сотрудничество или коммерческую лицензию BSL 1.1?

- **Telegram:** [@pigeondoves](https://t.me/pigeondoves)
- **Email:** [dimpablo@yandex.ru](mailto:dimpablo@yandex.ru)

## chronoshelf: Vulkan RADV, 3-слойная полка и `--helpAI`

Новый локальный контур (`chronoshelf.py`, `hardcode_audit.py` с явным блоком слепых пятен, сбалансированный `vk_spirits/rr_fg_index.json` по `rhea` / `metanetx` / `uspto` и compute-шейдеры на чистом C в `vk_spirits/`):

- **Stage 1 (`qcfb_score.comp`, 3 424 B):** все `144 140` молекул (`B + hinge(Phi)`) за **10.39 ms** (`13.88 M mol/s`); 4 async compute-очереди (`576 560` оценок) за **26.76 ms** (`21.55 M mol/s`), `max|gpu-cpu| = 1.91e-06`.
- **Stage 2 (`qcfb_v4_tiled.comp`, 5 080 B):** точный билинейный `dG1 + dG2` по `K = 4096` за **250.15 ms** (против **822.75 ms** на CPU NumPy, **в 3.29× быстрее**), `max|dG_gpu - dG_cpu| = 1.43e-06`, `top5_match = True`.
- **Строгий контракт поиска:** автопринятие только при точном совпадении (`[OK | source]`), частичные `LIKE`-совпадения выводят список `1..5`, а отсутствие имени всегда печатает `[?]` даже в pipe-режиме.

![chronoshelf аудит и RADV RAVEN демо](assets/01_audit_demo.png)

![chronoshelf helpAI справка](assets/02_help_ai.png)

![chronoshelf строгий поиск и pipe-контракт](assets/03_pipe_contract.png)

DOI: IQE (`10.48550/arXiv.2211.15120`), PaRoutes (`10.1039/D2DD00015F`), RetroRules 2026 (`10.1093/nar/gkaf1261`), Gao et al. (`10.1021/acscentsci.8b00357`), ORD (`10.1021/jacs.1c09820`).
