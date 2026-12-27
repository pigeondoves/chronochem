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
