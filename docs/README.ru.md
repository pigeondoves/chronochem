[English](../README.md) | **Русский** | [简体中文](README.zh-CN.md)

# chronochem — Навигатор ретросинтеза на квазиметрическом причинном расслоении (QCFB)

Компактный оффлайн-навигатор ретросинтеза поверх замороженного MoLFormer-XL,
компактной сферы скелетов B (S^127), слоя условий/стехиометрии F (R^64),
билинейной связности Эресманна Gamma(db, f) и интервальной квазиметрики (IQE)
с леммами асимметрии, формально проверенными в чистом Lean 4 (formal/iqe_asymmetry.lean).

## Проверенные леммы Lean 4
1. Конус включения (лемма 1): d_k(u, v) = 0 <=> I_k(u) subset I_k(v) — обосновывает anti-hub штраф ширин.
2. Разложение Ходжа (лемма 2): d_IQE(u, v) - d_IQE(v, u) = Phi(u) - Phi(v).
3. Критерий обратимости (лемма 3): d_IQE(u, v) = d_IQE(v, u) <=> Phi(u) = Phi(v).
4. Телескопирование пути (лемма 4): на замкнутом цикле асимметрия равна 0; на открытом пути c -> x -> a
   линейный Phi(x) сокращается, поэтому штурман использует нелинейный конус:
   hinge = ReLU(Phi(c) - Phi(x)) + ReLU(Phi(x) - Phi(a)).

## Замеры (120 невиданных 2-шаговых деревьев PaRoutes n1, пул=1650)
- v2 (база):               fwd<rev=57.7% | AUC=0.8851 | Phi(a>b>c)=28.3% | R@1=45.0% | R@5=75.0% | R@10=81.7% | MRR=0.5858 (med=2)
- v3 (разморож. B):        fwd<rev=76.0% | AUC=0.9263 | Phi(a>b>c)=49.2% | R@1=45.0% | R@5=70.8% | R@10=78.3% | MRR=0.5735 (med=2)
- v4 (заморож. B + G/Phi): fwd<rev=76.0% | AUC=0.9196 | Phi(a>b>c)=55.8% | R@1=48.3% | R@5=76.7% | R@10=81.7% | MRR=0.6081 (med=2)

Полный оффлайн-монолит: bundle_v4_full.qcfb — 144 140 молекул (13 645 стоковых), 65.6 MB, без SQLite и PyTorch при поиске.
Сам бинарный файл публикуется в GitHub Releases вместе с SHA256SUMS.

## Быстрый старт

    pip install -e .
    qcfb-nav --lang ru --bundle /path/to/bundle_v4_full.qcfb --demo
    qcfb-nav --lang ru --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    qcfb-nav --lang ru --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1' --sb 2.0 --sg 0.5 --sh 0.25
    qcfb-nav --lang ru --add 'CC(=O)Oc1ccccc1C(=O)O' --stock

## Лицензия и источники
Код распространяется под лицензией MIT (LICENSE). Лицензии датасетов и базовой модели указаны в NOTICE.

## Точный режим vs опциональный предфильтр (важно)
По умолчанию qcfb-nav делает **честный полный проход** (--prefilter 0) по всем молекулам монолита.
Для быстрого интерактивного отклика на 144k молекул включайте 2-ступенчатый предфильтр явно:

    qcfb-nav --lang ru --prefilter 2048 --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1'
    qcfb-nav --lang ru --repl
    # Внутри --repl: /fast [K] | /exact | /lang en|ru|zh | /top N | /help | /q
