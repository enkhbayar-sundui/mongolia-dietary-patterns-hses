# Household food consumption patterns in Mongolia: survey-weighted Bayesian latent class analysis (HSES 2024–2025)

Code and LaTeX source for the paper

> Sundui, E. and Purevtsogt, N. (2026). *Survey-weighted Bayesian latent class analysis of household food consumption patterns in Mongolia: evidence from the Household Socio-Economic Survey 2024–2025.* Preprint. PDF: [`paper/Sundui_Purevtsogt_2026_WOLCA_HSES.pdf`](paper/Sundui_Purevtsogt_2026_WOLCA_HSES.pdf)

The paper applies a weighted overfitted latent class analysis (WOLCA; Wu et al., 2024) to the 2024 and 2025 rounds of the Household Socio-Economic Survey (HSES) of the National Statistics Office of Mongolia (NSO). Sampling weights enter through a pseudo-likelihood (Savitsky & Toth, 2016), the number of classes is chosen with an overfitted Dirichlet mixture, and posterior draws are rescaled with the Williams & Savitsky (2021) adjustment so that intervals reflect stratification and clustering.

## Main results

| | HSES 2024, five patterns | Share (95% interval) |
|---|---|---|
| P1 | Mixed staples | 26.2% (22.9–29.6) |
| P2 | Traditional pastoral | 19.2% (13.8–26.0) |
| P3 | Diverse urban | 18.8% (15.6–22.6) |
| P4 | Limited variety | 18.1% (14.2–21.9) |
| P5 | Diverse, high quantity | 17.7% (14.9–20.6) |

- The design adjustment widened the intervals for class shares 2.5–5.3-fold (median parameter design effect 3.8).
- An independent fit to HSES 2025 recovered all five patterns and two additional ones.
- With the 2024 profiles held fixed, the share of urban households in P3 rose by 8.7 percentage points (5.6–11.7) between 2024 and 2025.

## Repository layout

```
scripts/01_prepare_data.py   NSO microdata (.dta) -> household files data/hh_2024.csv, data/hh_2025.csv
data/food_groups.csv         item -> food group mapping (132 items, 29 groups)
data/README.md               which NSO files are needed and where to put them
code/blca.py                 Gibbs samplers (WOLCA), label switching, Williams–Savitsky adjustment, design-based estimators
code/run_wolca.py            fits WOLCA to 2024 (seeds 31/32) and 2025 (seeds 51/52)
code/stats.py                all numbers reported in the paper -> results/stats.json and CSV tables
code/figs.py                 figures -> paper/fig/
paper/                       LaTeX source (main.tex, refs.bib, main.bbl), figures and compiled PDF
```

## Reproducing the paper

```bash
pip install -r requirements.txt
# 1. download HSES 2024 and 2025 from the NSO microdata catalogue (see data/README.md)
python scripts/01_prepare_data.py
# 2. models (about 2 minutes in total on two CPU cores)
python code/run_wolca.py 2024
python code/run_wolca.py 2025
# 3. statistics and figures
python code/stats.py
python code/figs.py
# 4. paper
cd paper && latexmk -pdf main.tex
```

Seeds are fixed, so the steps above reproduce the reported numbers exactly. Set `HSES_LCA_ROOT` to use a folder other than the repository root.

## Data

The HSES microdata are owned by the National Statistics Office of Mongolia and can be downloaded, after registration, from the NSO microdata catalogue (NADA): HSES 2024 – <https://nada.nso.mn/mn/index.php/catalog/118>, HSES 2025 – <https://nada.nso.mn/mn/index.php/catalog/125>. No household-level data are included in this repository; `.gitignore` excludes `data/`, `out/` and `results/`.

## Related

Master's thesis code (including the supervised SWOLCA and WRPC models): <https://github.com/enkhbayar-sundui/survey-weighted-bayesian-lca-mongolia>

## License

Code: MIT (see `LICENSE`). The paper text and figures are © the authors.
