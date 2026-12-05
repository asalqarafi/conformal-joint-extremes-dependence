# Split conformal miscoverage under hidden Markov dependence

Code, results, figures and LaTeX sources for the article

> B. Almogadwy and A. Alqarafi, *A Second-Order Expansion of Split Conformal Miscoverage under Hidden Markov Dependence, with Application to Joint Extremes* (manuscript for *Mathematics*, MDPI).

The compiled manuscript is in `manuscript/main.pdf`.

## Contents

| Path | What it holds |
|---|---|
| `manuscript/` | LaTeX sources (MDPI class), bibliography, figures (`figures/*.pdf`, `*.png`) and the compiled PDF |
| `code/hmm_exact2.py` | Exact miss probability of split conformal prediction for hidden Markov scores (Algorithm 2), and the boundary sums from the fundamental matrix |
| `code/ordered_exact.py` | Exact recursion for ordered emission supports (floating point and exact rationals), the predicted coefficients, and the exact miss probability of the corrected rank |
| `code/diff_check.py` | First differences of the conditional rank probabilities (the lemma of Section 3.6) by quadrature |
| `code/tail_limits.py` | Boundary sums at small levels for the switching model |
| `code/var_boundary.py` | Boundary terms and finite-sample predictions for the Gaussian VAR(1) max-score |
| `code/sim_cov.py`, `code/sim_correct.py` | Monte Carlo of split conformal prediction and of the corrected rule (Algorithm 1) |
| `code/boundary_estimate.py` | Local estimator of the boundary terms and the corrected randomised rank |
| `code/app_heat.py` | Case study: joint extreme daily maximum temperature, New York and Boston |
| `code/fetch_data.sh`, `code/data.sha256` | Download of the public station records and SHA-256 check |
| `code/reproduce.sh` | Commands that regenerate every file in `results/` |
| `code/verify_paper.py` | Re-checks the computable claims of the article; prints `ALL OK` |
| `code/figures/` | One script per figure and `make_figures.sh` |
| `results/` | Outputs of the computations (JSON lines) used by the tables, figures and `verify_paper.py` |

## Data

The station records are not stored here. `code/fetch_data.sh` downloads the daily records of USW00094728 (New York Central Park) and USW00014739 (Boston Logan) from the Global Historical Climatology Network–Daily of the NOAA National Centers for Environmental Information, keeps the daily maximum temperature from 1940-01-01 to 2025-12-31 in `data/`, and checks that the extracted files are byte-identical to those used in the article.

## Reproducing

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash code/fetch_data.sh                 # case-study data (checks SHA-256)
python code/verify_paper.py             # re-checks the article against results/; prints ALL OK
bash code/figures/make_figures.sh       # regenerates manuscript/figures/ from results/
bash code/reproduce.sh                  # recomputes results/ (several hours; see the comments in the script)
cd manuscript && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Run the scripts from the repository root. Simulations use the seeds stated in `code/reproduce.sh`.

## License

Code: MIT (see `LICENSE`). Manuscript text and figures: © the authors. Fonts in `code/figures/fonts/`: GUST Font License.
