# V2G charging on EV2Gym: multi-day generalisation (ORCS 4529 Phase II)

Double DQN agents trained on many price days and tested on held-out 2022 days and 2023 days, compared with the charge-fast and charge-late heuristics, a perfect-foresight LP reference, and a 4-parameter rule policy trained by PGPE.

- `report/`: the final three-page report (`report.pdf`), editable LaTeX source (`main.tex`), supporting figures in `images/`, and earlier LaTeX drafts in `older_drafts/`
- `results/`: summary tables, per-day per-run CSVs, rule parameters, training logs, day lists
- `figures/`, `phase1/`: Phase II figures; Phase I results and plots
- `code/`: Phase II scripts

The scripts import the course-provided Phase I helper `ev2gym_rl_common.py`, which is not included. To rerun, put it in the same folder as the scripts and install `ev2gym`, `torch`, `scipy`, `pandas`, `matplotlib`. Order: `run_all.sh` -> `ev_eval_base.py` -> `ev_oracle.py` -> `ev_rule_train.py --seed 0|1|2` -> `ev_eval_agents.py` -> `ev_shield.py` -> `ev_analysis.py`. Trained DQN checkpoints are not included.

Authors: Mia Khan, Rudra Patel

## Report

The submission PDF is [report/report.pdf](report/report.pdf). Its current LaTeX source is [report/main.tex](report/main.tex), with both figures in `report/images/`. The report uses 11-point body text and 10.2-point tables, captions, and references.

To rebuild with a TeX distribution that includes `newtx`, `microtype`, `booktabs`, `titlesec`, and `caption`, run this command from the `report/` directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=report main.tex
```

For Overleaf, upload `report/main.tex` and `report/images/`, and select `main.tex` as the main document.
