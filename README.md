# V2G charging on EV2Gym: multi-day generalisation (ORCS 4529 Phase II)

Double DQN agents trained on many price days and tested on held-out 2022 days and 2023 days, compared with the charge-fast and charge-late heuristics, a perfect-foresight LP reference, and a 4-parameter rule policy trained by PGPE.

- `report/`: the final three-page report (`report.pdf`), editable LaTeX source (`main.tex`), supporting figures in `images/`, and earlier LaTeX drafts in `older_drafts/`
- `results/`: summary tables, per-day per-run CSVs, rule parameters, training logs, day lists
- `figures/`, `phase1/`: Phase II figures; Phase I results and plots
- `code/`: Phase II scripts

The scripts import the course-provided Phase I helper `ev2gym_rl_common.py`, which is not included. To rerun, put it in the same folder as the scripts and install `ev2gym`, `torch`, `scipy`, `pandas`, `matplotlib`. Order: `run_all.sh` -> `ev_eval_base.py` -> `ev_oracle.py` -> `ev_rule_train.py --seed 0|1|2 --iters 60` -> `ev_eval_agents.py` -> `ev_shield.py` -> `ev_analysis.py`. Trained DQN checkpoints are not included.

Authors: Mia Khan, Rudra Patel

