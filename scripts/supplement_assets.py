from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from study_paths import EVIDENCE, SCRATCH, PAPER
from player_assets import save_rows

def main():
    gains=pd.read_csv(EVIDENCE/"gain_decomposition.csv").query('budget in [50,100,540]')
    save_rows("gain_decomposition",[[row.budget,"Scoring" if row.target=="scores" else "Conceding",row.paired_runs,f"{row.beta_vs_source_pct:.2f}",f"{row.beta_vs_women_pct:.2f}"] for row in gains.itertuples()])
    path=SCRATCH/"equivalent_budget/equivalent_budget_diagnostics.csv"
    if not path.exists():
        path=EVIDENCE/'equivalent_budget_diagnostics.csv'
    if not path.exists():
        raise FileNotFoundError('Run notebook 07 or src/equivalent_budget.py before the appendix build')
    diagnostic=pd.read_csv(path)
    diagnostic.to_csv(EVIDENCE/"equivalent_budget_diagnostics.csv",index=False)
    names={"A":"M-1.59M","B":"M-3.09M","C":"M-4.58M"}
    def count(value):
        return "$>540$" if np.isposinf(value) else "$<50$" if np.isneginf(value) else f"{value:.0f}"
    save_rows("equivalent_budget",[[names[row.source],"Scoring" if row.target=="scores" else "Conceding",count(row.point),f"[{count(row.lower)}, {count(row.upper)}]",f"{100*row.in_range_share:.1f}"] for row in diagnostic.itertuples()])

if __name__=="__main__":
    main()
