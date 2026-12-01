import argparse
from pathlib import Path
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--allow-training",action="store_true")
    arguments=parser.parse_args()
    if not arguments.allow_training:
        parser.error("The complete training design is expensive. Pass --allow-training deliberately.")
    script=Path(__file__).with_name("train.py")
    def run(stage,source="C",budget=540,seed=17,method="beta"):
        subprocess.run([sys.executable,str(script),stage,"--source",source,"--budget",str(budget),"--seed",str(seed),"--method",method,"--allow-training"],check=True)
    for source in ("A","B","C"):
        run("base",source)
    for budget in (*range(50,501,50),540):
        for seed in ((42,) if budget==540 else (17,29,43)):
            run("women",budget=budget,seed=seed)
        for seed in (17,29,43,71):
            for source in ("A","B","C"):
                for method in ("intercept","logistic","beta","context"):
                    run("adapter",source,budget,seed,method)
                run("continued",source,budget,seed)

if __name__=="__main__":
    main()
