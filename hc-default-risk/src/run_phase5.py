"""python -m src.run_phase5"""
import json
import pandas as pd
from . import config as C, models as M, evaluation as E


def main():
    D = M.data(); names = json.load(open(C.RES / "feature_names.json"))
    print(json.dumps(E.ols_diagnostics(D), indent=1))
    lb = E.leaderboard(); pd.set_option("display.width", 250); print(lb.drop(columns="key").to_string(index=False))
    E.curves(D)
    lr = {n: M.load_result(n)["cv_auc_mean"] for n in E.LR_FAMILY}
    winner = max(lr, key=lr.get); print("Winning LR:", winner, lr)
    json.dump({"winner_lr": winner, "lr_cv": lr}, open(C.RES / "winner.json", "w"))
    norms, z1, z2 = E.regularization(D, names)
    print(norms); print("L1 zeroed @C=0.1:", len(z1), z1); print("L1 zeroed @C=0.01:", len(z2))
    orr = E.odds_and_errors(D, names, winner)
    print(orr.head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
