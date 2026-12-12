"""python -m src.run_phase2"""
import pandas as pd
from . import config as C
from . import eda


def main():
    train = pd.read_pickle(C.DATA_PROC / "train_clean.pkl")
    print(eda.target_imbalance(train))
    eda.kde_panels(train)
    eda.default_rate_bars(train)
    t = eda.stat_tests(train)
    print(t.head(15).round(4).to_string())
    corr = eda.correlations(train)
    print(corr.head(8), corr.tail(8))
    pairs, vif = eda.multicollinearity(train)
    print(pairs.head(15)); print(vif.head(12))


if __name__ == "__main__":
    main()
