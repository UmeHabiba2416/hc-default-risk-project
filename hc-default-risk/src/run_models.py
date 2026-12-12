"""python -m src.run_models --stage tune|cv|final --models LR_L2 DT ..."""
import argparse
from . import models as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tune", "cv", "final"])
    ap.add_argument("--models", nargs="+", default=list(M.REGISTRY))
    a = ap.parse_args()
    D = M.data() if a.stage in ("tune", "final") else None
    for n in a.models:
        {"tune": lambda: M.tune(n, D), "cv": lambda: M.cv(n), "final": lambda: M.final(n, D)}[a.stage]()


if __name__ == "__main__":
    main()
