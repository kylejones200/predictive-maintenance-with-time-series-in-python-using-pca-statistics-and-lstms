"""Generated from Jupyter notebook: predictive_maintenance_RUL

Run the full notebook pipeline or import focused modules from ``rul``.
"""
from __future__ import annotations

from rul.steps import PIPELINE


def main() -> None:
    for step in PIPELINE:
        step()


if __name__ == "__main__":
    main()
