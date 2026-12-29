import runpy
from pathlib import Path
import pandas as pd
import numpy as np


def test_example():
    runpy.run_path(str(Path(__file__).with_name("example.py")))


def test_held_out_mean():
    from imputer import Imputer

    X = pd.DataFrame(
        {"x": [1.0, 2.0, np.nan, 3.0] * 10, "b": [2.0, 3.0, 1.0, 0.0] * 10}
    )
    model = Imputer(
        ["x", "b"],
        [],
        imp_custom_mapping={"x": "mean"},
        save_plots=False,
        verbose=False,
    )
    model.fit(X)
    test = pd.DataFrame({"x": [np.nan, 1000.0, 7.0], "b": [1.0, 3.0, 4.0]})
    assert np.isclose(model.transform(test).x.iloc[0], 2)
    assert pd.isna(test.x.iloc[0])
