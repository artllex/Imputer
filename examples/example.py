import numpy as np
import pandas as pd
from imputer import Imputer

X = pd.DataFrame(
    {
        "score": [2.0, 4.0, np.nan, 6.0, 8.0] * 10,
        "group": ["x", "y", "x", "x", "y"] * 10,
    }
)
model = Imputer(
    ["score"],
    ["group"],
    imp_custom_mapping={"score": "mean"},
    save_plots=False,
    verbose=False,
)
out = model.fit_transform(X)
assert out.shape == X.shape and not out.isna().any().any()
assert np.isclose(out.score.iloc[2], 5)
print(out.head())
