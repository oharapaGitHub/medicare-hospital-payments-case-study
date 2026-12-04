"""Compare a database table with its published file, including missing values."""

import pandas as pd


def count_differences(saved, published, keys):
    """Count values that don't match, after sorting both tables by `keys`.

    `saved` comes from the database. `published` has the same columns, with blanks as empty text.
    A value that's missing on only one side counts as a difference. Pandas would skip it if we
    compared its nullable whole-number columns directly.
    """
    if list(saved) != list(published) or len(saved) != len(published):
        raise ValueError("The tables have different columns or numbers of rows")
    numbers = [name for name in saved if pd.api.types.is_numeric_dtype(saved[name])]
    texts = [name for name in saved if name not in numbers]
    saved, published = saved.copy(), published.copy()
    for name in numbers:
        # Ordinary decimals use NaN [not a number] for missing values, so nothing is skipped.
        saved[name] = saved[name].astype("Float64").to_numpy(dtype=float, na_value=float("nan"))
        published[name] = pd.to_numeric(published[name]).astype(float)
    saved[texts] = saved[texts].fillna("")
    saved = saved.sort_values(keys, ignore_index=True)
    published = published.sort_values(keys, ignore_index=True)
    same = (saved == published) | (saved.isna() & published.isna())
    return int((~same).sum().sum())
