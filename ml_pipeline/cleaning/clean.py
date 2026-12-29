from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _drop_rows(df, mask, counters, label):
    mask = mask.fillna(False).astype(bool)
    dropped = int(mask.sum())
    if dropped:
        counters[label] = dropped
    return df.loc[~mask].copy()


def _numeric_validate(df, column, rule, counters):
    if column not in df.columns:
        if rule.get("required", False):
            raise KeyError(f"Required column missing: {column}")
        return df

    original = df[column]
    values = pd.to_numeric(original, errors="coerce")

    invalid = original.notna() & values.isna()
    invalid |= values.notna() & ~np.isfinite(values)

    if rule.get("round_down", False):
        fractional = values.notna() & np.isfinite(values) & (values % 1 != 0)
        values = values.copy()
        values.loc[fractional] = np.floor(values.loc[fractional])

    if rule.get("integer", False):
        invalid |= values.notna() & np.isfinite(values) & (values % 1 != 0)

    out_of_range = pd.Series(False, index=df.index)
    if "min" in rule:
        if rule.get("exclusive_min", False):
            out_of_range |= values.notna() & (values <= rule["min"])
        else:
            out_of_range |= values.notna() & (values < rule["min"])
    if "max" in rule:
        if rule.get("exclusive_max", False):
            out_of_range |= values.notna() & (values >= rule["max"])
        else:
            out_of_range |= values.notna() & (values > rule["max"])

    if not rule.get("nan", True):
        df = _drop_rows(
            df, original.isna(), counters, f"{column} missing dropped"
        )
        original = df[column]
        values = values.loc[df.index]
        invalid = invalid.loc[df.index]
        out_of_range = out_of_range.loc[df.index]

    invalid_action = rule.get("invalid", "drop")
    range_action = rule.get("out_of_range", "drop")

    drop_mask = pd.Series(False, index=df.index)
    nan_mask = pd.Series(False, index=df.index)

    if invalid_action == "drop":
        drop_mask |= invalid
    else:
        nan_mask |= invalid
    if range_action == "drop":
        drop_mask |= out_of_range
    else:
        nan_mask |= out_of_range

    if drop_mask.any():
        df = _drop_rows(df, drop_mask, counters, f"{column} invalid dropped")
        values = values.loc[df.index]
        nan_mask = nan_mask.loc[df.index]

    values = values.mask(nan_mask)
    df[column] = values.astype(float)
    return df


def _apply_price_per_area_quantiles(df, cleaning, target, counters):
    rule = cleaning.get("price_per_area_quantiles")
    if not rule:
        return df
    min_ratio = rule.get("min_ratio", 10)
    upper_quantile = rule.get("upper_quantile", 0.95)
    price = pd.to_numeric(df[target], errors="coerce")
    mask = pd.Series(False, index=df.index)
    for area_column in rule.get("area_columns", []):
        if area_column not in df.columns:
            continue
        area = pd.to_numeric(df[area_column], errors="coerce")
        ratio = (price / area).replace([np.inf, -np.inf], np.nan)
        ratio = ratio.where(area > 0)
        upper = ratio.quantile(upper_quantile)
        mask |= ratio.notna() & (ratio < min_ratio)
        mask |= ratio.notna() & (ratio > upper)
    return _drop_rows(df, mask, counters, "price_per_area_quantiles dropped")


def _apply_to_nan_rules(df, cleaning, counters):
    for rule in cleaning.get("to_nan", []):
        column = rule["column"]
        if column not in df.columns:
            continue
        values = pd.to_numeric(df[column], errors="coerce").astype(float)
        mask = pd.Series(False, index=df.index)
        if "min" in rule:
            mask |= values < rule["min"]
        if "max" in rule:
            mask |= values > rule["max"]
        if "less_than_column" in rule:
            other = pd.to_numeric(
                df[rule["less_than_column"]], errors="coerce"
            ).astype(float)
            mask |= values < other
        mask = mask.fillna(False)
        if mask.any():
            df = df.copy()
            df[column] = values.mask(mask)
            counters[f"{column} set to NaN"] = int(mask.sum())
    return df


def load_raw_dataframe(config):
    """Read the parser output and merge static coordinate columns by id."""
    data_path = PROJECT_ROOT / config["data_path"]
    df = pd.read_csv(data_path)

    merge = config.get("merge")
    if merge:
        merge_path = PROJECT_ROOT / merge["path"]
        on = merge["on"]
        columns = [c for c in merge["columns"] if c not in df.columns]
        if columns:
            source = pd.read_csv(merge_path, usecols=[on] + columns)
            source = source.drop_duplicates(subset=[on], keep="first")
            df = df.merge(source, on=on, how="left", sort=False)
    return df


def apply_cleaning(df, config):
    """Apply the config-driven cleaning rules to a raw dataframe."""
    cleaning = config.get("cleaning")
    if not cleaning:
        df = df.drop(
            columns=[c for c in config.get("drop_columns", []) if c in df.columns]
        )
        return df.reset_index(drop=True)

    counters = {}
    initial_rows = len(df)
    target = config["target"]

    id_rule = cleaning.get("id")
    if id_rule:
        column = id_rule.get("column", "id")
        if column in df.columns:
            mask = pd.Series(False, index=df.index)
            if id_rule.get("drop_missing", True):
                mask |= df[column].isna()
            if id_rule.get("unique", True):
                mask |= df[column].duplicated(
                    keep=id_rule.get("keep", "first")
                )
            df = _drop_rows(df, mask, counters, "id dropped")
        elif id_rule.get("required", True):
            raise KeyError(f"Required column missing: {column}")

    for rule in cleaning.get("allowed_values", []):
        column = rule["column"]
        if column not in df.columns:
            raise KeyError(f"Required column missing: {column}")
        normalized = df[column].astype("string").str.strip().str.lower()
        allowed = {str(value).strip().lower() for value in rule["values"]}
        mask = ~normalized.isin(allowed)
        df = _drop_rows(
            df, mask, counters, f"{column} not in allowed values dropped"
        )

    target_rule = cleaning.get("target_numeric")
    if target_rule:
        values = pd.to_numeric(df[target], errors="coerce")
        valid = values.notna() & np.isfinite(values)
        if "min" in target_rule:
            if target_rule.get("exclusive_min", False):
                valid &= values > target_rule["min"]
            else:
                valid &= values >= target_rule["min"]
        if "max" in target_rule:
            if target_rule.get("exclusive_max", False):
                valid &= values < target_rule["max"]
            else:
                valid &= values <= target_rule["max"]
        df = _drop_rows(df, ~valid, counters, f"{target} invalid dropped")
        df[target] = values.loc[df.index]

    drop_columns = [
        c for c in config.get("drop_columns", []) if c in df.columns
    ]
    if drop_columns:
        df = df.drop(columns=drop_columns)

    for column, rule in cleaning.get("numeric_columns", {}).items():
        df = _numeric_validate(df, column, rule, counters)

    both_zero = cleaning.get("drop_if_all_zero")
    if both_zero:
        columns = [c for c in both_zero if c in df.columns]
        if columns:
            mask = pd.Series(True, index=df.index)
            for column in columns:
                mask &= df[column].eq(0)
            df = _drop_rows(df, mask, counters, "all zero columns dropped")

    for column, rule in cleaning.get("value_maps", {}).items():
        if column not in df.columns:
            if rule.get("required", False):
                raise KeyError(f"Required column missing: {column}")
            continue
        series = df[column].astype("string")
        if rule.get("strip", True):
            series = series.str.strip()
        if rule.get("lower", True):
            series = series.str.lower()
        mapped = series.map(rule["map"])
        if rule.get("invalid", "nan") == "drop":
            df = _drop_rows(
                df, mapped.isna(), counters, f"{column} unmapped dropped"
            )
            df[column] = mapped.loc[df.index]
        else:
            df[column] = mapped.astype(float)

    for column, rule in cleaning.get("string_columns", {}).items():
        if column not in df.columns:
            if rule.get("required", False):
                raise KeyError(f"Required column missing: {column}")
            continue
        series = df[column].astype("string")
        if rule.get("strip", True):
            series = series.str.strip()
        if rule.get("missing", "keep") == "drop":
            df = _drop_rows(
                df,
                series.isna(),
                counters,
                f"{column} missing dropped",
            )
            series = series.loc[df.index]
        df[column] = series

    binary_cfg = cleaning.get("binary_columns")
    if binary_cfg:
        explicit_columns = binary_cfg.get("columns")
        if explicit_columns is not None:
            columns = [c for c in explicit_columns if c in df.columns]
        else:
            prefixes = tuple(binary_cfg.get("prefixes", []))
            columns = [c for c in df.columns if c.startswith(prefixes)]
        fill_value = binary_cfg.get("missing_fill", 0)
        invalid_action = binary_cfg.get("invalid", "drop")
        for column in columns:
            original = df[column]
            values = pd.to_numeric(original, errors="coerce")
            invalid = original.notna() & ~values.isin([0, 1])
            if invalid_action == "drop":
                df = _drop_rows(
                    df, invalid, counters, f"{column} invalid dropped"
                )
                values = values.loc[df.index]
            else:
                values = values.mask(invalid.loc[df.index])
            df[column] = values.fillna(fill_value).astype("int8")

    df = _apply_price_per_area_quantiles(df, cleaning, target, counters)

    for column, max_value in cleaning.get("max_values", {}).items():
        if column in df.columns:
            mask = df[column].notna() & (df[column] > max_value)
            df = _drop_rows(
                df, mask, counters, f"{column} above max dropped"
            )

    price_area = cleaning.get("price_per_area")
    if price_area and price_area["area_column"] in df.columns:
        area = pd.to_numeric(
            df[price_area["area_column"]], errors="coerce"
        )
        ratio = pd.to_numeric(df[target], errors="coerce") / area
        valid = area.isna() | (
            (ratio >= price_area["min"]) & (ratio <= price_area["max"])
        )
        df = _drop_rows(df, ~valid, counters, "price_per_area dropped")

    if cleaning.get("drop_exact_duplicates"):
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        if len(df) < before:
            counters["exact duplicates dropped"] = before - len(df)

    df = _apply_to_nan_rules(df, cleaning, counters)

    if cleaning.get("median_price_for_feature_duplicates"):
        feature_cols = [c for c in df.columns if c != target]
        before = len(df)
        df = df.groupby(feature_cols, dropna=False, as_index=False, sort=False)[
            target
        ].median()
        if len(df) < before:
            counters["feature duplicates grouped"] = before - len(df)

    kept = len(df)
    if counters:
        summary = ", ".join(f"{k}={v}" for k, v in counters.items())
        print(f"Cleaning: kept {kept} of {initial_rows} rows ({summary})")
    else:
        print(f"Cleaning: kept {kept} of {initial_rows} rows (no rows dropped)")
    return df.reset_index(drop=True)
