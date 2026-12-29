import pandas as pd

class SchemaProfiler:
    def profile(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        row_count = len(df)
        results = []
        for col in df.columns:
            series = df[col]
            try:
                unique_count = int(series.nunique(dropna=True))
            except TypeError:
                unique_count = int(series.dropna().map(repr).nunique())
            results.append({
                "column": col,
                "dtype": str(series.dtype),
                "missing_count": int(series.isna().sum()),
                "missing_percentage": (
                    float(series.isna().mean() * 100)
                    if row_count > 0 else 0.0
                ),
                "unique_count": unique_count,
                "unique_percentage": (
                    float(unique_count / row_count * 100)
                    if row_count > 0 else 0.0
                ),
            })

        return pd.DataFrame(
            results,
            columns=[
                "column",
                "dtype",
                "missing_count",
                "missing_percentage",
                "unique_count",
                "unique_percentage",
            ],
        )