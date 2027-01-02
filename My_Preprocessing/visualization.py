
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pandas.api.types import is_numeric_dtype, is_bool_dtype


class DataVisualizer:

    def __init__(
        self,
        output_dir="visualization_results",
        max_features=12,
        max_categories=15,
        figsize=(10, 6)
    ):
        self.output_dir = output_dir
        self.max_features = max_features
        self.max_categories = max_categories
        self.figsize = figsize

        self.data = None
        self.target = None
        self.numeric_columns = []
        self.categorical_columns = []
        self.figures = []

        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    # Analyze dataset and identify column types
    def analyze(self, X, y=None):

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        if X.empty:
            raise ValueError("Dataset is empty.")

        self.data = X.copy()

        # Automatically detect numerical columns stored as strings
        for col in self.data.columns:

            if not (
                self.data[col].dtype == "object"
                or pd.api.types.is_string_dtype(self.data[col])
            ):
                continue

            original = self.data[col]

            cleaned = (
                original.astype("string")
                .str.strip()
                .str.replace(",", "", regex=False)
                .str.replace("%", "", regex=False)
            )

            converted = pd.to_numeric(
                cleaned,
                errors="coerce"
            )

            valid_count = original.notna().sum()

            if valid_count > 0:
                numeric_ratio = (
                    converted.notna().sum() / valid_count
                )

                if numeric_ratio >= 0.90:
                    self.data[col] = converted

        # Handle target
        if y is not None:

            self.target = pd.Series(y).reset_index(drop=True)

            if len(self.target) != len(self.data):
                raise ValueError(
                    "X and y must have the same number of rows."
                )

        else:
            self.target = None

        # Identify numerical columns
        self.numeric_columns = [
            col for col in self.data.columns
            if is_numeric_dtype(self.data[col])
            and not is_bool_dtype(self.data[col])
        ]

        # Identify categorical columns
        self.categorical_columns = [
            col for col in self.data.columns
            if col not in self.numeric_columns
        ]

        # Dataset overview
        print("\n========== DATASET OVERVIEW ==========")
        print("Rows:", self.data.shape[0])
        print("Columns:", self.data.shape[1])
        print("Numerical features:", len(self.numeric_columns))
        print("Categorical features:", len(self.categorical_columns))
        print("Duplicate rows:", self.data.duplicated().sum())
        print("Missing values:", self.data.isnull().sum().sum())

        print("\nNumerical columns:", self.numeric_columns)
        print("Categorical columns:", self.categorical_columns)

        return self

    # Save graph
    def _save_figure(self, fig, name):

        path = os.path.join(
            self.output_dir,
            name + ".png"
        )

        fig.savefig(
            path,
            bbox_inches="tight",
            dpi=300
        )

        self.figures.append(path)
        plt.close(fig)

        print("Saved:", path)

    # 1. Missing values graph
    def plot_missing_values(self):

        missing = self.data.isnull().sum()
        missing = missing[missing > 0]

        if missing.empty:
            print("No missing values found.")
            return

        fig, ax = plt.subplots(figsize=self.figsize)

        missing.sort_values(ascending=False).plot(
            kind="bar",
            ax=ax
        )

        ax.set_title("Missing Values Per Column")
        ax.set_xlabel("Columns")
        ax.set_ylabel("Missing Values")

        plt.xticks(rotation=45, ha="right")
        self._save_figure(fig, "missing_values")

    # 2. Numerical feature distributions
    def plot_distributions(self):

        columns = self.numeric_columns[:self.max_features]

        if not columns:
            return

        for col in columns:

            fig, ax = plt.subplots(figsize=self.figsize)

            sns.histplot(
                self.data[col].dropna(),
                kde=True,
                ax=ax
            )

            ax.set_title(f"Distribution of {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")

            self._save_figure(
                fig,
                f"distribution_{col}"
            )

    # 3. Categorical feature distributions
    def plot_categorical(self):

        columns = self.categorical_columns[:self.max_features]

        if not columns:
            return

        for col in columns:

            counts = (
                self.data[col]
                .value_counts()
                .head(self.max_categories)
            )

            if counts.empty:
                continue

            fig, ax = plt.subplots(figsize=self.figsize)

            sns.barplot(
                x=counts.index.astype(str),
                y=counts.values,
                ax=ax
            )

            ax.set_title(f"Category Distribution: {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Count")

            plt.xticks(rotation=45, ha="right")

            self._save_figure(
                fig,
                f"categorical_{col}"
            )

    # 4. Outlier detection using boxplots
    def plot_outliers(self):

        columns = self.numeric_columns[:self.max_features]

        if not columns:
            return

        for col in columns:

            fig, ax = plt.subplots(figsize=self.figsize)

            sns.boxplot(
                x=self.data[col],
                ax=ax
            )

            ax.set_title(f"Outlier Detection: {col}")
            ax.set_xlabel(col)

            self._save_figure(
                fig,
                f"outliers_{col}"
            )

    # 5. Correlation heatmap
    def plot_correlation(self):

        if len(self.numeric_columns) < 2:
            print("Not enough numerical columns for correlation.")
            return

        correlation = self.data[
            self.numeric_columns
        ].corr()

        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            ax=ax
        )

        ax.set_title("Feature Correlation Heatmap")

        self._save_figure(
            fig,
            "correlation_heatmap"
        )

    # 6. Skewness analysis
    def plot_skewness(self):

        if not self.numeric_columns:
            return

        skewness = self.data[
            self.numeric_columns
        ].skew()

        fig, ax = plt.subplots(figsize=self.figsize)

        skewness.sort_values().plot(
            kind="bar",
            ax=ax
        )

        ax.axhline(
            0,
            linestyle="--",
            color="black"
        )

        ax.set_title("Feature Skewness")
        ax.set_xlabel("Features")
        ax.set_ylabel("Skewness")

        plt.xticks(rotation=45, ha="right")

        self._save_figure(
            fig,
            "skewness"
        )

    # 7. Target variable visualization
    def plot_target(self):

        if self.target is None:
            print("No target variable provided. Skipping target plot.")
            return

        target = self.target.dropna()

        if target.empty:
            return

        fig, ax = plt.subplots(figsize=self.figsize)

        if (
            not is_numeric_dtype(target)
            or target.nunique() <= 15
        ):

            counts = target.value_counts().head(
                self.max_categories
            )

            sns.barplot(
                x=counts.index.astype(str),
                y=counts.values,
                ax=ax
            )

            ax.set_ylabel("Count")

        else:

            sns.histplot(
                target,
                kde=True,
                ax=ax
            )

            ax.set_ylabel("Frequency")

        ax.set_title("Target Variable Distribution")
        ax.set_xlabel("Target")

        plt.xticks(rotation=45, ha="right")

        self._save_figure(
            fig,
            "target_distribution"
        )

    # Generate all visualizations
    def show_all(self):

        if self.data is None:
            raise ValueError(
                "Please call analyze() before show_all()."
            )

        print("\nGenerating visualizations...\n")

        self.figures = []

        self.plot_missing_values()
        self.plot_distributions()
        self.plot_categorical()
        self.plot_outliers()
        self.plot_correlation()
        self.plot_skewness()
        self.plot_target()

        print("\n========== VISUALIZATION COMPLETE ==========")
        print("Total graphs generated:", len(self.figures))
        print("Output directory:", self.output_dir)

        return self.figures


# Run this file directly to test visualization
if __name__ == "__main__":

    df = pd.read_csv("your_dataset.csv")

    visualizer = DataVisualizer()

    visualizer.analyze(df)

    visualizer.show_all()
