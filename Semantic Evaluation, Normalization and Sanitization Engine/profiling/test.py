import gc
from pathlib import Path

import pandas as pd
from semantic_profiler import SemanticProfiler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(r"C:\Data\Minor Project\datasets")
SAMPLE_SIZE = 50

RESULTS_FILE = BASE_DIR / "semantic_profiling_results.csv"
REVIEW_FILE = BASE_DIR / "columns_needing_review.csv"
SUMMARY_FILE = BASE_DIR / "dataset_summary.csv"

FILES = [
    "amazon.csv",
    "Bakery Sales.csv",
    "car_prices.csv",
    "demand_forecasting.csv",
    "dirty_cafe_sales.csv",
    "Grocery_Inventory new v1.csv",
    "Grocery_Inventory_and_Sales_Dataset.csv",
    "index_1.csv",
    "inventory.csv",
    "inventory_clean.csv",
    "natural_gas_storage_inventory_2016_2024-selected-columns.csv",
    "order_details.csv",
    "retail_sales_dataset.csv",
    "retail_store_inventory.csv",
    "retail_store_sales.csv",
    "salesdaily.csv",
    "sales_data.csv",
    "train.csv",
    "Walmart_Sales.csv",
    "zara.csv",
    "zepto_v1.xlsx",
]

profiler = SemanticProfiler()

DESIRED_COLUMNS = [
    "column",
    "original_dtype",
    "inferred_dtype",
    "semantic_concept",
    "measurement_scale",
    "semantic_role",
    "unique_count",
    "unique_ratio",
    "confidence",
    "needs_review",
    "reason",
]


# --------------------------------------------------
# Load only 50 rows
# --------------------------------------------------

def load_dataset(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, nrows=SAMPLE_SIZE)

    errors = []

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                sep=None,
                engine="python",
                nrows=SAMPLE_SIZE,
            )
        except Exception as exc:
            errors.append(f"{encoding}: {exc}")

    raise RuntimeError("\n".join(errors))


# --------------------------------------------------
# Collect profiling results
# --------------------------------------------------

def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_reviews = []
    all_summaries = []

    successful = 0
    failed = 0

    for index, filename in enumerate(FILES, start=1):
        path = BASE_DIR / filename
        df = None
        report = None

        print(f"[{index}/{len(FILES)}] Profiling {filename}...")

        summary = {
            "dataset": filename,
            "sample_rows": 0,
            "total_columns": 0,
            "memory_mb": None,
            "status": "",
            "error": "",
        }

        if not path.exists():
            summary["status"] = "SKIPPED"
            summary["error"] = "File not found"
            all_summaries.append(summary)
            failed += 1
            continue

        try:
            df = load_dataset(path)

            summary["sample_rows"] = len(df)
            summary["total_columns"] = len(df.columns)
            summary["memory_mb"] = round(
                df.memory_usage(deep=True).sum() / (1024 ** 2), 2
            )

            report = profiler.profile(df)

            # Keep all available profiling fields
            output = report.copy()

            # Add dataset identification and original types
            output.insert(0, "dataset", filename)

            if "original_dtype" not in output.columns:
                output["original_dtype"] = output["column"].map(
                    lambda col: str(df[col].dtype)
                    if col in df.columns else None
                )

            # Include missing fields so all datasets have
            # a consistent CSV structure
            for col in DESIRED_COLUMNS:
                if col not in output.columns:
                    output[col] = None

            # Put important fields first; preserve extra fields too
            extra_columns = [
                col for col in output.columns
                if col not in ["dataset"] + DESIRED_COLUMNS
            ]

            output = output[
                ["dataset"] + DESIRED_COLUMNS + extra_columns
            ]

            all_results.append(output)

            # Collect columns needing review
            if "needs_review" in report.columns:
                flags = (
                    report["needs_review"]
                    .fillna(False)
                    .astype(bool)
                )

                review = output.loc[flags].copy()

                if not review.empty:
                    all_reviews.append(review)

            # Count semantic roles
            if "semantic_role" in report.columns:
                role_counts = report["semantic_role"].value_counts(
                    dropna=False
                )

                for role, count in role_counts.items():
                    summary[f"role_{role}"] = int(count)

            summary["status"] = "SUCCESS"
            successful += 1

        except Exception as exc:
            summary["status"] = "ERROR"
            summary["error"] = f"{type(exc).__name__}: {exc}"
            failed += 1

            print(f"    Error: {exc}")

        finally:
            del report
            del df
            gc.collect()

        all_summaries.append(summary)

    # --------------------------------------------------
    # Save CSV files
    # --------------------------------------------------

    if all_results:
        results_df = pd.concat(all_results, ignore_index=True)
    else:
        results_df = pd.DataFrame(
            columns=["dataset"] + DESIRED_COLUMNS
        )

    if all_reviews:
        reviews_df = pd.concat(all_reviews, ignore_index=True)
    else:
        reviews_df = pd.DataFrame(
            columns=results_df.columns
        )

    summary_df = pd.DataFrame(all_summaries)

    # UTF-8 BOM helps Excel display text correctly
    results_df.to_csv(
        RESULTS_FILE, index=False, encoding="utf-8-sig"
    )

    reviews_df.to_csv(
        REVIEW_FILE, index=False, encoding="utf-8-sig"
    )

    summary_df.to_csv(
        SUMMARY_FILE, index=False, encoding="utf-8-sig"
    )

    print("\nProfiling complete!")
    print(f"Successful: {successful}")
    print(f"Failed or skipped: {failed}")
    print(f"Results: {RESULTS_FILE}")
    print(f"Review list: {REVIEW_FILE}")
    print(f"Dataset summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()