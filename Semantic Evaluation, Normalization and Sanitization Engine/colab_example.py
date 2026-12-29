"""Minimal Colab entry point. Edit the CSV path and target if necessary."""
import pandas as pd
from pipeline import SENSEPipeline

CSV_PATH = "/content/t.csv"
USER_PROMPT = (
    "Predict annual salary using the available professional, geographical, "
    "educational, and demographic features."
)


def main():
    df = pd.read_csv(CSV_PATH)
    target_column = None  # inferred from USER_PROMPT by SENSE

    sense = SENSEPipeline()
    result = sense.run(df, USER_PROMPT, target_column=target_column)

    print("Original dataset:", df.shape)
    print("Consistent dataset:", result["consistent"].shape)
    print("Training matrix:", result["X_train"].shape)
    print("Test matrix:", result["X_test"].shape)
    print("Target dtype:", result["y_train"].dtype)
    print("Selected target:", result["target_selection"])
    print("Feature manifest:", result["feature_manifest"])

    display(result["semantic"])
    display(result["consistency_report"]["embedding_summary"])
    display(result["consistency_report"]["embedding_similarity"])
    display(result["consistency_report"]["normalization"])
    display(result["consistency_report"]["canonicalization"])
    for warning in result["warnings"]:
        print("WARNING:", warning)

    result["semantic"].to_csv("/content/sense_semantic_profile.csv", index=False)
    result["consistent"].to_csv("/content/sense_consistent_dataset.csv", index=False)
    result["X_train"].to_csv("/content/sense_X_train.csv", index=False)
    result["X_test"].to_csv("/content/sense_X_test.csv", index=False)
    selected_target = result["target_column"]
    result["y_train"].to_frame(selected_target).to_csv("/content/sense_y_train.csv", index=False)
    result["y_test"].to_frame(selected_target).to_csv("/content/sense_y_test.csv", index=False)


if __name__ == "__main__":
    main()
