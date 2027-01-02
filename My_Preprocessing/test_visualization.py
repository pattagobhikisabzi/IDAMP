
import pandas as pd
from visualization import DataVisualizer

# Load your actual dataset
df = pd.read_csv(
    r"..\Semantic Evaluation, Normalization and Sanitization Engine\train.csv"
)
print("Dataset loaded successfully!")
print(df.head())

# Create visualizer
visualizer = DataVisualizer()

# Analyse dataset
visualizer.analyze(df)

# Generate all graphs
visualizer.show_all()
