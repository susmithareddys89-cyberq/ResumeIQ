from ai_engine.training.train_classifier import _aggregate_datasets
import pandas as pd

df = _aggregate_datasets()
print(f"Rows: {len(df)}")
print(f"Classes: {df['label'].nunique()}")
print("Class distribution:")
print(df['label'].value_counts())