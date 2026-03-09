import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def split_data(df: pd.DataFrame) -> tuple:
    """Split data into train, validation and test sets."""
    
    X = df.drop(columns=['Class'])
    y = df['Class']
    
    # First split: 80% temp, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    
    # Second split: 75% train, 25% val (of the 80%)
    # Result: 60% train, 20% val, 20% test
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    
    logger.info(f"✅ Train size: {X_train.shape[0]} | Fraud: {y_train.sum()}")
    logger.info(f"✅ Val size:   {X_val.shape[0]} | Fraud: {y_val.sum()}")
    logger.info(f"✅ Test size:  {X_test.shape[0]} | Fraud: {y_test.sum()}")
    
    # Verify fraud rate is preserved in all splits
    logger.info(f"✅ Train fraud rate: {y_train.mean()*100:.4f}%")
    logger.info(f"✅ Val fraud rate:   {y_val.mean()*100:.4f}%")
    logger.info(f"✅ Test fraud rate:  {y_test.mean()*100:.4f}%")
    
    # Save splits
    os.makedirs("data/splits", exist_ok=True)
    X_train.to_csv("data/splits/X_train.csv", index=False)
    X_val.to_csv("data/splits/X_val.csv", index=False)
    X_test.to_csv("data/splits/X_test.csv", index=False)
    y_train.to_csv("data/splits/y_train.csv", index=False)
    y_val.to_csv("data/splits/y_val.csv", index=False)
    y_test.to_csv("data/splits/y_test.csv", index=False)
    
    logger.info("✅ All splits saved to data/splits/")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    from src.data.validate import validate_data
    from src.features.engineer import engineer_features
    
    df = validate_data("data/raw/creditcard.csv")
    df = engineer_features(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)