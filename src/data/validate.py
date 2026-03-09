import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def validate_data(filepath: str) -> pd.DataFrame:
    """Load and validate the raw creditcard CSV."""
    
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)

    # Check 1: Shape
    assert df.shape[1] == 31, f"Expected 31 columns, got {df.shape[1]}"
    logger.info(f"✅ Shape check passed: {df.shape}")

    # Check 2: No missing values
    missing = df.isnull().sum().sum()
    assert missing == 0, f"Found {missing} missing values"
    logger.info(f"✅ No missing values")

    # Check 3: Class column exists and has only 0 and 1
    assert set(df['Class'].unique()) == {0, 1}, "Class column must contain only 0 and 1"
    logger.info(f"✅ Class column valid")

    # Check 4: Amount is positive
    assert (df['Amount'] >= 0).all(), "Found negative Amount values"
    logger.info(f"✅ Amount column valid")

    # Check 5: Log fraud rate
    fraud_rate = df['Class'].mean() * 100
    logger.info(f"✅ Fraud rate: {fraud_rate:.4f}%")
    logger.info(f"✅ Fraud cases: {df['Class'].sum()}")
    logger.info(f"✅ Legitimate cases: {(df['Class'] == 0).sum()}")

    logger.info("✅ All validation checks passed!")
    return df

if __name__ == "__main__":
    df = validate_data("data/raw/creditcard.csv")
    print("\nData sample:")
    print(df.head(3))