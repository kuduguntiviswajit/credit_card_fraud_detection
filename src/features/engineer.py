import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features based on business hypotheses."""
    
    df = df.copy()
    
    # Feature 1: Log transform Amount (reduces right skew)
    df['Amount_log'] = np.log1p(df['Amount'])
    
    # Feature 2: Hour of day (fraud spikes at night)
    df['Hour'] = (df['Time'] % 86400) // 3600
    
    # Feature 3: Is night transaction (2am - 4am)
    df['Is_night'] = df['Hour'].apply(lambda x: 1 if x in [2, 3, 4] else 0)
    
    # Feature 4: Is round amount (fraud indicator)
    df['Is_round_amount'] = (df['Amount'] % 10 == 0).astype(int)
    
    # Feature 5: Amount zscore (unusually large amounts)
    df['Amount_zscore'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()
    
    # Drop original Amount and Time (replaced by engineered features)
    df = df.drop(columns=['Time', 'Amount'])
    
    logger.info(f"✅ Features engineered. New shape: {df.shape}")
    logger.info(f"✅ New features: Amount_log, Hour, Is_night, Is_round_amount, Amount_zscore")
    
    return df

if __name__ == "__main__":
    df = pd.read_csv("data/raw/creditcard.csv")
    df_engineered = engineer_features(df)
    print(df_engineered.head(3))
    print(f"\nTotal features: {df_engineered.shape[1]}")