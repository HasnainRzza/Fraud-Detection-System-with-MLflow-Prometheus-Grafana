import numpy as np

def feature_engineering(train, test):
    
    train = train.copy()
    test = test.copy()
    for df in [train, test]:
        
        df['hour'] = (df['TransactionDT'] // 3600) % 24
        df['day'] = (df['TransactionDT'] // (3600*24)) % 7

        df['uid'] = df['card1'].astype(str) + "_" + df['card2'].astype(str)
        df['uid2'] = df['uid'] + "_" + df['addr1'].astype(str)

        df['email_match'] = (df['P_emaildomain'] == df['R_emaildomain']).astype(int)

        df['log_amt'] = np.log1p(df['TransactionAmt'])
    
    return train, test