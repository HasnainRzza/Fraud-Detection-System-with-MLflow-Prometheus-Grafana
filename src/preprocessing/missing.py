def handle_missing_values(train, test):
    
    for df in [train, test]:
        for col in df.columns:
            
            if df[col].dtype == 'object':
                df[col] = df[col].fillna('missing')
            
            else:
                median = df[col].median()
                df[col] = df[col].fillna(median)
                df[col] = df[col].fillna(-999)
    
    return train, test