

import pandas as pd
import os

def read_data_file(file_name):
    # Determine the file extension
    _, ext = os.path.splitext(file_name)
    ext = ext.lower()
    
    # Read the file based on its extension
    if ext == '.csv':
        df = pd.read_csv(file_name)
    elif ext in ['.xls', '.xlsx']:
        df = pd.read_excel(file_name)
    elif ext == '.json':
        df = pd.read_json(file_name)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    
    return df
