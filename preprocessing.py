import importlib
import inspect
import sys
import json
import pickle

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd


def drop_inf_containing_rows(df):
    try:
        if df.empty:
            return df

        # remove rows containing infinite values
        df = df[~((df.isin([np.inf]).any(axis=1)) | (df.isin([-np.inf]).any(axis=1)))]

        return df

    except Exception as e:
        print("error while dropping unnecessary features during deployment: ", e)
        return df


def handle_inf_entries(df):
    try:
        large_value = 1e5
        threshold = 0.3
        if df.empty:
            return df

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in numeric_cols:
            col_inf_mask = np.isinf(df[col])
            inf_count = col_inf_mask.sum()
            total_count = len(df)
            inf_ratio = inf_count / total_count

            if inf_ratio > threshold:
                print(f"Dropping column '{col}' ({inf_ratio:.2%} inf values).")
                df = df.drop(columns=[col])
            elif inf_count > 0:
                print(f"Replacing {inf_count} inf values in '{col}' with {large_value}.")
                df.loc[col_inf_mask, col] = np.where(df.loc[col_inf_mask, col] > 0, large_value, -large_value) # preserve sign

        return df

    except Exception as e:
        print("error while dropping unnecessary features during deployment: ", e)
        return df



def handle_missing_values(df):
    """
    Handles missing values in a pandas DataFrame by using appropriate imputation techniques
    for numerical and categorical columns.

    Parameters:
    df (pd.DataFrame): The input DataFrame with missing values.

    Returns:
    pd.DataFrame: A new DataFrame with missing values handled.
    """
    try:
        # if empty dataframe in parameter
        if df.empty:
            return df

        # Separate numerical and categorical columns
        numerical_cols, categorical_cols = [], []

        try:
            timedelta_cols = df.select_dtypes(include=['timedelta']).columns
            for col in timedelta_cols:
                df[col] = df[col].dt.total_seconds()

            numerical_cols = df.select_dtypes(include=[np.number]).columns.to_list()
            categorical_cols = df.select_dtypes(exclude=[np.number, np.datetime64, 'datetime', 'datetime64']).columns.to_list()
        except ValueError as e:
            numerical_cols, categorical_cols = [], []

        # Create imputers for numerical and categorical columns
        # For numerical columns, let's use the mean to fill in missing values
        numerical_imputer = SimpleImputer(strategy='mean')

        # For categorical columns, we'll use the most frequent value (mode)
        categorical_imputer1 = SimpleImputer(strategy='constant', fill_value='UNKNOWN', missing_values=pd.NA)
        categorical_imputer2 = SimpleImputer(strategy='constant', fill_value='UNKNOWN', missing_values=np.nan)

        # Impute the missing values
        if numerical_cols:
            df[numerical_cols] = numerical_imputer.fit_transform(df[numerical_cols])
        if categorical_cols:
            df[categorical_cols] = categorical_imputer1.fit_transform(df[categorical_cols])
            df[categorical_cols] = categorical_imputer2.fit_transform(df[categorical_cols])

        return df
    except Exception as e:
        print("error while handling missing values during deployment: ", e)
        return df


def find_new_column(df, column_names):
    for c in df.columns.to_list():
        if c not in column_names:
            return c

    return None


def find_new_columns(df, column_names):
    col_list = []
    for c in df.columns.to_list():
        if c not in column_names:
            col_list.append(c)

    return col_list


def merge_x_y_in_original_column(df):
    cols_x = [c for c in df.columns if c.endswith('_x')]

    for col_x in cols_x:
        col_base = col_x[:-2]  # remove _x to get original column name
        col_y = f'{col_base}_y'

        if col_y in df.columns:
            # Merge _x and _y into single column
            df[col_base] = df[col_x].combine_first(df[col_y])
            df.drop([col_x, col_y], axis=1, inplace=True)

    return df


def add_features(data, column_names, task_names):
    module_name = "app_functions_AD"
    generated_script = importlib.reload(sys.modules[module_name]) if module_name in sys.modules else \
        importlib.import_module(module_name)

    members = inspect.getmembers(generated_script)
    funcs = [(name, member) for name, member in members if inspect.isfunction(member)]
    funcs.sort(key=lambda x: inspect.getsourcelines(x[1])[1])

    # Filter only the required task functions
    original_funcs = funcs.copy()
    funcs = [(name, member) for name, member in original_funcs if name in task_names["task_names"]]

    for name, func in funcs:
        try:
            df_from_func = func(data.copy())

            if not df_from_func.empty:
                # if number of rows are less
                if df_from_func.shape[0] < data.shape[0]:

                    # reset the index if something important in index
                    if type(df_from_func.index) != pd.RangeIndex:
                        df_from_func.reset_index(inplace=True)

                    # extract the left_on and right_on key values
                    # read config to extract required left_on and right on keys
                    with open("configs/merge_asof_mapping.json", "r") as file:
                        merge_asof_map = json.load(file)

                    left_on_param = merge_asof_map[name]['left_on_param']
                    right_on_param = merge_asof_map[name]['right_on_param']

                    # sort both the dfs by joining keys (required for merge_asof)
                    data = data.sort_values(by=left_on_param)
                    df_from_func = df_from_func.sort_values(by=right_on_param)

                    # merge the dataframes
                    data = pd.merge_asof(data, df_from_func, left_on=left_on_param, right_on=right_on_param)

                    data = merge_x_y_in_original_column(data.copy())

                    # drop the column which were added in the above merge
                    if left_on_param != right_on_param:
                        data = data.drop(columns=[right_on_param])

                    new_columns = find_new_columns(df_from_func.copy(), column_names)

                    print("new column after merge operation")

                # if shapes are equal
                elif df_from_func.shape[0] == data.shape[0]:
                    # find new column in the returned dataframe
                    new_columns = find_new_columns(df_from_func.copy(), column_names)

                    # add the column
                    if len(new_columns) > 0:
                        data[new_columns] = df_from_func[new_columns].values
                    else:
                        print("new column not found")

                column_names.extend(new_columns)

        except Exception as e:
            print(f"Error occurred during feature addition during deployment: func_name = {name}:\n{e}")
            continue

    return data


def label_encode_categorical_features(df, categorical_features):
    encoder_dict = {}

    try:
        if df.empty:
            return df, None

        # Encode each categorical feature
        for column in categorical_features:
            encoder = LabelEncoder()
            df[column] = encoder.fit_transform(df[column].astype(str))
            encoder_dict[column] = encoder

        return df, encoder_dict

    except Exception as e:
        print("error while encoding categorical features during deployment: ", e)
        return df, encoder_dict


def label_decode_categorical_features(df, categorical_features, encoder_dict):
    try:
        if df.empty:
            return df

        # Decode each categorical feature
        for column in categorical_features:
            if column in df.columns.to_list():
                encoder = encoder_dict[column]
                df[column] = encoder.inverse_transform(df[column])

        return df

    except Exception as e:
        print("error while decoding categorical features during deployment: ", e)
        return df


def basic_preprocessing(data, data_filter_flag=None, selected_features=None, task_names=None):

    try:
        # add the features in the data
        data = add_features(data.copy(), data.columns.to_list(), task_names)

    except Exception as e:
        print("Error occurred during deployment while adding features: ", e)

    # filter the features if called during inference
    data_updated = data[selected_features].copy() if (data_filter_flag and selected_features) else data.copy()

    try:
        # handle inf containing rows
        data_updated = handle_inf_entries(data_updated.copy())

        # handle missing values
        data_updated = handle_missing_values(data_updated.copy())

        # extract categorical variables and encode them
        categorical_df = data_updated.select_dtypes(include=[object, 'category', 'bool'])

        # label encode categorical columns
        data_updated, encoder_dict = label_encode_categorical_features(data_updated.copy(),
                                                                       categorical_df.columns.to_list())

        # Save the encoders dictionary to a file
        if not categorical_df.empty:
            encoder_dict['categorical_columns_list'] = categorical_df.columns.to_list()
            with open('encoder_dict.pkl', 'wb') as file:
                pickle.dump(encoder_dict, file)

    except Exception as e:
        print("Error occurred while basic preprocessing during deployment: ", e)


    return data_updated


def infer_datetime_type(format: str) -> str:
    if not format or not isinstance(format, str):
        return "unknown"

    # Include textual month formats
    date_tokens = ["%Y", "%y", "%m", "%d", "%b", "%B"]
    time_tokens = ["%H", "%I", "%M", "%S", "%p", "%z", "%Z"]

    has_date = any(t in format for t in date_tokens)
    has_time = any(t in format for t in time_tokens)

    if has_date and has_time:
        return "datetime"
    elif has_date:
        return "date-only"
    elif has_time:
        return "time-only"
    else:
        return "unknown"