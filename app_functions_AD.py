# All imports
import traceback

import numpy as np
import pandas as pd


def agent_age_bucket(df):
    try:
        # Filter the dataframe to include only the 'agent_age' column
        df = df[['agent_age']]
        
        # Create the 'agent_age_bucket' feature using pd.cut for binning
        df['agent_age_bucket'] = pd.cut(
            df['agent_age'],
            bins=[-float('inf'), 24, 35, 45, float('inf')],
            labels=['<25', '25-35', '36-45', '>45']
        )
        
        # Return the modified dataframe
        return df
    except Exception:
        print("Error occurred in agent_age_bucket:", traceback.format_exc())
        return df


def agent_rating_zscore(df):
    try:
        # Compute the mean and standard deviation of 'agent_rating'
        mean_rating = df['agent_rating'].mean()
        std_rating = df['agent_rating'].std()

        # Calculate the z-score for 'agent_rating' and add as a new column
        df['agent_rating_zscore'] = (df['agent_rating'] - mean_rating) / std_rating

        # Return the modified DataFrame
        return df
    except Exception:
        print("Error occurred in agent_rating_zscore:", traceback.format_exc())
        return df


def haversine_distance_km(df):
    try:
        # Calculate the Haversine distance in kilometers
        # Convert degrees to radians
        lat1 = np.radians(df['store_latitude'])
        lon1 = np.radians(df['store_longitude'])
        lat2 = np.radians(df['drop_latitude'])
        lon2 = np.radians(df['drop_longitude'])

        # Haversine formula components
        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        # Earth's radius in kilometers
        earth_radius_km = 6371.0

        # Calculate distance
        df['haversine_distance_km'] = earth_radius_km * c

        return df
    except Exception:
        print("Error occurred in haversine_distance_km:", traceback.format_exc())
        return df


def order_hour_of_day(df):
    try:
        # Convert 'order_time' to datetime with the specified format
        df['order_time'] = pd.to_datetime(df['order_time'], format='%m/%d/%Y %H:%M')
        # Extract the hour from 'order_time' and create a new feature column 'order_hour_of_day'
        df['order_hour_of_day'] = df['order_time'].dt.hour
        # Return the modified DataFrame
        return df
    except Exception:
        print("Error occurred in order_hour_of_day:", traceback.format_exc())
        return df


def order_day_of_week(df):
    try:
        # Convert 'order_date' to datetime format for accurate date operations
        df['order_date'] = pd.to_datetime(df['order_date'], format='%m/%d/%Y')
        # Extract the day of the week from 'order_date' and create a new feature 'order_day_of_week'
        df['order_day_of_week'] = df['order_date'].dt.day_name()
        # Return the modified DataFrame
        return df
    except Exception:
        print("Error occurred in order_day_of_week:", traceback.format_exc())
        return df


def pickup_delay_minutes(df):
    try:
        # Convert 'order_time' and 'pickup_time' to datetime objects for accurate time difference calculation
        df['order_time'] = pd.to_datetime(df['order_time'], format='%m/%d/%Y %H:%M')
        df['pickup_time'] = pd.to_datetime(df['pickup_time'], format='%m/%d/%Y %H:%M')
        
        # Calculate the difference in minutes between 'pickup_time' and 'order_time'
        df['pickup_delay_minutes'] = (df['pickup_time'] - df['order_time']).dt.total_seconds() / 60
        
        # Return the modified DataFrame
        return df
    except Exception:
        print("Error occurred in pickup_delay_minutes:", traceback.format_exc())
        return df


def delivery_speed_kmph(df):
    try:
        # Filter the relevant columns
        columns_needed = ['store_latitude', 'store_longitude', 'drop_latitude', 'drop_longitude', 'delivery_time_hours']
        df = df[columns_needed]

        # Calculate the Haversine distance
        # Convert degrees to radians
        lat1 = np.radians(df['store_latitude'])
        lon1 = np.radians(df['store_longitude'])
        lat2 = np.radians(df['drop_latitude'])
        lon2 = np.radians(df['drop_longitude'])

        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        earth_radius_km = 6371.0
        df['Haversine_Distance_km'] = earth_radius_km * c

        # Calculate delivery speed in km/h
        # To avoid division by zero, replace zero delivery_time_hours with np.nan
        df['delivery_time_hours'] = df['delivery_time_hours'].replace(0, np.nan)
        df['delivery_speed_kmph'] = df['Haversine_Distance_km'] / df['delivery_time_hours']

        return df
    except Exception:
        print("Error occurred in delivery_speed_kmph:", traceback.format_exc())
        return df


def is_peak_hour(df):
    try:
        # Convert 'order_time' to datetime with specified format
        df['order_time'] = pd.to_datetime(df['order_time'], format='%m/%d/%Y %H:%M')
        
        # Define peak hours for delivery
        lunch_start = pd.to_datetime('11:00:00').time()
        lunch_end = pd.to_datetime('14:00:00').time()
        dinner_start = pd.to_datetime('17:00:00').time()
        dinner_end = pd.to_datetime('21:00:00').time()
        
        # Create the 'is_peak_hour' feature
        df['is_peak_hour'] = df['order_time'].dt.time.apply(
            lambda t: (lunch_start <= t <= lunch_end) or (dinner_start <= t <= dinner_end)
        )
        return df
    except Exception:
        print("Error occurred in is_peak_hour:", traceback.format_exc())
        return df


def weather_traffic_interaction(df):
    try:
        # Filter the dataframe to include only the relevant columns
        df = df[['weather', 'traffic']]
        
        # Update the datatypes of the columns to their proposed data types
        df['weather'] = df['weather'].astype(str)
        df['traffic'] = df['traffic'].astype(str)
        
        # Create the combined categorical feature by concatenating 'weather' and 'traffic'
        df['weather_traffic_interaction'] = df['weather'] + '_' + df['traffic']
        
        # Return the modified dataframe
        return df
    except Exception:
        print("Error occurred in weather_traffic_interaction:", traceback.format_exc())
        return df


def vehicle_type_encoded(df):
    try:
        # Filter the dataframe to include only the 'vehicle' column
        vehicle_df = df[['vehicle']].copy()

        # Convert 'vehicle' column to 'category' dtype explicitly
        vehicle_df['vehicle'] = vehicle_df['vehicle'].astype('category')

        # Encode categories as integers
        vehicle_df['vehicle_type_encoded'] = vehicle_df['vehicle'].cat.codes

        # Assign the encoded feature back to the original dataframe
        df['vehicle_type_encoded'] = vehicle_df['vehicle_type_encoded']
        
        # Return the modified dataframe
        return df
    except Exception:
        print("Error occurred in vehicle_type_encoded:", traceback.format_exc())
        return df


def area_category_interaction(df):
    try:
        # Convert 'area' and 'category' columns to string datatype
        df['area'] = df['area'].astype(str)
        df['category'] = df['category'].astype(str)

        # Filter to include only the required columns
        df = df[['area', 'category']]

        # Create the new feature by concatenating 'area' and 'category'
        df['area_category_interaction'] = df['area'] + '_' + df['category']
        
        # Return the modified DataFrame
        return df
    except Exception:
        print("Error occurred in area_category_interaction:", traceback.format_exc())
        return df


def pickup_to_drop_latitude_diff(df):
    try:
        # Compute the absolute difference between store_latitude and drop_latitude
        df['pickup_to_drop_latitude_diff'] = (df['store_latitude'] - df['drop_latitude']).abs()
        # Return the modified DataFrame
        return df
    except Exception:
        print("Error occurred in pickup_to_drop_latitude_diff")
        print(traceback.format_exc())
        return df


def pickup_to_drop_longitude_diff(df):
    try:
        # Filter the dataframe to include only the relevant columns
        df = df[['store_longitude', 'drop_longitude']]
        
        # Compute the absolute difference between store_longitude and drop_longitude
        df['pickup_to_drop_longitude_diff'] = (df['store_longitude'] - df['drop_longitude']).abs()
        
        # Return the modified dataframe
        return df
    except Exception:
        print("Error occurred in pickup_to_drop_longitude_diff")
        print(traceback.format_exc())
        return df


