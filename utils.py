import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import math
import logging

logging.basicConfig(level=logging.INFO)


def identify_skewed_features(df, threshold=0.75):
    skewed_features = []

    for col in df.columns:
        skew = df[col].skew()

        if abs(skew) > threshold:
            logging.info(f"skewed feature found: {col}")
            skewed_features.append(col)

    return df[skewed_features]


def preprocess_dataframe(df, algorithm='isolation forest'):
    # # Separate numerical and categorical features
    # numerical_df = df.select_dtypes(include=[np.number])
    # categorical_df = df.select_dtypes(include=[object, 'category'])
    #
    # encoded_df = pd.DataFrame()
    # skewed_scaled_df = pd.DataFrame()
    # scaled_df = pd.DataFrame()
    #
    # # Encoding
    # if not categorical_df.empty:
    #     encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    #     t_array = encoder.fit_transform(categorical_df)
    #     encoded_df = pd.DataFrame(t_array, columns=encoder.get_feature_names_out(categorical_df.columns))
    #
    # # Scaling
    # if algorithm == 'isolation forest':
    #     skewed_feat_df = identify_skewed_features(numerical_df)
    #
    #     # apply robust scaler if skewed features found else dont perform scaling
    #     if not skewed_feat_df.empty:
    #         scaler = RobustScaler()
    #         skewed_scaled_df = pd.DataFrame(scaler.fit_transform(skewed_feat_df), columns=skewed_feat_df.columns)
    #     else:
    #         skewed_scaled_df = numerical_df
    # else:
    #     # apply standard scaler if
    #     scaler = StandardScaler()
    #     scaled_df = pd.DataFrame(scaler.fit_transform(numerical_df), columns=numerical_df.columns)
    #
    # # Combine encoded categorical features and scaled numerical features
    # preprocessed_df = pd.concat([encoded_df, skewed_scaled_df, scaled_df], axis=1)
    #
    # return preprocessed_df

    return df


def update_shap_and_label(shap_temp, shap_value, target_ind, anomalous_windows=None):
    """
    Updates SHAP values if target variable is given
    - Consider the anomaly iff target variable is anomalous
    - Update the non-target variables contribution percentages by ignoring target variable contribution

    Args:
        shap_temp (np.array): Calculated SHAP values of all features where scores are below classification threshold
        shap_value (np.array): SHAP array filled with zeroes
        data (np.array): Input data on which prediction are to be made
        target_ind (int): index of target variable in give data
        anomalous_windows (np.array): Anomalous windows indexes where scores are below classification threshold

    Returns:
        tuple: A tuple containing two elements:
                - np.ndarray: updated SHAP values
                - np.ndarray: updated label(s)
    """
    try:
        # find rows with positive contribution of target parameter
        shap_temp = np.where((shap_temp[:, target_ind] >= 0).reshape(-1, 1), np.full((1, shap_value.shape[1]), 0), shap_temp)

        target_cont = shap_temp[:, target_ind].reshape(-1, 1)  # save target contribution

        # calculate percentage again after deleting target contribution
        shap_temp = np.delete(shap_temp, target_ind, axis=1)
        shap_temp = shap_temp / (np.sum(abs(shap_temp), axis=1, keepdims=True)) * 100
        shap_temp[np.isnan(shap_temp)] = 0  # fill nan values

        # add target column again for debugging
        shap_temp = np.hstack((shap_temp[:, :target_ind], target_cont,
                               shap_temp[:, target_ind:]))

        if anomalous_windows is not None:
            shap_value[anomalous_windows] = np.round(shap_temp, decimals=2)
            labels = np.where(shap_value[:, target_ind] == 0, 1, 0)
        else:
            shap_value = np.round(shap_temp, decimals=2)
            labels = np.where(shap_value[:, target_ind] == 0, 1, 0)[0]

        return shap_value, labels

    except Exception:
        raise


def generate_interactive_plots(data, output, contribution_flag, display=False, file_name=None, dir_path=None):
    """
    Generate plotly interactive plots and saves them into HTML file for web embedding

    Args:
        data (pd.DataFrame): raw data to be used
        output (pd.DataFrame): model result data to be used
        contribution_flag (bool): whether to plot contribution or not
        display (bool): display plots in notebook if set (default: True)
        file_name:
        dir_path:

    Returns:
        str|None: saved file path or None when file path not provided
    """
    try:
        nrows = 3 if contribution_flag else 2

        subplot_titles = ("Model Inputs", "Model Score", "Contribution")
        row_heights = tuple(np.repeat((np.round(1 / nrows, 1)), nrows))
        specs = [[{"secondary_y": True}], [{"secondary_y": True}], [{"secondary_y": True}]]

        fig = make_subplots(rows=nrows, cols=1,
                            shared_xaxes=True,
                            vertical_spacing=0.08,
                            subplot_titles=subplot_titles[:nrows],
                            row_heights=row_heights[:nrows],
                            specs=specs[:nrows]
                            )

        # Plot Input features
        color_list = px.colors.qualitative.Plotly

        for col, color_name in zip(data.columns, color_list):
            x = go.Scatter(x=data.index.values, y=data[col].values, mode='lines', name=f'{col}', legendgroup='1',
                           line=dict(color=color_name))
            fig.add_trace(x, row=1, col=1)

        # Plot Model scores
        x = go.Scatter(x=output.index.values, y=output["score"].values, mode='markers', name=f'score', legendgroup='2', marker=dict(color='Grey'))
        fig.add_trace(x, row=2, col=1)

        # Plot labels
        tmpx = output.loc[output.labels == 1].index.values
        tmpy = np.ones(len(tmpx))
        x = go.Scatter(x=tmpx, y=tmpy, mode='markers', name=f'normal', legendgroup='2', marker=dict(color='Green', size=10))
        fig.add_trace(x, row=2, col=1, secondary_y=True)

        tmpx = output.loc[output.labels == 0].index.values
        tmpy = np.ones(len(tmpx))
        x = go.Scatter(x=tmpx, y=tmpy, mode='markers', name=f'anomaly', legendgroup='2', marker=dict(color='Red', size=10))
        fig.add_trace(x, row=2, col=1, secondary_y=True)

        height, legend_gap = 700, 250
        # Plot contributions
        if contribution_flag:
            height, legend_gap = 1000, 250
            cols = [i for i in output.columns if i not in ["score", "labels"]]
            for col, color_name in zip(cols, color_list):
                x = go.Scatter(x=output.index.values, y=output[col].values, mode='lines+markers', name=f'{col}',
                               legendgroup='3', line=dict(color=color_name))
                fig.add_trace(x, row=3, col=1)

        fig.update_layout(height=height, width=1200, legend_tracegroupgap=legend_gap, template="plotly_white")
        fig.update_layout(legend=dict(groupclick="toggleitem"))
        fig.update_traces(connectgaps=True)
        fig.update_yaxes(secondary_y=True, showgrid=False, showticklabels=False)

        if display:
            fig.show()

        if not os.path.exists(dir_path):
            # If it doesn't exist, create the directory
            os.makedirs(dir_path)

        # dump plots into HTML
        if file_name is not None and dir_path is not None:
            file_path = os.path.join(dir_path, file_name)
            with open(file_path, 'w') as f:
                f.write(fig.to_html(full_html=False, include_plotlyjs='cdn'))
            return file_path

    except Exception as e:
        logging.info(f"Error occurred in generate_interactive_plots function: {e}")
        return None


def generate_splitted_plots(data_samples, output, columns_list, datetime_df, contribution_flag):
    try:
        max_features = 8
        max_rows = 50000

        num_data_rows = data_samples.shape[0]
        num_features = data_samples.shape[1]

        num_possible_plots_rows = math.ceil(num_data_rows / max_rows)

        num_possible_plots_feats = math.ceil(num_features / max_features)
        feats_in_a_plot = math.ceil(num_features / num_possible_plots_feats)
        features_sublists = [columns_list[x:x + feats_in_a_plot] for x in range(0, len(columns_list), feats_in_a_plot)]

        splitted_df_samples_data = np.array_split(data_samples, num_possible_plots_rows)
        splitted_df_output_data = np.array_split(output, num_possible_plots_rows)

        file_paths = []
        for i, (d, d_o) in enumerate(zip(splitted_df_samples_data, splitted_df_output_data)):
            temp_rows = d.copy()
            temp_rows_output = d_o.copy()

            for j, sublist in enumerate(features_sublists):
                plot_row = temp_rows[sublist].copy()
                plot_output = temp_rows_output[sublist].copy()
                plot_output[['score', 'labels']] = temp_rows_output[['score', 'labels']]

                if not datetime_df.empty:
                    dt_col = datetime_df.columns.to_list()[0]
                    temp_datetime_df_row = datetime_df[datetime_df.index.isin(plot_row.index.values)][[dt_col]]
                    plot_row.set_index(temp_datetime_df_row[dt_col].values, inplace=True)

                    temp_datetime_df_out = datetime_df[datetime_df.index.isin(plot_output.index.values)][[dt_col]]
                    plot_output.set_index(temp_datetime_df_out[dt_col].values, inplace=True)

                f_path = generate_interactive_plots(data=plot_row, output=plot_output, contribution_flag=contribution_flag,
                                                    file_name=f'model_output_{i}_{j}.html',
                                                    dir_path=os.path.join(os.path.dirname(__file__), 'static'))
                file_paths.append(f_path)

        return file_paths

    except Exception as e:
        print("Error occurred during deployment in generate_splitted_plots function: ", e)
        return None


def determine_frequency_duration(datetime_df):

    dt_col = datetime_df.columns.to_list()[0]
    timestamps = pd.to_datetime(datetime_df[dt_col]).dropna().sort_values()

    has_time = (timestamps.dt.hour != 0).any() or (timestamps.dt.minute != 0).any()

    if not has_time:
        timestamps = pd.to_datetime(timestamps.dt.date)

        n_points = len(timestamps)
        total_days = (timestamps.max() - timestamps.min()).days + 1

        desired_bins = min(50, max(5, int(n_points ** 0.5)))
        avg_spacing_days = total_days / n_points
        ideal_bin_width_days = total_days / desired_bins
        final_bin_width_days = max(ideal_bin_width_days, avg_spacing_days * 2)

        if final_bin_width_days < 2:
            freq = "D"
        elif final_bin_width_days < 7:
            freq = f"{max(1, int(round(final_bin_width_days)))}D"
        elif final_bin_width_days < 14:
            freq = "W"
        elif final_bin_width_days < 30:
            freq = f"{max(1, int(round(final_bin_width_days / 7)))}W"
        elif final_bin_width_days < 90:
            freq = f"{max(1, int(round(final_bin_width_days / 30)))}M"
        else:
            freq = f"{max(1, int(round(final_bin_width_days / 365)))}Y"

        return freq

    n_points = len(timestamps)

    duration_seconds = (timestamps.max() - timestamps.min()).total_seconds()

    max_bins = 50
    avg_spacing = duration_seconds / n_points
    desired_bins = min(max_bins, max(5, int(n_points ** 0.5)))
    ideal_bin_width = duration_seconds / desired_bins
    final_bin_width = max(ideal_bin_width, avg_spacing * 5)

    sec_in_min = 60
    sec_in_hour = 3600
    sec_in_day = 86400
    sec_in_week = 604800
    sec_in_month = 2628000
    sec_in_year = 31536000

    if final_bin_width < sec_in_min:
        freq = f"{max(1, int(round(final_bin_width)))}S"
    elif final_bin_width < sec_in_hour:
        freq = f"{max(1, int(round(final_bin_width / sec_in_min)))}T"
    elif final_bin_width < sec_in_day:
        freq = f"{max(1, int(round(final_bin_width / sec_in_hour)))}H"
    elif final_bin_width < sec_in_week:
        freq = f"{max(1, int(round(final_bin_width / sec_in_day)))}D"
    elif final_bin_width < sec_in_month:
        freq = f"{max(1, int(round(final_bin_width / sec_in_week)))}W"
    elif final_bin_width < sec_in_year:
        freq = f"{max(1, int(round(final_bin_width / sec_in_month)))}M"
    else:
        freq = f"{max(1, int(round(final_bin_width / sec_in_year)))}Y"

    return freq


def get_readable_time_label(freq):
    mapping = {
        'S': 'Second',
        'T': 'Minute',
        'H': 'Hour',
        'D': 'Day',
        'W': 'Week',
        'M': 'Month',
        'Y': 'Year'
    }

    # Extract numeric part (e.g., '3' from '3H')
    num_part = ''.join([c for c in freq if c.isdigit()])
    # Extract unit (e.g., 'H' from '3H')
    unit = ''.join([c for c in freq if c.isalpha()])

    readable_unit = mapping[unit]

    if not num_part or num_part == '1':
        # e.g., 'H' or '1H' → Hourly
        if readable_unit == "Day":
            readable_unit = "Dai"
        return f"{readable_unit}ly"
    else:
        # e.g., '3H' → Every 3 Hours
        return f"{num_part}-{readable_unit} Interval"


def generate_anom_dist_plot(output, datetime_df, anomaly_percentage):
    try:
        dt_col = datetime_df.columns.to_list()[0]

        # merge the dataframes
        merged_df = pd.merge(datetime_df, output['labels'], how='left', left_index=True, right_index=True)
        merged_df.fillna(-1, inplace=True)

        freq = determine_frequency_duration(datetime_df)

        freq_label = get_readable_time_label(freq)

        freqs_count = merged_df.groupby(pd.Grouper(key=dt_col, freq=freq))['labels'].value_counts().unstack(fill_value=0)

        for col in [0, 1, -1]:
            if col not in freqs_count.columns:
                freqs_count[col] = 0

        freqs_count['anomaly_percentage'] = (freqs_count[0] / (freqs_count[0] + freqs_count[1] + freqs_count[-1])) * 100

        anomaly_percentage_text = f'Overall Anomaly Percentage : {anomaly_percentage:.2f}%'

        trace = go.Bar(x=freqs_count.index, y=freqs_count['anomaly_percentage'])
        layout = go.Layout(title=f'{freq_label} Anomaly Percentage', xaxis=dict(title='Time'),
                           yaxis=dict(title='Anomaly Percentage'), annotations=[dict(
            text=anomaly_percentage_text,
            xref='paper', yref='paper',
            x=0.5, y=1.1,
            showarrow=False,
            font=dict(size=16, color='black')
        )
    ])
        fig = go.Figure(data=[trace], layout=layout)

        file_name = f'anomaly_dist_plot.html'
        dir_path = os.path.join(os.path.dirname(__file__), 'static')

        # dump plots into HTML
        file_path = os.path.join(dir_path, file_name)
        with open(file_path, 'w') as f:
            f.write(fig.to_html(full_html=False, include_plotlyjs='cdn'))
        return file_path

    except Exception as e:
        print("Error occurred during deployment in generate_anom_dist_plot function: ", e)
        return None
