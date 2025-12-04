import pickle
import os
import json
import traceback
import logging
import sys

from flask import Flask, request, jsonify

from preprocessing import *
from deployment import *
from data_loader import *

import warnings
warnings.filterwarnings("ignore")

# Configure logging to output to stdout/stderr (for Docker logs)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()  # This ensures logs go to stdout/stderr (Docker logs)
    ]
)
logger = logging.getLogger(__name__)


def check_assertions_and_read_data(carryover_details_json, file_path, original_column_mapping_dict):
    """Checks assertions related to file extension, if file is empty, and column names, 
    then reads data from the file into a DataFrame.

    Args:
        carryover_details_json (dict): dictionary containing expected column names
        file_path (str): The path to the file.

    Returns:
        pandas.DataFrame: DataFrame containing the data read from the file.

    Raises:
        AssertionError: If any of the assertions fail.
        Exception: If there is an error during file reading or assertion checks.
    """
    try:
        logger.info(f"[check_assertions_and_read_data] Starting. File path: {file_path}")
        logger.info(f"[check_assertions_and_read_data] File exists: {os.path.exists(file_path)}")
        
        data_received_df = read_data_file(file_path)
        logger.info(f"[check_assertions_and_read_data] Data read successfully. Shape: {data_received_df.shape}")

        # Renaming the columns as per generated mapping
        logger.info(f"[check_assertions_and_read_data] Original columns: {list(data_received_df.columns)}")
        logger.info(f"[check_assertions_and_read_data] Column mapping dict: {original_column_mapping_dict}")
        data_received_df.rename(columns=original_column_mapping_dict, inplace=True)
        logger.info(f"[check_assertions_and_read_data] Columns after renaming: {list(data_received_df.columns)}")
        
        # Checking if file is empty
        assert data_received_df.shape[0] > 0, "File is empty"
        logger.info(f"[check_assertions_and_read_data] File is not empty. Rows: {data_received_df.shape[0]}")

        # Asserting column names
        expected_column_names = carryover_details_json["column_names"]
        received_column_names = list(set(data_received_df.columns))

        assert all(column in received_column_names for column in expected_column_names), \
        logger.info(f"[check_assertions_and_read_data] Expected columns: {expected_column_names}")
        actual_column_names = list(set(data_received_df.columns))
        logger.info(f"[check_assertions_and_read_data] Actual columns: {actual_column_names}")
        assert sorted(expected_column_names) == sorted(actual_column_names), \
            "Column names do not match or some columns are missing."

        data_received_df = data_received_df[expected_column_names]

        return data_received_df

    except AssertionError as assertion_error:
        logger.error(f"[check_assertions_and_read_data] AssertionError: {assertion_error}")
        logger.error(f"[check_assertions_and_read_data] Traceback: {traceback.format_exc()}")
        response = jsonify(str(assertion_error))
        response.status_code = 400
        return response

    except Exception as e:
        logger.error(f"[check_assertions_and_read_data] Exception: {str(e)}")
        logger.error(f"[check_assertions_and_read_data] Traceback: {traceback.format_exc()}")
        response = jsonify(str("Problem Occurred while reading file\n"))
        response.status_code = 400
        return response


def type_update(data):
    # Read dtypes info json containing
    # dtypes_info_path = os.path.join("../../AppBuilder/results/", "dtypes_info.json")
    dtype_file_path = "configs/dtypes_info.json"
    logger.info(f"[type_update] Checking dtype file: {dtype_file_path}, exists: {os.path.isfile(dtype_file_path)}")
    if os.path.isfile(dtype_file_path):
        with open(dtype_file_path, "r") as file:
            convertible_columns = json.load(file)
        logger.info(f"[type_update] Found {len(convertible_columns)} columns to convert")

        for column in convertible_columns:
            column_name = column["column_name"]
            proposed_dtype = column["proposed_data_type"]
            if "datetime" in proposed_dtype:
                date_column_type = infer_datetime_type(format=column["proposed_format"])
                if "date" in date_column_type:
                    data[column_name] = pd.to_datetime(data[column_name], format=column["proposed_format"])
                elif date_column_type == "time-only":
                    data[column_name] = pd.to_datetime(data[column_name], format=column["proposed_format"]).dt.time

            else:
                if "category" not in proposed_dtype:
                    data[column_name] = data[column_name].astype(proposed_dtype)
    else:
        logger.info(f"[type_update] Dtype file not found, skipping type updates")
    return data


def load_model_and_params():
    model_path = "models/UAD_model.pkl"
    explainer_model_path = "models/UAD_explainer_model.pkl"
    required_parameters_path = "configs/model_config.json"

    logger.info(f"[load_model_and_params] Loading models and config")
    logger.info(f"[load_model_and_params] Model path: {model_path}, exists: {os.path.exists(model_path)}")
    logger.info(f"[load_model_and_params] Explainer path: {explainer_model_path}, exists: {os.path.exists(explainer_model_path)}")
    logger.info(f"[load_model_and_params] Config path: {required_parameters_path}, exists: {os.path.exists(required_parameters_path)}")
    
    try:
        model = pickle.load(open(model_path, 'rb'))
        logger.info(f"[load_model_and_params] Model loaded successfully")
    except Exception as e:
        logger.error(f"[load_model_and_params] Error loading model: {str(e)}")
        logger.error(f"[load_model_and_params] Traceback: {traceback.format_exc()}")
        raise
    
    explainer_model = None
    try:
        logger.info(f"[load_model_and_params] Attempting to load explainer model...")
        logger.info(f"[load_model_and_params] Python version: {sys.version}")
        try:
            import numba
            logger.info(f"[load_model_and_params] Numba version: {numba.__version__}")
        except ImportError:
            logger.warning(f"[load_model_and_params] Numba not imported")
        
        # Try loading the explainer model
        # Catch ALL exceptions - Numba compatibility issues can manifest in various ways
        try:
            explainer_model = pickle.load(open(explainer_model_path, 'rb'))
            logger.info(f"[load_model_and_params] Explainer model loaded successfully")
        except Exception as e:
            error_str = str(e)
            error_msg_lower = error_str.lower()
            # Check if this is a Numba compatibility issue
            if ("code() takes at most" in error_str or 
                "numba" in error_msg_lower or 
                "unpickle" in error_msg_lower or
                "serialize" in error_msg_lower or
                isinstance(e, (TypeError, AttributeError))):
                logger.error(f"[load_model_and_params] Numba compatibility error loading explainer model: {error_str}")
                logger.error(f"[load_model_and_params] This usually means the model was pickled with a different numba/Python version")
                logger.warning(f"[load_model_and_params] Try ensuring numba version matches the training environment")
                logger.warning(f"[load_model_and_params] Setting explainer_model to None - contribution features will be disabled")
                explainer_model = None
            else:
                logger.error(f"[load_model_and_params] Error loading explainer model: {error_str}")
                logger.error(f"[load_model_and_params] Traceback: {traceback.format_exc()}")
                logger.warning(f"[load_model_and_params] Setting explainer_model to None - contribution features will be disabled")
                explainer_model = None
    except Exception as e:
        # Outer catch-all to ensure we never raise an exception
        logger.error(f"[load_model_and_params] Unexpected error loading explainer model: {str(e)}")
        logger.error(f"[load_model_and_params] Traceback: {traceback.format_exc()}")
        logger.warning(f"[load_model_and_params] Setting explainer_model to None - contribution features will be disabled")
        explainer_model = None
    
    if explainer_model is None:
        logger.warning(f"[load_model_and_params] WARNING: Explainer model is None. Contribution analysis will be disabled.")

    # read config to extract required model parameters
    try:
        with open(required_parameters_path, "r") as f:
            model_config = json.load(f)
        logger.info(f"[load_model_and_params] Model config loaded successfully: {model_config}")
    except Exception as e:
        logger.error(f"[load_model_and_params] Error loading model config: {str(e)}")
        logger.error(f"[load_model_and_params] Traceback: {traceback.format_exc()}")
        raise

    return model, explainer_model, model_config


def process_app(file_path):
    """
    Upload route for the Flask application.
    """
    logger.info(f"[process_app] ========== STARTING process_app ==========")
    logger.info(f"[process_app] File path: {file_path}")
    logger.info(f"[process_app] Current working directory: {os.getcwd()}")
    logger.info(f"[process_app] File exists: {os.path.exists(file_path) if file_path else False}")
    
    try:
        if file_path:
            logger.info(f"[process_app] File path is valid, proceeding...")
            
            # load the models and required parameters config
            logger.info(f"[process_app] Step 1: Loading models and params")
            model, explainer_model, model_config = load_model_and_params()
            logger.info(f"[process_app] Models loaded successfully")

            # load necessary params
            logger.info(f"[process_app] Step 2: Extracting model config parameters")
            classification_threshold = model_config['eval_parameters']['classification_threshold']
            contribution_flag = model_config['eval_parameters']['contribution_flag']
            datetime_col = model_config['eval_parameters']['datetime_col']
            logger.info(f"[process_app] classification_threshold: {classification_threshold}")
            logger.info(f"[process_app] contribution_flag: {contribution_flag}")
            logger.info(f"[process_app] datetime_col: {datetime_col}")

            # Read selected features list json containing selected features during features selection stage
            logger.info(f"[process_app] Step 3: Reading config files")
            selected_features_path = "configs/selected_features_list.json"
            logger.info(f"[process_app] Reading selected_features_list.json from: {selected_features_path}")
            logger.info(f"[process_app] File exists: {os.path.exists(selected_features_path)}")
            
            with open(selected_features_path, "r") as f:
                selected_features_list_json = json.load(f)
            logger.info(f"[process_app] Selected features loaded: {selected_features_list_json}")

            task_names_path = "configs/task_names.json"
            logger.info(f"[process_app] Reading task_names.json from: {task_names_path}")
            logger.info(f"[process_app] File exists: {os.path.exists(task_names_path)}")
            with open(task_names_path, "r") as file:
                task_names = json.load(file)
            logger.info(f"[process_app] Task names loaded: {task_names}")

            # Read carryover json containing carryover details such column names etc
            loader_output_path = "configs/loader_output.json"
            logger.info(f"[process_app] Reading loader_output.json from: {loader_output_path}")
            logger.info(f"[process_app] File exists: {os.path.exists(loader_output_path)}")
            with open(loader_output_path, "r") as file_name:
                carryover_details_json = json.load(file_name)
            logger.info(f"[process_app] Carryover details loaded: {carryover_details_json}")

            # Read column_rename to rename columns
            original_column_mapping_path = "configs/original_column_mapping.json"
            logger.info(f"[process_app] Reading original_column_mapping.json from: {original_column_mapping_path}")
            logger.info(f"[process_app] File exists: {os.path.exists(original_column_mapping_path)}")
            with open(original_column_mapping_path, "r") as file_name:
                original_column_mapping_dict = json.load(file_name)
            logger.info(f"[process_app] Original column mapping loaded: {original_column_mapping_dict}")

            # check input column names etc
            data_received_df = check_assertions_and_read_data(carryover_details_json, file_path, original_column_mapping_dict)

            # update the types of required columns
            data_received_df = type_update(data_received_df.copy())

            if len(datetime_col) > 0:
                data_received_df = data_received_df.sort_values(by=datetime_col).reset_index(drop=True)
                datetime_df_UAD = data_received_df[[datetime_col]]
            else:
                datetime_df_UAD = pd.DataFrame()

            # add and filter the required columns
            required_df = basic_preprocessing(data_received_df.copy(), data_filter_flag=True,
                                              selected_features=selected_features_list_json['selected_features'], task_names=task_names)
            logger.info(f"[process_app] Preprocessing complete. Required df shape: {required_df.shape}")

            # Disable contribution if explainer_model is None
            if explainer_model is None and contribution_flag:
                logger.warning(f"[process_app] Explainer model is None but contribution_flag is True. Disabling contribution.")
                contribution_flag = False
                logger.info(f"[process_app] Updated contribution_flag: {contribution_flag}")

            # Inference
            logger.info(f"[process_app] Step 8: Running inference with Deployment")
            logger.info(f"[process_app] explainer_model is None: {explainer_model is None}")
            logger.info(f"[process_app] contribution_flag: {contribution_flag}")
            deploy_node = Deployment(model_config)
            logger.info(f"[process_app] Deployment node created")
            
            deploy_scores_df, file_paths, anom_dist_path = deploy_node(required_df, datetime_df_UAD, model=model,
                                                                       explainer_model=explainer_model,
                                                                       classification_threshold=classification_threshold,
                                                                       contribution_flag=contribution_flag)
            logger.info(f"[process_app] Inference complete")
            logger.info(f"[process_app] deploy_scores_df shape: {deploy_scores_df.shape if deploy_scores_df is not None else 'None'}")
            logger.info(f"[process_app] file_paths: {file_paths}")
            logger.info(f"[process_app] anom_dist_path: {anom_dist_path}")
            logger.info(f"[process_app] anomaly_percentage: {deploy_node.anomaly_percentage}")

            deploy_output = {}
            deploy_output['anomaly_percentage'] = deploy_node.anomaly_percentage
            deploy_output['interactive_anomaly_and_contribution_plots'] = file_paths
            deploy_output['anomaly_dist_plot'] = anom_dist_path

            logger.info(f"[process_app] Step 9: Creating output dictionary")
            logger.info(f"[process_app] deploy_output: {deploy_output}")
            logger.info(f"[process_app] ========== COMPLETED process_app SUCCESSFULLY ==========")
            return deploy_output

        else:
            logger.error(f"[process_app] ERROR: File path is empty or None")
            return {}

    except Exception as e:
        logger.error(f"[process_app] ========== ERROR in process_app ==========")
        logger.error(f"[process_app] Error: {str(e)}")
        logger.error(f"[process_app] Traceback: {traceback.format_exc()}")
        return {}
