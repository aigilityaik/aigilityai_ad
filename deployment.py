import traceback
from utils import *
from preprocessing import *


class Deployment:

    def __init__(self, config):
        self.eval_params = config["eval_parameters"]

        # Model related variables
        self.model = None
        self.contribution_flag = None
        self.explainer_model = None
        self.target_col = None
        self.target_col_ind = -1
        self.classification_threshold = None
        self.anomaly_percentage = None


    def predict(self, data):
        """
        Predict model scores, labels and contribution for given data.
        Classification threshold is calculated using tolerance only during training mode
        Labels are marked using evaluation parameters

        Args:
            data (np.array): Data for model prediction

        Returns:
            tuple: (np.ndarray, np.ndarray, np.ndarray|None, np.ndarray) Model scores, labels, contribution values,
             window end
        """
        try:
            # score data samples
            print("calculating scores...")
            scores = self.model.score_samples(data)
            scores = np.round(scores, decimals=6)  # precision for scores

            # windowing indices for evaluation
            x = np.arange(data.shape[0])
            windowed_inds = np.lib.stride_tricks.sliding_window_view(x, self.eval_params['eval_window'])
            self.windowed_inds = windowed_inds[::self.eval_params['eval_stride']]

            wind_end = np.max(self.windowed_inds, axis=1)

            # windowing scores and evaluating each window
            windowed_scores = scores[self.windowed_inds]
            windowed_scores = np.apply_along_axis(np.percentile, 1, windowed_scores,
                                                  self.eval_params['eval_percentile'])

            # find cases with score lower than threshold and their shap values
            sample_normal = np.where(scores > self.classification_threshold)[0]
            anomalous_windows = np.where(windowed_scores < self.classification_threshold)[0]

            shap_value = None
            labels = np.where(windowed_scores < self.classification_threshold, 0, 1)
            if self.contribution_flag or self.target_col is not None:
                print("calculating SHAP...")
                # calculate shap values using shap explainer
                shap_temp = self.explainer_model.shap_values(data)

                # keep contribution of only anomalous sample
                shap_temp[sample_normal, :] = 0

                windowed_shap = shap_temp[self.windowed_inds, :]
                windowed_shap = windowed_shap[anomalous_windows]  # using only anomalous windows
                # sum the contribution of samples below classification threshold when window is anomalous
                shap_temp = np.sum(windowed_shap, axis=1)
                shap_temp = shap_temp / (np.sum(abs(shap_temp), axis=1, keepdims=True)) * 100  # calculating percentage

                shap_value = np.full((len(windowed_scores), data.shape[1]), 0, dtype=float)
                shap_value[anomalous_windows] = np.round(shap_temp, decimals=2)

                shap_value, labels = update_shap_and_label(shap_temp, shap_value, self.target_col_ind,
                                                           anomalous_windows)

            return windowed_scores, labels, shap_value, wind_end

        except Exception:
            print(f"Error while calculating scores\n {traceback.format_exc()}")


    def __call__(self, data_samples, datetime_df, model=None, explainer_model=None, classification_threshold=None,
                 contribution_flag=None):
        """
        Return table contains anomaly score for each input sample as well as contribution value

        Args:
            data_samples (dataframe): pandas dataframe containing data to be used

        Returns:
            dataframe: Data is a pandas dataframe with anomaly score and contribution value for each input sample
        """

        # Initialize variables
        output = pd.DataFrame()

        try:
            # get column names from the data
            input_columns = list(data_samples.columns.values)

            assert not data_samples.empty   # check for empty input dataframe

        except AssertionError:
            print(f"Input dataframe is empty.\n {traceback.format_exc()}")
            data_samples, input_columns = None, None

        except Exception:
            print(f"Error while extracting columns\n {traceback.format_exc()}")
            data_samples, input_columns = None, None

        # Start processing if request data is loaded
        if data_samples is not None and input_columns is not None:
            try:
                self.target_col = self.eval_params['target_col']
                self.target_col_ind = data_samples.columns.get_loc(self.target_col) if self.target_col is not None \
                    else None

                print("\nmodel deployment...")
                self.model = model
                self.explainer_model = explainer_model
                self.classification_threshold = classification_threshold
                self.contribution_flag = contribution_flag

                scores, labels, contribution, uid = self.predict(data_samples.values)  # Calculate score on data


                self.anomaly_percentage = np.round(1 - (np.sum(labels)/len(labels)), decimals=4)*100  # Calculate anomaly %
                print(f"anomaly percentage: {self.anomaly_percentage}\n")

                output = pd.DataFrame()
                if self.target_col:
                    output = pd.DataFrame(contribution, columns=input_columns)  # Add contribution
                output['score'] = scores
                output['labels'] = labels
                output.index = uid

                # read categorical encoders file if exist
                encoder_pickle_path = "encoder_dict.pkl"
                if os.path.exists(encoder_pickle_path):
                    encoders_pickle = pickle.load(open(encoder_pickle_path, 'rb'))

                    data_samples = label_decode_categorical_features(data_samples.copy(),
                                                                     encoders_pickle['categorical_columns_list'],
                                                                     encoders_pickle)

                # Visualize results
                print("generating plots...")

                if self.target_col in input_columns:
                    input_columns.remove(self.target_col)

                file_paths = generate_splitted_plots(data_samples, output, input_columns, datetime_df,
                                                     self.contribution_flag)

                anomaly_percent_dist_plot_path = ''
                if not datetime_df.empty:
                    anomaly_percent_dist_plot_path = generate_anom_dist_plot(output.copy(), datetime_df.copy(), self.anomaly_percentage)


                return output, file_paths, anomaly_percent_dist_plot_path

            except AssertionError:
                print(f"Insufficient input data. Input data size ({data_samples.shape[0]}) less than "
                                  f"eval_window size ({self.eval_params['eval_window']})")

            except Exception:
                print(f"Error in unsupervised anomaly detection pipeline while training\n {traceback.format_exc()}")

        return
