import joblib
import logging
from UtilityFunctions import log_parameters, calculate_and_plot_test_set_statistics

###############################################################################################################################################################################################################################################################################################################
# The first section lists all configurable inputs to the script. Note, you may have to escape forward slashes - so "\\" instead of just "\" in file system paths. It is recommended to use absolute file paths.

# Recommended to be with the .txt extension
main_log_file_path = ''

# Recommended to make it with the .json extension
parameter_values_log_file_path = ''

# Should be the .pkl file with already the trained model you want to use
model_filename = ''

# Should be a .pkl file which holds the test set features and their labels (outputed from the CreateATES4ClassClassificationModelUsingRandomForest.py script)
test_data_filename = ''

# Should be a vector or image format, just as .svg or .jpg
confusion_matrix_path = ''
precision_recall_curve_path = ''
precision_recall_f1score_bar_plot_path = ''

###############################################################################################################################################################################################################################################################################################################
# Start of actual script

# Configure logging
logging.basicConfig(
    filename=main_log_file_path,  # Log file path
    level=logging.INFO,      # Log level (e.g., DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(levelname)s - %(message)s',  # Log format
    datefmt='%Y-%m-%d %H:%M:%S'  # Date format
)

# Call the function to log the parameters
log_parameters(parameter_values_log_file_path, {
                "model_filename": model_filename,
                "test_data_filename": test_data_filename,
                "confusion_matrix_path": confusion_matrix_path,
                "precision_recall_curve_path": precision_recall_curve_path,
                "precision_recall_f1score_bar_plot_path": precision_recall_f1score_bar_plot_path
})

loaded_model = joblib.load(model_filename)
features_test_set, labels_test_set = joblib.load(test_data_filename)

test_set_predictions = loaded_model.predict(features_test_set)
test_set_predictions_probabilities = loaded_model.predict_proba(features_test_set)

# Now calculate and plot some different types of statistics on the test set
calculate_and_plot_test_set_statistics(labels_test_set,
                                        test_set_predictions,
                                        test_set_predictions_probabilities, 
                                        confusion_matrix_path,
                                        precision_recall_curve_path,
                                        precision_recall_f1score_bar_plot_path)