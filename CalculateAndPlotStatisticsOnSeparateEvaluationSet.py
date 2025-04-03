import joblib
import logging
import rasterio
from osgeo import gdal
import numpy as np
from UtilityFunctions import log_parameters, calculate_and_plot_test_set_statistics

###############################################################################################################################################################################################################################################################################################################
# The first section lists all configurable inputs to the script. Note, you may have to escape forward slashes - so "\\" instead of just "\" in file system paths. It is recommended to use absolute file paths.

# Recommended to be with the .txt extension
main_log_file_path = ''

# Recommended to make it with the .json extension
parameter_values_log_file_path = ''

# this should point to a raster .tif file, where the regions that are manually classified according to experts have the ATES class as their value - remaining pixels can have any value - does not matter 
evaluation_data_filename = ''

# this should point to a raster .tif file, which has at least the regions classified above (or more pixels) classified using another classifier - must have exactly the shape and pixel size as the evaluation_data_filename
predicted_ATES_filename = ''

# Should be a list of 4 files, each representing the path to the .tif probability raster for the simple, challenging, complex, and extreme class, in that order (these are outputed by the ClassifyTifFileInto4ATESClasses.py script)
probability_raster_paths = [
"",
"",
"",
""]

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

gdal.UseExceptions()
gdal.AllRegister()

# Call the function to log the parameters
log_parameters(parameter_values_log_file_path, {
                "evaluation_data_filename": evaluation_data_filename,
                "predicted_ATES_filename": predicted_ATES_filename,
                "probability_raster_paths": probability_raster_paths,
                "confusion_matrix_path": confusion_matrix_path,
                "precision_recall_curve_path": precision_recall_curve_path,
                "precision_recall_f1score_bar_plot_path": precision_recall_f1score_bar_plot_path
})

# Read evaluation data as raster
input_evaluation_data = gdal.Open(evaluation_data_filename, gdal.GA_ReadOnly)

# Initialize an array with the input_evaluation_data
input_evaluation_data_array = input_evaluation_data.GetRasterBand(1).ReadAsArray()

expert_labelled_pixels_mask = (input_evaluation_data_array >= 1) & (input_evaluation_data_array <= 4)

# Read predicted ATES data as raster
input_predicted_ATES_data = gdal.Open(predicted_ATES_filename, gdal.GA_ReadOnly)
input_predicted_ATES_data_array = input_predicted_ATES_data.GetRasterBand(1).ReadAsArray()

# Get corresponding values from both rasters
labelled_evaluation_values = input_evaluation_data_array[expert_labelled_pixels_mask]
predicted_values = input_predicted_ATES_data_array[expert_labelled_pixels_mask]

# Read all probability rasters and stack them
probability_arrays = []
for raster_path in probability_raster_paths:
    with rasterio.open(raster_path) as src:
        probability_arrays.append(src.read(1))  # Read as 1D array

# Stack probabilities into shape (num_pixels, 4)
test_set_predictions_probabilities = np.stack(probability_arrays, axis=2)  # Shape: (row, col, 4)
test_set_predictions_probabilities = test_set_predictions_probabilities[expert_labelled_pixels_mask]

# Now calculate and plot some different types of statistics on the test set
calculate_and_plot_test_set_statistics(labelled_evaluation_values,
                                    predicted_values,
                                    test_set_predictions_probabilities, 
                                    confusion_matrix_path,
                                    precision_recall_curve_path,
                                    precision_recall_f1score_bar_plot_path)