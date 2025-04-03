from osgeo import gdal, gdal_array
import numpy as np
import joblib
from UtilityFunctions import log_parameters
import rasterio

###############################################################################################################################################################################################################################################################################################################
# The first section lists all configurable inputs to the script. Note, you may have to escape forward slashes - so "\\" instead of just "\" in file system paths. It is recommended to use absolute file paths.

# Recommended to make it with the .json extension
parameter_values_log_file_path = ''

# Should be a .tif raster layer with different channels, where each each channel represents a different feature value, the NoData value should be the same across all bands in the raster and locations/pixels you do not want to classify should all have this NoData value across all bands
input_feature_data = ''

# Should point to the already trained model file in .pkl format
model_filename = ''

# Should point to a .tif file which will be the resulting ATES map
output_file = ''

# Probability output files - must follow this format, just fill in the paths to each file
# These should be specified as .tif raster layers, and they will represent the probability that a pixel belongs to a class as well as the
# maximum probability for each pixel out of all ATES classes (so that is in reality what determines the final classification outcome confidence)
probability_output_files = {
    "Simple": "",
    "Challenging": "",
    "Complex": "",
    "Extreme": "",
    "MaxProbability": ""
}

# Scaling of the input features before feeding them into the trained model - this should be done if and only if there was scaling of the input features
# when training the model, and the same type of scaling must be applied here - this should be done by saving the scaler to a .pkl file during training and
# then specifying that file here. The current CreateATES4ClassClassificationModelUsingRandomForest.py script does not support scaling, so this should be left as "none".
# Set to:
#    - "none" for no scaling or specify the path to the scaler file
scaler_file = "none"

###############################################################################################################################################################################################################################################################################################################
# Start of actual script

# Tell GDAL to throw Python exceptions, and register all drivers
gdal.UseExceptions()
gdal.AllRegister()

# Call the function to log the parameters
log_parameters(parameter_values_log_file_path, {
                "input_feature_data": input_feature_data,
                "model_filename": model_filename,
                "output_file": output_file,
                "probability_output_files": probability_output_files,
                "scaler_file": scaler_file
})

input_feature_data_file_path = input_feature_data
input_feature_data = gdal.Open(input_feature_data, gdal.GA_ReadOnly)
no_data_value_of_input = input_feature_data.GetRasterBand(1).GetNoDataValue()

input_feature_data_array = np.zeros((input_feature_data.RasterYSize, input_feature_data.RasterXSize, input_feature_data.RasterCount),
               gdal_array.GDALTypeCodeToNumericTypeCode(input_feature_data.GetRasterBand(1).DataType))
for b in range(input_feature_data_array.shape[2]):
    input_feature_data_array[:, :, b] = input_feature_data.GetRasterBand(b + 1).ReadAsArray()

valid_pixels_mask = np.all(np.isfinite(input_feature_data_array), axis=2) & np.all(input_feature_data_array != no_data_value_of_input, axis=2)
new_shape = (input_feature_data_array.shape[0] * input_feature_data_array.shape[1], input_feature_data_array.shape[2])

input_feature_data_array_reshaped = input_feature_data_array[:, :, :].reshape(new_shape)

valid_pixels = input_feature_data_array_reshaped[valid_pixels_mask.ravel()]

if scaler_file.lower() != "none":
    scaler = joblib.load(scaler_file)
    valid_pixels = scaler.transform(valid_pixels)

loaded_model = joblib.load(model_filename)

no_data_value_output = np.NaN
class_predictions = np.full(input_feature_data_array.shape[:2], no_data_value_output, dtype='float32')
probability_maps = {name: np.full(input_feature_data_array.shape[:2], no_data_value_output, dtype='float32') for name in probability_output_files.keys()}

if len(valid_pixels) > 0:
    valid_predictions = loaded_model.predict(valid_pixels)
    class_predictions[valid_pixels_mask] = valid_predictions
    predicted_probabilities = loaded_model.predict_proba(valid_pixels)
    
    for i, class_name in enumerate(["Simple", "Challenging", "Complex", "Extreme"]):
        probability_maps[class_name][valid_pixels_mask] = predicted_probabilities[:, i]
    
    probability_maps["MaxProbability"][valid_pixels_mask] = np.max(predicted_probabilities, axis=1)

with rasterio.open(input_feature_data_file_path) as src:
    profile = src.profile
    profile.update(dtype='float32', count=1, nodata=float(no_data_value_output))

    with rasterio.open(output_file, 'w', **profile) as dst:
        dst.write(class_predictions, 1)
    
    for class_name, probability_file in probability_output_files.items():
        with rasterio.open(probability_file, 'w', **profile) as dst:
            dst.write(probability_maps[class_name], 1)
