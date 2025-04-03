from osgeo import gdal, gdal_array
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

import joblib
import logging
from UtilityFunctions import log_parameters

###############################################################################################################################################################################################################################################################################################################
# The first section lists all configurable inputs to the script. Note, you may have to escape forward slashes - so "\\" instead of just "\" in file system paths. It is recommended to use absolute file paths.
# There are sample values for some of the configurable inputs, which you are free to change.

# Recommended to be with the .txt extension
main_log_file_path = ''

# Recommended to make it with the .json extension
parameter_values_log_file_path = ''

# Should be a raster .tif layer with different channels, where each each channel represents a different feature value
input_feature_data = ''

# Should be a raster .tif layer with exactly the same shape and pixel size as the input_feature_data layer
# The only pixels taken into consideration for training are those that have values 1 - simple, 2, challenging, 3 - complex, 4 - extreme. The
# remaining pixels can have any other value.
input_training_data = ''

# Should be a .pkl file
output_model_filename = ''

# Should be a .pkl file which states where to save the test set features and their labels, so that they can be used
# for calculating statistics in the CalculateAndPlotStatisticsOnTestSet.py script
test_data_filename = ''

# The proportion of the training set that will be (at random) set aside as a test set and not seen at all during training
test_set_proportion=0.5

# These are the hyperparameter combinations to try during the Random Forest model training.
# Feel free to change this param grid. The one specified here is the one described in the NHESS research paper.
param_grid = [
    {  # When bootstrap=True, include max_samples
        'max_depth': list(range(5, 75, 5)),
        'max_features': [None, 'sqrt', 'log2'] + [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        'max_leaf_nodes': list(range(5, 55, 5)),
        'max_samples': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        'min_samples_leaf': [1, 5, 10, 15, 20],
        'min_samples_split': [2] + list(range(5, 45, 5)),
        'n_estimators': list(range(10, 110, 10)) + list(range(200, 1100, 100)),
        'bootstrap': [True],
        'class_weight': [None, 'balanced_subsample']
    },
    {  # When bootstrap=False, exclude max_samples
        'max_depth': list(range(5, 75, 5)),
        'max_features': [None, 'sqrt', 'log2'] + [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        'max_leaf_nodes': list(range(5, 55, 5)),
        'min_samples_leaf': [1, 5, 10, 15, 20],
        'min_samples_split': [2] + list(range(5, 45, 5)),
        'n_estimators': list(range(10, 110, 10)) + list(range(200, 1100, 100)),
        'bootstrap': [False],
        'class_weight': [None, 'balanced']
    }
]

# number of folds to use in the cross validation during the training
cross_validation_num_folds=3

# number of cpu cores to use during training - set to -1 to use all available ones
cpu_cores=-1

# number of random combinations to try from the param grid (no repeats occur)
n_iter_search=10000

# These are the random seeds to ensure that results are reproducable
RANDOM_SEED_FOR_TRAIN_TEST_SPLIT=109
RANDOM_SEED_FOR_MODEL_INIT = 50
RANDOM_SEED_RANDOMIZED_SEARCH_CV=100

###############################################################################################################################################################################################################################################################################################################
# Start of actual script

# Configure logging
logging.basicConfig(
    filename=main_log_file_path,  # Log file path
    level=logging.INFO,      # Log level (e.g., DEBUG, INFO, WARNING, ERROR, CRITICAL)
    format='%(asctime)s - %(levelname)s - %(message)s',  # Log format
    datefmt='%Y-%m-%d %H:%M:%S'  # Date format
)

logging.info("Starting the python script!")

# Tell GDAL to throw Python exceptions, and register all drivers
gdal.UseExceptions()
gdal.AllRegister()

# Call the function to log the parameters
log_parameters(parameter_values_log_file_path, {
                "main_log_file_path": main_log_file_path,
                "input_feature_data": input_feature_data,
                "input_training_data": input_training_data,
                "output_model_filename": output_model_filename,
                "test_set_proportion": test_set_proportion,
                "param_grid": str(param_grid),
                "cross_validation_num_folds": cross_validation_num_folds,
                "cpu_cores": cpu_cores,
                "Number of combinations to try from param grid": n_iter_search,
                "RANDOM_SEED_FOR_TRAIN_TEST_SPLIT": RANDOM_SEED_FOR_TRAIN_TEST_SPLIT,
                "RANDOM_SEED_FOR_MODEL_INIT": RANDOM_SEED_FOR_MODEL_INIT,
                "RANDOM_SEED_RANDOMIZED_SEARCH_CV": RANDOM_SEED_RANDOMIZED_SEARCH_CV
})

# Read input feature data as raster
input_feature_data = gdal.Open(input_feature_data, gdal.GA_ReadOnly)

# Read training data as raster
input_training_data = gdal.Open(input_training_data, gdal.GA_ReadOnly)


# Initialize an array with the input_feature_data
input_feature_data_array = np.zeros((input_feature_data.RasterYSize, input_feature_data.RasterXSize, input_feature_data.RasterCount),
               gdal_array.GDALTypeCodeToNumericTypeCode(input_feature_data.GetRasterBand(1).DataType))

for b in range(input_feature_data_array.shape[2]):
    input_feature_data_array[:, :, b] = input_feature_data.GetRasterBand(b + 1).ReadAsArray()

# Initialize an array with the input_training_data
input_training_data_array = input_training_data.GetRasterBand(1).ReadAsArray()

# Training data pixels are 1 (simple), 2 (challenging), 3 (complex), and 4(extreme)
number_training_samples = ((input_training_data_array == 1) | (input_training_data_array == 2) | (input_training_data_array == 3) | (input_training_data_array == 4)).sum()
logging.info('We have {n} total samples'.format(n=number_training_samples))

labels = np.unique(input_training_data_array[(input_training_data_array == 1) | (input_training_data_array == 2) | (input_training_data_array == 3) | (input_training_data_array == 4)])
logging.info('The training data include {n} classes: {classes}'.format(n=labels.size, 
                                                                classes=labels))

# X represents the input features
X = input_feature_data_array[(input_training_data_array == 1) | (input_training_data_array == 2) | (input_training_data_array == 3) | (input_training_data_array == 4), :]

# y represents the corresponding labels
y = input_training_data_array[(input_training_data_array == 1) | (input_training_data_array == 2) | (input_training_data_array == 3) | (input_training_data_array == 4)]

logging.info('The input feature matrix is sized: {sz}'.format(sz=X.shape))
logging.info('The label array is sized: {sz}'.format(sz=y.shape))
logging.info('Total observations of class 1 (Simple): {sz}'.format(sz = np.count_nonzero(y == 1)))
logging.info('Total observations of class 2 (Challenging): {sz}'.format(sz = np.count_nonzero(y == 2)))
logging.info('Total observations of class 3 (Complex): {sz}'.format(sz = np.count_nonzero(y == 3)))
logging.info('Total observations of class 4 (Extreme): {sz}'.format(sz = np.count_nonzero(y == 4)))

features_training_set, features_test_set, labels_training_set, labels_test_set = train_test_split(X, y, test_size=test_set_proportion, random_state=RANDOM_SEED_FOR_TRAIN_TEST_SPLIT)

joblib.dump((features_test_set, labels_test_set), test_data_filename)

logging.info('Our X train matrix is sized: {sz}'.format(sz=features_training_set.shape))
logging.info('Our y train array is sized: {sz}'.format(sz=labels_training_set.shape))
logging.info('Our X test matrix is sized: {sz}'.format(sz=features_test_set.shape))
logging.info('Our y test array is sized: {sz}'.format(sz=labels_test_set.shape))

logging.info("The unique labels in the training set are: " + str(np.unique(labels_training_set)))
logging.info('Observations of class 1 in training set (Simple): {sz}'.format(sz = np.count_nonzero(labels_training_set == 1)))
logging.info('Observations of class 2 in training set (Challenging): {sz}'.format(sz = np.count_nonzero(labels_training_set == 2)))
logging.info('Observations of class 3 in training set (Complex): {sz}'.format(sz = np.count_nonzero(labels_training_set == 3)))
logging.info('Observations of class 4 in training set (Extreme): {sz}'.format(sz = np.count_nonzero(labels_training_set == 4)))

# Machine learning model to use
estimator = RandomForestClassifier(random_state = RANDOM_SEED_FOR_MODEL_INIT)

# Create the random search model
random_search = RandomizedSearchCV(estimator=estimator, param_distributions=param_grid, n_iter=n_iter_search, n_jobs=cpu_cores, scoring='accuracy', cv=cross_validation_num_folds, verbose=10, random_state=RANDOM_SEED_RANDOMIZED_SEARCH_CV)

# Fit the random search model
random_search.fit(features_training_set, labels_training_set)

logging.info("The best parameter combination found during the grid search is: " + str(random_search.best_params_))
best_performing_model = random_search.best_estimator_

logging.info("The feature importances are (order of features is as in the input_feature_data raster): " + str(best_performing_model.feature_importances_))

importances = best_performing_model.feature_importances_
std = np.std([tree.feature_importances_ for tree in best_performing_model.estimators_],
             axis=0)
indices = np.argsort(importances)[::-1]

logging.info("Feature ranking based on these importances:")

for f in range(X.shape[1]):
    logging.info("%d. feature %d (%f)" % (f + 1, indices[f], importances[indices[f]]))

# Save the best performing model to a file
joblib.dump(best_performing_model, output_model_filename)