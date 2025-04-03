# machine-learning-auto-ates
This repository contains python scripts that perform various machine learning tasks for automatic avalanche terrain classification using the Avalanche Terrain Exposure scale (ATES).  There are scripts for both training of models and for evaluation of performance.

Below are the setup instructions to ensure the scripts run correctly.

These scripts require Python and several dependencies. The recommended way to set up the environment is to use [Conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda or Anaconda). If you do not have Conda installed, follow the installation steps below.

### Installing Conda on Windows

1. Download and install Miniconda from the official website:  
   [Miniconda Download Page](https://docs.conda.io/en/latest/miniconda.html)

2. During installation, select the option to **Add Miniconda to the system PATH** (optional but recommended).

3. Once installed, open **Anaconda Prompt** or **Command Prompt** and verify the installation by running:
   ```bash
   conda --version
   ```

## Setting Up the Environment

### 1. Create a Conda Environment
Run the following command in the terminal (Command Prompt or Anaconda Prompt) to create a new environment named `machine-learning-env` with Python:
```bash
conda create --name machine-learning-env python=3.9
```

This will install Python 3.9 along with the environment. Note you do not need to have python previously installed on your machine. If you do have other versions of python
on your machine, this will not interfere in any way, as this python is only for this specific conda environment.

### 2. Activate the Environment
```bash
conda activate machine-learning-env
```

### 3. Install Required Dependencies
Run the following command to install the required libraries:
```bash
conda install -c conda-forge gdal rasterio numpy=1.26 joblib matplotlib scikit-learn json
```
This ensures that numpy is installed with a version compatible with rasterio to prevent module import errors.

### 4. Ensure the `UtilityFunctions` Module is Available
Make sure the `UtilityFunctions.py` file is present in the repository at the same level as the other scripts, as it contains important helper functions required by the scripts.

## Running the Scripts
Once everything is set up, you can run the Python scripts inside the activated environment:
```bash
python script_name.py
```
Replace `script_name.py` with the actual script you want to run.
Keep in mind the parameters are located at the top sections of each script and are explained with comments.
They must be filled in prior to running each script. Follow what is said there exactly in order for the scripts to work successfully.

## Contributing
If you'd like to contribute, fork this repository and create a pull request. Let us know if you encounter any issues.
Note, this is an open source, work-in-progress code repository which may contain bugs or inaccuracies. Let us know if you find any problems with the code.

## License
This project is licensed under the GNU General Public License.

