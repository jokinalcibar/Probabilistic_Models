# Configuration Management
# configurations for managing paths, model parameters, and experiment setups here

# URI for accessing MLflow tracking server where experiments are logged
remote_server_uri = "./results/mlruns"

# Name to register trained model under in MLflow or similar system
registered_model_name = "Probabilistic_Models"

# Name for the MLflow run, used for logging purposes
mlflow_run_name = "Test1"

# Path to the dataset used in the project
dataset_path = "./data/raw/dataset.xlsx"

# Path to save model checkpoints during training
checkpoint_path = "saved_models/Checkpoints/aging_capacity.ckpt"

# Path to save training history data
history_path = "saved_models/History/training_history.pkl"

# General path for saved model data
data_path = "saved_models/Data"

# Path to save output images from analyses or model results
img_path = "./results/img"

# Path to store various result files
results_path = "./results"

# Path to store serialized models
models_path = "./saved_models"
