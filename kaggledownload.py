import kagglehub
import os

os.environ["KAGGLEHUB_CACHE"] = "/users/rajatsharma/Downloads/kaggle"


# Download latest version
path = kagglehub.dataset_download("moxxis/harry-potter-lstm")

print("Path to dataset files:", path)