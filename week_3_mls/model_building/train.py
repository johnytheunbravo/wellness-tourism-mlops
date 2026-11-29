import os
from huggingface_hub import HfApi, hf_hub_download
import mlflow

mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('mlops-training-experiment')

api = HfApi(token=os.environ['HF_TOKEN'])
username = api.whoami()['name']
repo_id = f"{username}/wellness-tourism-data"
