from huggingface_hub import HfApi
import os

api = HfApi(token=os.environ['HF_TOKEN'])
username = api.whoami()['name']
repo_id = f"{username}/wellness-tourism-data"
repo_type = "dataset"

# Create the dataset repository if it does not exist
api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
api.upload_file(
    path_or_fileobj="week_3_mls/data/tourism.csv",
    path_in_repo="tourism.csv",
    repo_id=repo_id,
    repo_type=repo_type
)
print(f"Dataset registered: {repo_id}")
