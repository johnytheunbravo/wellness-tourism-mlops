from huggingface_hub import HfApi
from pathlib import Path
import os

api = HfApi(token=os.environ['HF_TOKEN'])
username = api.whoami()['name']
repo_id = f"{username}/wellness-tourism-prediction"

app_path = Path('week_3_mls/deployment/app.py')
app_path.write_text(app_path.read_text().replace('YOUR_HF_USERNAME', username))
api.create_repo(repo_id=repo_id, repo_type='space', space_sdk='docker', private=False, exist_ok=True)
api.upload_folder(folder_path='week_3_mls/deployment', repo_id=repo_id, repo_type='space')
print('Space:', f'https://huggingface.co/spaces/{repo_id}')
