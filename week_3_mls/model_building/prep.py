import pandas as pd
import os
import sys
from sklearn.model_selection import train_test_split

# Use the local dataset in development; use the registered dataset in production
local = '--local' in sys.argv
if local:
    dataset_path = 'week_3_mls/data/tourism.csv'
else:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=os.environ['HF_TOKEN'])
    repo_id = f"{api.whoami()['name']}/wellness-tourism-data"
    dataset_path = hf_hub_download(repo_id=repo_id, filename='tourism.csv', repo_type='dataset', token=os.environ['HF_TOKEN'])

df = pd.read_csv(dataset_path)
print('Dataset loaded successfully.')

df = df.drop_duplicates().copy()
df['Gender'] = df['Gender'].replace('Fe Male', 'Female')
df['MaritalStatus'] = df['MaritalStatus'].replace('Unmarried', 'Single')

# Remove IDs and fields generated during or after customer contact
# TypeofContact is also excluded because its availability before contact is uncertain.
df = df.drop(columns=['Unnamed: 0', 'CustomerID', 'TypeofContact',
    'DurationOfPitch', 'NumberOfFollowups', 'ProductPitched', 'PitchSatisfactionScore'], errors='ignore')

target_col = 'ProdTaken'
X = df.drop(columns=[target_col])
y = df[target_col]

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv('Xtrain.csv', index=False)
Xtest.to_csv('Xtest.csv', index=False)
ytrain.to_csv('ytrain.csv', index=False)
ytest.to_csv('ytest.csv', index=False)
print('Training:', Xtrain.shape, 'Testing:', Xtest.shape)

# Upload the prepared data in production
if not local:
    for file_path in ['Xtrain.csv', 'Xtest.csv', 'ytrain.csv', 'ytest.csv']:
        api.upload_file(path_or_fileobj=file_path, path_in_repo=file_path,
                        repo_id=repo_id, repo_type='dataset')
