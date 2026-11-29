import os
from huggingface_hub import HfApi, hf_hub_download
import mlflow

mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('mlops-training-experiment')

api = HfApi(token=os.environ['HF_TOKEN'])
username = api.whoami()['name']
repo_id = f"{username}/wellness-tourism-data"

# Download the prepared datasets
import shutil
for file in ['Xtrain.csv', 'Xtest.csv', 'ytrain.csv', 'ytest.csv']:
    path = hf_hub_download(repo_id=repo_id, filename=file, repo_type='dataset', token=os.environ['HF_TOKEN'])
    shutil.copyfile(path, file)

# for data manipulation
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
# for model training, tuning and evaluation
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, average_precision_score, roc_auc_score
import joblib

Xtrain = pd.read_csv('Xtrain.csv')
Xtest = pd.read_csv('Xtest.csv')
ytrain = pd.read_csv('ytrain.csv')['ProdTaken']
ytest = pd.read_csv('ytest.csv')['ProdTaken']

numeric_features = ['Age', 'CityTier', 'NumberOfPersonVisiting',
    'PreferredPropertyStar', 'NumberOfTrips', 'Passport', 'OwnCar',
    'NumberOfChildrenVisiting', 'MonthlyIncome']
categorical_features = ['Occupation', 'Gender', 'MaritalStatus', 'Designation']

# Set class weight to handle class imbalance
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

# Define preprocessing steps
preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric_features),
    (make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')), categorical_features)
)

# Define base XGBoost model
xgb_model = xgb.XGBClassifier(scale_pos_weight=class_weight, random_state=42,
                              n_jobs=1, tree_method='hist', eval_metric='logloss')

# Define a small hyperparameter grid
param_grid = {
    'xgbclassifier__n_estimators': [50, 100],
    'xgbclassifier__max_depth': [3, 5],
    'xgbclassifier__learning_rate': [0.1]
}

# Model pipeline
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Hyperparameter tuning
grid_search = GridSearchCV(model_pipeline, param_grid, cv=3,
                           scoring='average_precision', n_jobs=1, verbose=2,
                           error_score='raise')
grid_search.fit(Xtrain, ytrain)

best_model = grid_search.best_estimator_
classification_threshold = 0.5

y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)
y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

train_report = classification_report(ytrain, y_pred_train, output_dict=True, zero_division=0)
test_report = classification_report(ytest, y_pred_test, output_dict=True, zero_division=0)

model_path = 'best_wellness_model.joblib'
joblib.dump(best_model, model_path)
print('Best parameters:', grid_search.best_params_)
print('Best CV average precision:', grid_search.best_score_)
print('Model saved:', model_path)

# Log each parameter combination and the best model in MLflow
with mlflow.start_run(run_name='XGBoost grid search'):
    results = grid_search.cv_results_
    for i in range(len(results['params'])):
        with mlflow.start_run(run_name=f'Trial {i+1}', nested=True):
            mlflow.log_params(results['params'][i])
            mlflow.log_metric('mean_test_score', results['mean_test_score'][i])
            mlflow.log_metric('std_test_score', results['std_test_score'][i])

    mlflow.log_params(grid_search.best_params_)
    mlflow.log_param('classification_threshold', classification_threshold)
    mlflow.log_metric('best_cv_average_precision', grid_search.best_score_)
    mlflow.log_metrics({
        'train_accuracy': train_report['accuracy'],
        'train_precision': train_report['1']['precision'],
        'train_recall': train_report['1']['recall'],
        'train_f1': train_report['1']['f1-score'],
        'test_accuracy': test_report['accuracy'],
        'test_precision': test_report['1']['precision'],
        'test_recall': test_report['1']['recall'],
        'test_f1': test_report['1']['f1-score'],
        'test_average_precision': average_precision_score(ytest, y_pred_test_proba),
        'test_roc_auc': roc_auc_score(ytest, y_pred_test_proba)
    })
    mlflow.log_artifact(model_path, artifact_path='model')
print('MLflow logging completed.')

# Upload the trained model to Hugging Face
repo_id = f"{username}/wellness-tourism-model"
api.create_repo(repo_id=repo_id, repo_type='model', private=False, exist_ok=True)
api.upload_file(path_or_fileobj=model_path, path_in_repo=model_path,
                repo_id=repo_id, repo_type='model')
print('Model uploaded:', repo_id)