"""Deploy the existing trained XGBoost pipeline to a free Static Space."""

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


# Export the fitted preprocessing steps and XGBoost model

def export_model(model):
    preprocessing, classifier = [step for _, step in model.steps]

    numeric, categorical = preprocessing.transformers_[:2]

    num_pipe, num_columns = numeric[1], list(numeric[2])
    cat_pipe, cat_columns = categorical[1], list(categorical[2])

    num_imputer, scaler = [step for _, step in num_pipe.steps]
    cat_imputer, encoder = [step for _, step in cat_pipe.steps]

    booster = classifier.get_booster()
    config = json.loads(booster.save_config())['learner']

    if config['objective']['name'] != 'binary:logistic':
        raise ValueError('Expected a binary logistic XGBoost classifier')

    if config['gradient_booster']['name'] != 'gbtree':
        raise ValueError('Expected the gbtree booster')

    base_score = json.loads(
        config['learner_model_param']['base_score']
    )

    if isinstance(base_score, list):
        base_score = base_score[0]

    return {
        'numeric': num_columns,
        'categorical': cat_columns,
        'median': num_imputer.statistics_.tolist(),
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'mode': cat_imputer.statistics_.tolist(),
        'categories': [c.tolist() for c in encoder.categories_],
        'sparse': bool(preprocessing.sparse_output_),
        'base_margin': math.log(base_score / (1 - base_score)),
        'trees': [
            json.loads(tree)
            for tree in booster.get_dump(dump_format='json')
        ],
        'threshold': 0.5
    }


# JavaScript code for model predictions in the browser

PREDICT_JS = r'''
function predict(row, m) {
    const x = [];

    function append(value) {
        x.push(
            m.sparse && value === 0
            ? NaN
            : Math.fround(value)
        );
    }

    m.numeric.forEach((name, i) => {
        const value =
            row[name] == null || row[name] === ''
            ? m.median[i]
            : Number(row[name]);

        append((value - m.mean[i]) / m.scale[i]);
    });

    m.categorical.forEach((name, i) => {
        const value =
            row[name] == null || row[name] === ''
            ? m.mode[i]
            : row[name];

        m.categories[i].forEach(
            category => append(value === category ? 1 : 0)
        );
    });

    let margin = Math.fround(m.base_margin);

    for (const tree of m.trees) {
        let node = tree;

        while (
            !Object.prototype.hasOwnProperty.call(node, 'leaf')
        ) {
            const value = x[
                Number(node.split.replace(/^f/, ''))
            ];

            const next = Number.isNaN(value)
                ? node.missing
                : (
                    value < Math.fround(node.split_condition)
                    ? node.yes
                    : node.no
                );

            node = node.children.find(
                child => child.nodeid === next
            );
        }

        margin = Math.fround(
            margin + Math.fround(node.leaf)
        );
    }

    return 1 / (1 + Math.exp(-margin));
}

if (typeof module !== 'undefined')
    module.exports = predict;
'''


# HTML frontend for customer inputs

HTML = r'''<!doctype html>
<html lang="en">

<head>

<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>Wellness Tourism Package Purchase Prediction</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #f3f6f7;
    color: #23343c;
    font: 16px system-ui, sans-serif;
}

main {
    max-width: 850px;
    margin: 36px auto;
    padding: 28px;
    background: white;
    border: 1px solid #d8e2e4;
    border-radius: 12px;
}

h1 {
    font-size: 1.7rem;
    margin: 0 0 10px;
}

p {
    line-height: 1.5;
}

form {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin: 25px 0;
}

label {
    display: flex;
    flex-direction: column;
    gap: 6px;
    font-weight: 600;
    font-size: .92rem;
}

input, select {
    width: 100%;
    padding: 10px;
    border: 1px solid #aebfc4;
    border-radius: 6px;
    font: inherit;
    background: white;
    color: #23343c;
}

button {
    grid-column: 1/-1;
    border: 0;
    border-radius: 7px;
    background: #17675d;
    color: white;
    padding: 13px;
    font: 600 16px system-ui;
    cursor: pointer;
}

button:disabled {
    opacity: .5;
    cursor: wait;
}

#result {
    padding: 16px;
    border-radius: 8px;
    background: #edf5f3;
    min-height: 52px;
}

small {
    display: block;
    line-height: 1.5;
    color: #52646b;
    margin-top: 18px;
}

@media(max-width: 580px) {
    main {
        margin: 12px;
        padding: 18px;
    }

    form {
        grid-template-columns: 1fr;
    }
}

</style>

</head>

<body>

<main>

<h1>Wellness Tourism Package Purchase Prediction</h1>

<p>
Visit with Us - Enter pre-contact customer details
to estimate purchase propensity.
</p>

<form id="customer">

<label>
Age
<input name="Age" type="number"
       min="18" max="100" value="35" required>
</label>

<label>
City Tier
<select name="CityTier" data-numeric>
    <option>1</option>
    <option>2</option>
    <option>3</option>
</select>
</label>

<label>
Occupation
<select name="Occupation"></select>
</label>

<label>
Gender
<select name="Gender"></select>
</label>

<label>
Number of People Visiting
<input name="NumberOfPersonVisiting" type="number"
       min="1" max="20" value="3" required>
</label>

<label>
Preferred Hotel Rating
<select name="PreferredPropertyStar" data-numeric>
    <option>3</option>
    <option>4</option>
    <option>5</option>
</select>
</label>

<label>
Marital Status
<select name="MaritalStatus"></select>
</label>

<label>
Trips Per Year
<input name="NumberOfTrips" type="number"
       min="0" max="50" value="3" required>
</label>

<label>
Passport
<select name="Passport" data-numeric>
    <option value="0">No</option>
    <option value="1">Yes</option>
</select>
</label>

<label>
Own Car
<select name="OwnCar" data-numeric>
    <option value="0">No</option>
    <option value="1">Yes</option>
</select>
</label>

<label>
Number of Children Visiting
<input name="NumberOfChildrenVisiting" type="number"
       min="0" max="3" value="1" required>
</label>

<label>
Designation
<select name="Designation"></select>
</label>

<label>
Monthly Income (INR)
<input name="MonthlyIncome" type="number"
       min="0" value="25000" required>
</label>

<button id="submit" disabled>
Predict Purchase
</button>

</form>

<div id="result" role="status" aria-live="polite">
Loading the trained model...
</div>

<small>
Uses the trained XGBoost pipeline and a decision threshold
of 0.5. The score is not a calibrated purchase probability
or a guarantee of Wellness Package purchase.
The model learns from historical package purchases.
Inputs are processed in your browser.
</small>

</main>

<script src="predict.js"></script>
<script src="model.js"></script>

<script>

const form = document.getElementById('customer');
const result = document.getElementById('result');

try {

    const model = window.wellnessModel;

    model.categorical.forEach((name, i) => {

        model.categories[i].forEach(category => {

            form.elements[name].add(
                new Option(category, category)
            );

        });

    });

    form.elements.NumberOfPersonVisiting.addEventListener(
        'input',
        () => {

            const children =
                form.elements.NumberOfChildrenVisiting;

            children.max =
                form.elements.NumberOfPersonVisiting.value;
        }
    );

    form.addEventListener('submit', event => {

        event.preventDefault();

        const row = Object.fromEntries(
            new FormData(form)
        );

        model.numeric.forEach(
            name => row[name] = Number(row[name])
        );

        const score = predict(row, model);

        result.textContent = (
            score >= model.threshold
            ? 'Likely to purchase'
            : 'Unlikely to purchase'
        ) + ' | Model score: '
          + (score * 100).toFixed(2) + '%';

    });

    document.getElementById('submit').disabled = false;

    result.textContent = 'Ready to predict.';

} catch (error) {

    result.textContent =
        'Model could not be loaded: ' + error.message;

}

</script>

</body>
</html>
'''


# Hugging Face Space configuration

README = '''---
title: Wellness Tourism Prediction
sdk: static
app_file: index.html
---

# Wellness Tourism Prediction

The trained XGBoost model and its fitted preprocessing
run in the browser.

No customer dataset or access token is published in this Space.
'''


# Verify browser predictions against Python predictions

def verify_predictions(model, exported, test_data, folder):

    rows = test_data[
        list(exported['numeric']) +
        list(exported['categorical'])
    ]

    rows = rows.astype(object).where(pd.notna(rows), None)

    payload = json.dumps(
        {
            'model': exported,
            'rows': rows.to_dict(orient='records')
        },
        allow_nan=False
    )

    node_code = """
const fs = require('fs');
const predict = require('./predict.js');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));

console.log(
    JSON.stringify(
        data.rows.map(row => predict(row, data.model))
    )
);
"""

    proc = subprocess.run(
        ['node', '-e', node_code],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
        cwd=folder
    )

    actual = np.array(json.loads(proc.stdout))

    expected = model.predict_proba(test_data)[:, 1]

    error = float(np.max(np.abs(actual - expected)))

    if not np.allclose(actual, expected, rtol=0, atol=1e-5):
        raise ValueError(
            f'Browser predictions differ from Python: '
            f'max error {error}'
        )

    if not np.array_equal(actual >= 0.5, expected >= 0.5):
        raise ValueError(
            'Browser classifications differ from Python'
        )

    print(
        f'Prediction check passed: {len(rows)} test rows; '
        f'max score difference {error:.8f}'
    )


# Create the static application files

def build_static_app(model, test_data, folder):

    folder = Path(folder)

    exported = export_model(model)

    (folder / 'predict.js').write_text(
        PREDICT_JS,
        encoding='utf-8'
    )

    verify_predictions(
        model,
        exported,
        test_data,
        folder
    )

    (folder / 'model.js').write_text(
        'window.wellnessModel = ' +
        json.dumps(exported, allow_nan=False) + ';',
        encoding='utf-8'
    )

    (folder / 'index.html').write_text(
        HTML,
        encoding='utf-8'
    )

    (folder / 'README.md').write_text(
        README,
        encoding='utf-8'
    )


# Download the trained model and deploy to Hugging Face

def main():

    token = os.environ['HF_TOKEN'].strip()

    api = HfApi(token=token)

    username = api.whoami()['name']

    model_repo = f'{username}/wellness-tourism-model'

    dataset_repo = f'{username}/wellness-tourism-data'

    space_repo = f'{username}/wellness-tourism-prediction'

    # Download the trained model

    model_path = hf_hub_download(
        repo_id=model_repo,
        filename='best_wellness_model.joblib',
        token=token
    )

    model = joblib.load(model_path)

    # Download testing data for prediction verification

    test_path = hf_hub_download(
        repo_id=dataset_repo,
        filename='Xtest.csv',
        repo_type='dataset',
        token=token
    )

    test_data = pd.read_csv(test_path)

    # Create the free Static Space

    with tempfile.TemporaryDirectory() as folder:

        build_static_app(
            model,
            test_data,
            folder
        )

        api.create_repo(
            repo_id=space_repo,
            repo_type='space',
            space_sdk='static',
            private=False,
            exist_ok=True
        )

        # Upload frontend and model files

        api.upload_folder(
            folder_path=folder,
            repo_id=space_repo,
            repo_type='space',
            commit_message='Deploy static XGBoost prediction application'
        )

    print(
        'Space:',
        f'https://huggingface.co/spaces/{space_repo}'
    )


if __name__ == '__main__':
    main()
