# Machine Learning Task 2

## Project Overview
This project is a complete machine learning application for Future Interns Machine Learning Task 2. It includes data preprocessing, exploratory data analysis, training of multiple models, model comparison, chart generation, and a Flask-based web interface for prediction and reporting.

## Problem Statement
The goal is to build a beginner-friendly yet production-ready machine learning workflow that can ingest a dataset, train multiple classification models, compare their results, and provide predictions through a modern web application.

## Features
- Automatic dataset loading from the dataset folder
- Missing value handling, duplication removal, encoding, scaling, outlier clipping, and train/test splitting
- EDA charts including correlation matrix, distributions, target distribution, and missing values
- Training of Logistic Regression, Decision Tree, Random Forest, SVM, KNN, and XGBoost
- Automatic selection of the best-performing model
- Model persistence with Joblib
- Flask UI with home, training, prediction, results, comparison, and charts pages
- Downloadable predictions and error handling

## Technologies Used
- Python 3.10+
- Flask
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Seaborn
- XGBoost
- Joblib
- Bootstrap 5

## Dataset Description
Place your CSV dataset inside the dataset folder. The app will automatically discover the first CSV file in that directory. The target column is inferred automatically from common names such as target, label, class, y, default, and outcome. If inference fails, the last column is used.

## Installation Steps
1. Create a virtual environment
   - Windows: .venv\\Scripts\\activate
   - Linux/macOS: source .venv/bin/activate
2. Install dependencies:
   - pip install -r requirements.txt
3. Train the model:
   - python train.py
4. Start the web app:
   - python app.py

## Usage
- Open the home page and upload a dataset if needed.
- Use the Train Model action to fit the models and generate charts.
- Visit the Prediction page to score new input values.
- Review model comparison and charts on the dedicated pages.

## Screenshots
Add screenshots of the home page, prediction page, and charts page here.

## Results
The project automatically saves:
- The best model in the models folder
- Charts in the outputs folder
- A model comparison CSV in the outputs folder
- Prediction downloads in the outputs folder

## Future Improvements
- Add support for regression tasks
- Add more advanced preprocessing pipelines
- Deploy to cloud platforms such as Render or Railway
- Add user authentication and database storage

## License
This project is licensed under the MIT License.
