# College Admissions Predictions
#### Created by Robert Buscher and Justin Weeda
#### This project uses machine learning algorithms to predict admission to college based on the information found in the genz_college_admission_prediction.csv file. The Flask web application allows a user to input their personal stats and find a prediction and model-based admission probability.

## Project Files
- modelBuilder.py -- Prepares the data, compares five models, evaluates the efficiency of the models, and saves the logistic regression model.
- app.py -- Loads the pickled model and preprocesses the data to push through to the Flask website and JSON API. 
- model.pkl -- Saved logistic regression pipeline model.
- encoder.pkl -- Saved preprocessing. Includes imputers, scaling, categorical encoding.
- templates/index.html -- Applicant input form.
- templates/result.html -- Prediction results page.
- templates/styles.css -- Project style sheet.

## Package Installs
#### Using the terminal, run the following command. 
#### pip install "Flask>=3,<4" "pandas>=2,<3" "numpy==1.26.4" "scipy==1.13.1" "matplotlib>=3.8,<3.9" "scikit-learn==1.4.2" "threadpoolctl>=3"
To download the CSV, which is only necessary if you plan to retrain the model, navigate to the following webpage: https://www.kaggle.com/code/sumedh1507/gen-z-college-admission-insights/input

## Training the Model
#### If model.pkl and encoder.pkl are already in the folder, you can skip this step and move straight to app.py. 
#### To build the pickled models, run modelBuilder.py in the project folder. The code randomly samples 50,000 rows from the dataset. 75% of these rows are used for training the model, and 25% are used to test the model. 

#### The models tested are Logistic Regression, Decision Trees, K-Nearest Neighbors, Random Forests, and Gradient Boosting. The modelBuilder.py script prints training and test results, classification reports, cross-validation scores, feature information, and failed predictions; it also shares a confusion matrix. It will then save the logistic regression model to model.pkl and its fitted preprocessing as encoder.pkl. Every time this process is repeated, model.pkl and encoder.pkl are overwritten, and the Flask application must be restarted.

## Running the Website
To open the Flask application, run the app.py file. Open the address provided (http://127.0.0.1:5000) and complete the following:
1. Enter the information requested.
2. Click "Get Prediction".
3. Read the predicted label and admission probability.
Keep in mind, the terminal must remain running while the Flask application is working or else the website will crash. Press "Control + C" in the terminal when finished with the application. 
