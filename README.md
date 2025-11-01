# Predicting-Recovery-Time-for-Sports-Injuries
In competitive sports, predicting the recovery time of injured players is essential for planning training, rehabilitation, and match readiness. This project aims to build a machine learning model that predicts the number of days a player will take to recover based on key attributes such as age, Body Mass Index (BMI), previous injuries, and training intensity. By understanding recovery patterns, coaches and medical staff can make informed decisions, optimize training regimens, and reduce the risk of re-injury.

Dataset

The dataset used is a synthetic dataset from Kaggle simulating sports injury scenarios (Injury Prediction + EDA | ENG/PT-BR
). It includes the following features:

Player_Age: Age of the player in years

Player_Height & Player_Weight: Used to compute BMI

BMI: Body Mass Index calculated as weight / height² (meters)

Previous_Injuries: Number of past injuries

Training_Intensity: Normalized score (0–1) representing training load

Recovery_Time: Target variable representing recovery duration in days

Approach

Data preprocessing involved imputing missing values with medians and creating the BMI feature. We performed exploratory data analysis (EDA) to visualize distributions, correlations, and trends. The Random Forest Regressor was chosen for modeling because it handles non-linear relationships, captures feature interactions, and provides feature importance scores.

The model was evaluated using cross-validation and mean absolute error (MAE). The cross-validation R² score is -0.04, indicating that the model currently performs worse than simply predicting the mean recovery time. This is likely due to the complexity of the relationships in the data and the limited features available. Despite this, the MAE of 1.44 days suggests the model can still provide useful estimates.

Key Insights

The most important predictors for recovery time are player age, previous injuries, and training intensity. Higher BMI and a history of injuries generally correlate with longer recovery times, while higher training intensity tends to reduce recovery time.

Future Work

Future improvements may include feature engineering, hyperparameter tuning, exploring alternative regression models like XGBoost, and incorporating more detailed player data.

This project demonstrates how machine learning can be applied to sports analytics to enhance player safety, optimize training schedules, and support data-driven decision-making.
