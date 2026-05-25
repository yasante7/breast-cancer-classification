#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import train_test_split, HalvingGridSearchCV
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix, classification_report, roc_auc_score, roc_curve

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

import joblib
import warnings

warnings.filterwarnings('ignore')

# In[2]:


data = pd.read_csv('wdbc.data')

# In[3]:


# Create variable names for columns
variable_names = [
    'ID', 'Diagnosis', 'radius1', 'texture1', 'perimeter1', 'area1', 'smoothness1', 'compactness1', 
    'concavity1', 'concave_points1', 'symmetry1', 'fractal_dimension1', 'radius2', 'texture2', 
    'perimeter2', 'area2', 'smoothness2', 'compactness2', 'concavity2', 'concave_points2', 'symmetry2', 
    'fractal_dimension2', 'radius3', 'texture3', 'perimeter3', 'area3', 'smoothness3', 'compactness3', 
    'concavity3', 'concave_points3', 'symmetry3', 'fractal_dimension3'
    ]

# In[4]:


data.head()

# In[5]:


data.info()

# In[6]:


# Extract original column names and change column names to new variable names
new_row = pd.DataFrame([list(data.columns)], columns=variable_names)
data.columns = variable_names

# Merge new row and dataframe
df = pd.concat([new_row, data]).set_index('ID')
df['Diagnosis'] = df['Diagnosis'].map({'M': 'Malignant', 'B': 'Benign'})
df.head()

# In[7]:


# Select numerical columns
categ_cols = ['Diagnosis']
numer_cols = [num_col for num_col in df.columns if num_col not in categ_cols]

# In[8]:


df[numer_cols] = df[numer_cols].astype('float')

# In[9]:


df.info()

# In[10]:


df.isna().sum()

# In[11]:


df.duplicated().sum()

# In[12]:


df.describe()

# ## Visualizations

# In[15]:


# Set the style to ggplot
plt.style.use('ggplot')

# Plot distribution of diagnoses
plt.figure(figsize=(8, 6))
sns.countplot(x='Diagnosis', data=df, palette='Set2')
plt.title('Distribution of Diagnoses')
plt.xlabel('Diagnosis', color='black')
plt.xticks(color='black')
plt.ylabel('Count', color='black')
plt.yticks(color='black')
# plt.savefig('images/diagnosis_dist.png')
plt.show()

# # Modelling

# ## Preprocessing

# In[16]:


# Encode Diagnosis
le = LabelEncoder()
df['Diagnosis'] = le.fit_transform(df['Diagnosis'])

# In[17]:


# Create Heatmap of matrix
# Define the subsets including 'Diagnosis'
subset1 = ['Diagnosis', 'radius1', 'texture1', 'perimeter1', 'area1',
       'smoothness1', 'compactness1', 'concavity1', 'concave_points1',
       'symmetry1', 'fractal_dimension1', 'radius2', 'texture2', 'perimeter2',
       'area2', 'smoothness2']  

subset2 = ['Diagnosis', 'compactness2', 'concavity2', 'concave_points2',
       'symmetry2', 'fractal_dimension2', 'radius3', 'texture3', 'perimeter3',
       'area3', 'smoothness3', 'compactness3', 'concavity3', 'concave_points3',
       'symmetry3', 'fractal_dimension3'] 

# Calculate correlation matrices for each subset
corr_subset1 = df[subset1].corr().round(2)
corr_subset2 = df[subset2].corr().round(2)

# Create a mask for the upper triangle for subset1
upper_mask = np.triu(np.ones_like(corr_subset1, dtype=bool))

# Create a mask for the lower triangle for subset2
lower_mask = np.tril(np.ones_like(corr_subset2, dtype=bool))

# Plot for Subset1 with upper triangle mask
plt.figure(figsize=(10, 8))
sns.heatmap(corr_subset1, annot=True, cmap='coolwarm', mask=upper_mask, cbar=True)
plt.title('Upper Triangle Correlation Matrix: Subset 1', color='black')
plt.xticks(rotation=45, ha='right', color='black')
plt.yticks(rotation=0, color='black')
plt.savefig('Correlation_Heatmap_Subset1.png', dpi=300, bbox_inches='tight')
plt.show()

# Plot for Subset2 with lower triangle mask
plt.figure(figsize=(10, 8))
sns.heatmap(corr_subset2, annot=True, cmap='coolwarm', mask=lower_mask, cbar=True)
plt.title('Lower Triangle Correlation Matrix: Subset 2', color='black')
plt.xticks(rotation=45, ha='right', color='black')
plt.yticks(rotation=0, color='black')
plt.savefig('Correlation_Heatmap_Subset2.png', dpi=300, bbox_inches='tight')
plt.show()


# In[18]:


# Split dataframe
X = df.drop(columns=['Diagnosis'])
features = X.columns
y = df['Diagnosis']

X_train1, X_test1, y_train1, y_test = train_test_split(X, y, test_size=25, random_state=42)

# In[20]:


X_train1.shape, y_train1.shape

# ### Data Balancing with SMOTE

# In[37]:


from imblearn.over_sampling import SMOTE

# Apply SMOTE to oversample the minority class
smote = SMOTE(sampling_strategy='auto', random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train1, y_train1)

# Export resampled data
X_train_resampled.to_csv('/content/drive/MyDrive/Colab Notebooks/X_train_res.csv', index=False)
y_train_resampled.to_csv('/content/drive/MyDrive/Colab Notebooks/y_train_res.csv', index=False)

# View results
X_train1.shape, X_train_resampled.shape, y_train_resampled.value_counts()

# ### Continuing Analysis by Loading resampled data

# In[38]:


# Load resampled dataset
X_train = pd.read_csv('X_train_res.csv').set_index('ID')
y_train = pd.read_csv('y_train_res.csv')

# In[39]:


# Scale X values
scaler = StandardScaler()
X_train[features] = scaler.fit_transform(X_train)

# In[40]:


X_train.head()

# In[41]:


# Define a function to print metrics
def print_metrics(y_true, y_pred, y_prob=None):
    # 1. Precision, Recall, F1 Score
    print("Classification Report:\n", classification_report(y_true, y_pred))

    # 2. Confusion Matrix
    print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))

    if y_prob is not None:
        # 3. AUC-ROC
        roc_auc = roc_auc_score(y_true, y_prob)
        print("\nAUC-ROC:", roc_auc)

        # 4. AUC-PR
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        auc_pr = auc(recall, precision)
        print("\nAUC-PR:", auc_pr)

# ## Logit

# In[42]:


# Training model
logit = LogisticRegression(max_iter=1000)
logit.fit(X_train, y_train)
y_pred_train_logit = logit.predict(X_train)
y_prob_train_logit = logit.predict_proba(X_train)[:, 1]

# Evaluate the initial model
print_metrics(y_train, y_pred_train_logit, y_prob_train_logit)

# ### Hyperparameter tuning using GridSearchCV
# 

# In[43]:


# Logistic Regression
logit_param_grid = {
    'C': [0.1, 1, 10, 100],
    'solver': ['lbfgs', 'liblinear']
}

grid_search = HalvingGridSearchCV(logit, logit_param_grid, cv=10, scoring='accuracy', n_jobs=-1, verbose=10)
grid_search.fit(X_train, y_train)

# Best parameters
print("Best Parameters:", grid_search.best_params_)

# Train the model with best parameters
best_logit = grid_search.best_estimator_
best_logit.fit(X_train, y_train)

# Evaluate the tuned model
y_pred_best_logit = best_logit.predict(X_train)
y_prob_best_logit = best_logit.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_best_logit, y_prob_best_logit)
# Save the tuned model
joblib.dump(best_logit, 'best_logit.pkl')

# ## Random Forest

# In[44]:


# Random Forest model
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

# Predictions
y_pred_train_rf = rf.predict(X_train)
y_prob_train_rf = rf.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_train_rf, y_prob_train_rf)

# ### Hyperparameter tuning for Random Forest

# In[45]:


# Hyperparameter tuning using HalvingGridSearchCV
rf_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

grid_search = HalvingGridSearchCV(rf, rf_param_grid, cv=10, scoring='accuracy', n_jobs=-1, verbose=10)
grid_search.fit(X_train, y_train)

# Best parameters
print("Best Parameters:", grid_search.best_params_)

# Train the model with best parameters
best_rf = grid_search.best_estimator_
best_rf.fit(X_train, y_train)

# Evaluate the tuned model
y_pred_best_rf = best_rf.predict(X_train)
y_prob_best_rf = best_rf.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_best_rf, y_prob_best_rf)

# Save the tuned model
joblib.dump(best_rf, 'best_rf.pkl')

# ## Neural network

# In[46]:


nn = MLPClassifier(random_state=42)
nn.fit(X_train, y_train)

# Predictions
y_pred_train_snn = nn.predict(X_train)
y_prob_train_snn = nn.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_train_snn, y_prob_train_snn)

# ### Hyper-Parameter Tuning for Neural Network

# In[47]:


# Neural Network parameters
nn_param_grid = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50)],
    'activation': ['tanh', 'relu'],
    'solver': ['sgd', 'adam']
}
nn_grid = HalvingGridSearchCV(nn, nn_param_grid, cv=10, scoring='accuracy', n_jobs=-1, verbose=10)
nn_grid.fit(X_train, y_train)
best_nn = nn_grid.best_estimator_

# Predictions
y_pred_best_nn = best_nn.predict(X_train)
y_prob_best_nn = best_nn.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_best_nn, y_prob_best_nn)

# Save the tuned model
joblib.dump(best_nn, 'best_nn.pkl')

# ## Gradient Boosting

# In[48]:


# Gradient Boosting Regressor
gbm = GradientBoostingClassifier(random_state=42)
gbm.fit(X_train, y_train)

# Predictions
y_pred_best_gbm = gbm.predict(X_train)
y_prob_best_gbm = gbm.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_best_gbm, y_prob_best_gbm)

# ### Hyperparameter Tuning

# In[49]:


# Hyperparameter tuning for Gradient Boosting
gbm_param_grid = {
    'n_estimators': [200, 500, 1000, 10000],
    'max_depth': [2, 5, 8]
}
gbm_grid = HalvingGridSearchCV(gbm, gbm_param_grid, cv=10, scoring='neg_mean_squared_error', verbose=10, n_jobs=-1)
gbm_grid.fit(X_train, y_train)
best_gbm = gbm_grid.best_estimator_
joblib.dump(best_gbm, 'best_gbm.pkl')

# Predictions
y_pred_best_gbm = best_gbm.predict(X_train)
y_prob_best_gbm = best_gbm.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_best_gbm, y_prob_best_gbm)

# ## Support Vector Machines

# In[50]:


svm = SVC(kernel="linear")
svm.fit(X_train, y_train)

# Predictions
y_pred_best_svm = svm.predict(X_train)

print_metrics(y_train, y_pred_best_svm)

# ### Hyper-parameter tuning

# In[51]:


# Hyperparameter tuning for SVM
svm_param_grid = {
    'C': [0.1, 1, 10, 100, 500, 1000],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
}
svm_grid = HalvingGridSearchCV(svm, svm_param_grid, cv=10, scoring='neg_mean_squared_error', n_jobs=-1, verbose=10)
svm_grid.fit(X_train, y_train)
best_svm = svm_grid.best_estimator_
joblib.dump(best_svm, 'best_svm.pkl')

# Predictions
y_pred_best_svm = best_svm.predict(X_train)

print_metrics(y_train, y_pred_best_svm)

# ## Decision Tree Regressor
# 

# In[52]:


dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# Predictions
y_pred_best_dt = dt.predict(X_train)
y_prob_best_dt = dt.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_best_dt, y_prob_best_dt)

# ### Hyperparameter Tuning

# In[53]:


dt_param_grid = {
    'max_depth': [10, 20, 50, 100, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['entropy', 'gini', 'log_loss']
}

dt_grid = HalvingGridSearchCV(dt, dt_param_grid, cv=5, scoring='neg_mean_squared_error', verbose=10, n_jobs=-1)
dt_grid.fit(X_train, y_train)
best_dt = dt_grid.best_estimator_
joblib.dump(best_dt, 'best_dt.pkl')


# Predictions
y_pred_best_dt = best_dt.predict(X_train)
y_prob_best_dt = best_dt.predict_proba(X_train)[:, 1]

print_metrics(y_train, y_pred_best_dt, y_prob_best_dt)

# ## Extra Trees Regressor

# ### Training

# In[54]:


# Training Extra Trees Regressor
et = ExtraTreesClassifier(random_state=1)
et.fit(X_train, y_train)


# Predictions
y_pred_best_et = et.predict(X_train)

print_metrics(y_train, y_pred_best_et)

# ### Hyperparameter Tuning for Extra Trees

# In[55]:


et_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}


et_grid = HalvingGridSearchCV(et, et_param_grid, cv=10, scoring='neg_mean_squared_error', verbose=10, n_jobs=-1)
et_grid.fit(X_train, y_train)
best_et = et_grid.best_estimator_
joblib.dump(best_et, 'best_et.pkl')

# Predictions
y_pred_best_et = best_et.predict(X_train)
y_pred_binary = (y_pred_best_et >= 0.5).astype(int)
print_metrics(y_train, y_pred_binary)

# ## XGBOOST

# In[56]:


# Training XGB Regressor
xgb = XGBClassifier()
xgb.fit(X_train, y_train)

# Predictions
y_pred_best_xgb = xgb.predict(X_train)
y_prob_best_xgb = xgb.predict_proba(X_train)[:, 1]
print_metrics(y_train, y_pred_best_xgb, y_prob_best_xgb)

# ### Hyperparameter Tuning for XG Boost

# In[57]:


# Parameter grid for XGBoost (XGB)
xgb_param_grid = {
    'n_estimators': [200, 400, 500],
    'max_depth': [4, 6, 7, 8, 5],
}
xgb_grid = HalvingGridSearchCV(xgb, xgb_param_grid, cv=10, scoring='neg_mean_squared_error', verbose=10, n_jobs=-1)
xgb_grid.fit(X_train, y_train)
best_xgb = xgb_grid.best_estimator_
joblib.dump(best_xgb, 'best_xgb.pkl')

# Predictions
y_pred_best_xgb = best_xgb.predict(X_train)
y_prob_best_xgb = best_xgb.predict_proba(X_train)[:, 1]
print_metrics(y_train, y_pred_best_xgb, y_prob_best_xgb)

# # Models Comparison

# In[58]:


# Standardize testing set
X_test = scaler.transform(X_test1)

# ### Creating a DataFrame of metrics

# In[59]:


# Predict training set using best model
logit_pred_train = best_logit.predict(X_train)
rf_pred_train = best_rf.predict(X_train)
svm_pred_train = best_svm.predict(X_train)
gbm_pred_train = best_gbm.predict(X_train)
dt_pred_train = best_dt.predict(X_train)
et_pred_train = best_et.predict(X_train)
nn_pred_train = best_nn.predict(X_train)
xgb_pred_train = best_xgb.predict(X_train)

# Predict testing set with best model
logit_pred_test = best_logit.predict(X_test)
rf_pred_test = best_rf.predict(X_test)
svm_pred_test = best_svm.predict(X_test)
gbm_pred_test = best_gbm.predict(X_test)
dt_pred_test = best_dt.predict(X_test)
et_pred_test = best_et.predict(X_test)
nn_pred_test = best_nn.predict(X_test)
xgb_pred_test = best_xgb.predict(X_test)

# Predict probability of training set using best model
logit_prob_train = best_logit.predict_proba(X_train)[:, 1]
rf_prob_train = best_rf.predict_proba(X_train)[:, 1]
gbm_prob_train = best_gbm.predict_proba(X_train)[:, 1]
dt_prob_train = best_dt.predict_proba(X_train)[:, 1]
et_prob_train = best_et.predict_proba(X_train)[:, 1]
nn_prob_train = best_nn.predict_proba(X_train)[:, 1]
xgb_prob_train = best_xgb.predict_proba(X_train)[:, 1]

# Predict probability of testing set with best model
logit_prob_test = best_logit.predict_proba(X_test)[:, 1]
rf_prob_test = best_rf.predict_proba(X_test)[:, 1]
gbm_prob_test = best_gbm.predict_proba(X_test)[:, 1]
dt_prob_test = best_dt.predict_proba(X_test)[:, 1]
et_prob_test = best_et.predict_proba(X_test)[:, 1]
nn_prob_test = best_nn.predict_proba(X_test)[:, 1]
xgb_prob_test = best_xgb.predict_proba(X_test)[:, 1]

# In[60]:


# Create a dictionary of training set predictions
model_predictions_train = {
    'Logit': logit_pred_train,
    'SVM': svm_pred_train,
    'GBM': gbm_pred_train,
    'RF': rf_pred_train,
    'XGB': xgb_pred_train,
    'ET': et_pred_train,
    'DT': dt_pred_train,
    'NN': nn_pred_train,
}

# Create a dictionary of testing set predictions
model_predictions_test = {
    'Logit': logit_pred_test,
    'SVM': svm_pred_test,
    'GBM': gbm_pred_test,
    'RF': rf_pred_test,
    'XGB': xgb_pred_test,
    'ET': et_pred_test,
    'DT': dt_pred_test,
    'NN': nn_pred_test,
}

models = {
    'training': model_predictions_train,
    'testing': model_predictions_test
}

# In[61]:


import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# Initialize dictionaries to store metrics
metrics = {
    'Model': [],
    'Precision_training': [],
    'Recall_training': [],
    'F1-Score_training': [],
    'Precision_testing': [],
    'Recall_testing': [],
    'F1-Score_testing': [],
}

confusion_matrices = {}

# Loop through each model type for both training and testing
for stage, model_typ in models.items():
    y_true = y_train if stage == 'training' else y_test
    for model_name, y_pred in model_typ.items(): 
        y_pred_new = y_pred
        if model_name == 'ET':
            y_pred_new = (y_pred >= 0.5).astype(int)
        
        # Calculate metrics
        report = classification_report(y_true, y_pred_new, output_dict=True, zero_division=0)
        precision = report['weighted avg']['precision']
        recall = report['weighted avg']['recall']
        f1_score = report['weighted avg']['f1-score']
        
        # Ensure model is in metrics dictionary
        if model_name not in metrics['Model']:
            metrics['Model'].append(model_name)
            metrics['Precision_training'].append(None)  
            metrics['Recall_training'].append(None)     
            metrics['F1-Score_training'].append(None)   
            metrics['Precision_testing'].append(None)   
            metrics['Recall_testing'].append(None)      
            metrics['F1-Score_testing'].append(None)    
        
        idx = metrics['Model'].index(model_name)
        
        # Update metrics based on stage
        if stage == 'training':
            metrics['Precision_training'][idx] = precision
            metrics['Recall_training'][idx] = recall
            metrics['F1-Score_training'][idx] = f1_score
        else:
            metrics['Precision_testing'][idx] = precision
            metrics['Recall_testing'][idx] = recall
            metrics['F1-Score_testing'][idx] = f1_score
        
        # Store Confusion Matrix
        confusion_matrices[model_name] = confusion_matrix(y_true, y_pred_new)

# Create DataFrame from the metrics dictionary
metrics_df = pd.DataFrame(metrics).set_index('Model')

# Save the metrics DataFrame to a CSV file
metrics_df.to_csv('metrics_df.csv', index=False)

# ### Computation Efficiency

# In[62]:




import time

all_models = {
    'Logit': best_logit,
    'SVM': best_svm,
    'GBM': best_gbm,
    'RF': best_rf,
    'XGB': best_xgb,
    'ET': best_et,
    'DT': best_dt,
    'NN': best_nn,
}
   
# Dictionary to store computation times
computation_times = {
    'Model': [],
    'Training Time (ms)': [],
    'Prediction Time (ms)': [],
}

# Loop through each model to calculate computation times
for model_name, model in all_models.items():
    # Measure training time
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = (time.time() - start_time) * 1000 # in milliseconds
    
    # Measure prediction time
    start_time = time.time()
    y_pred = model.predict(X_test)
    prediction_time = (time.time() - start_time) * 1000 # in milliseconds
    
    # Store times in dictionary
    computation_times['Model'].append(model_name)
    computation_times['Training Time (ms)'].append(training_time)
    computation_times['Prediction Time (ms)'].append(prediction_time)

# Create DataFrame from computation times
computation_times_df = pd.DataFrame(computation_times).set_index('Model')

# In[63]:


all_metrics = pd.concat([metrics_df, computation_times_df], axis=1)
# Save to CSV
all_metrics.to_csv('all_metrics.csv', index=True)

all_metrics

# In[64]:


training_perf = all_metrics[[train_metric for train_metric in all_metrics.columns if "training" in train_metric]]
training_perf.to_csv('training_perf.csv')

# In[65]:


computation_times_df.to_csv('computation_times_df.csv')

# In[66]:


testing_perf = all_metrics[[test_metric for test_metric in all_metrics.columns if "testing" in test_metric]]
testing_perf.to_csv('testing_perf.csv')

# ### ROC and PR Curves

# In[67]:


from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, auc
import matplotlib.pyplot as plt


# 1. Calculate ROC-AUC
roc_auc_logit = roc_auc_score(y_test, logit_prob_test)  # Logistic Regression
roc_auc_svm = roc_auc_score(y_test, svm_pred_test)                  # SVM using decision function
roc_auc_xgb = roc_auc_score(y_test, xgb_prob_test)                  # XGBoost

print(f"ROC-AUC for Logistic Regression: {roc_auc_logit:.4f}")
print(f"ROC-AUC for SVM: {roc_auc_svm:.4f}")
print(f"ROC-AUC for XGB: {roc_auc_xgb:.4f}")

# 2. Calculate Precision-Recall AUC
precision_logit, recall_logit, _ = precision_recall_curve(y_test, logit_prob_test)
precision_xgb, recall_xgb, _ = precision_recall_curve(y_test, xgb_prob_test)

pr_auc_logit = auc(recall_logit, precision_logit)
pr_auc_xgb = auc(recall_xgb, precision_xgb)

precision_svm, recall_svm, _ = precision_recall_curve(y_test, svm_pred_test)
pr_auc_svm = auc(recall_svm, precision_svm)

print(f"PR-AUC for Logistic Regression: {pr_auc_logit:.4f}")
print(f"PR-AUC for SVM: {pr_auc_svm:.4f}")
print(f"PR-AUC for XGB: {pr_auc_xgb:.4f}")

# 3. Compute ROC curve data
fpr_logit, tpr_logit, _ = roc_curve(y_test, logit_prob_test)
fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_pred_test)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_prob_test)

# 4. Plot ROC Curve
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr_logit, tpr_logit, label=f'Logistic Regression (AUC = {roc_auc_logit:.4f})')
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {roc_auc_xgb:.4f})')
plt.plot(fpr_svm, tpr_svm, label=f'SVM (AUC = {roc_auc_svm:.4f})')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='best')


# 5. Plot Precision-Recall Curve
plt.subplot(1, 2, 2)
plt.plot(recall_logit, precision_logit, label=f'Logistic Regression (PR-AUC = {pr_auc_logit:.4f})')
plt.plot(recall_xgb, precision_xgb, label=f'XGBoost (PR-AUC = {pr_auc_xgb:.4f})')
plt.plot(recall_svm, precision_svm, label=f'SVM (PR-AUC = {pr_auc_svm:.4f})')
plt.xlabel('Recall', color='black')
plt.xticks(color='black')
plt.yticks(color='black')
plt.ylabel('Precision', color='black')
plt.title('Precision-Recall Curve', color='black')
plt.legend(loc='best')

plt.tight_layout()
plt.show()

# ### Confusion Matrix

# In[68]:


# Define colormap
colormap = ['viridis', 'magma', 'cividis']

# Create a figure with 2 rows and 4 columns for the confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
axes = axes.flatten()  # Flatten the 2x4 array to make it easier to index

# Plot confusion matrices for each model with different colors
for i, (model_name, conf_matrix) in enumerate(confusion_matrices.items()):
    if i < 4:
        ax = axes[i]
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap=colormap[0], cbar=False,
                    xticklabels=['Predicted Negative', 'Predicted Positive'],
                    yticklabels=['Actual Negative', 'Actual Positive'], ax=ax)
        ax.set_title(f'Confusion Matrix for {model_name}', color='black')
        ax.set_xlabel('Predicted Labels', color='black')
        ax.set_ylabel('True Labels', color='black')
        ax.tick_params(axis='x', colors='black')  # Set x-ticks to black
        ax.tick_params(axis='y', colors='black')  # Set y-ticks to black

# Adjust layout
plt.tight_layout()

# save the plot
plt.savefig('confusion_matrices_plot.png', dpi=300)

# Display the plot
plt.show()

# In[69]:


# Create a figure with 2 rows and 4 columns for the confusion matrices
plt.subplots(figsize=(10, 10))

sns.heatmap(confusion_matrices['XGB'], annot=True, fmt='d', cmap=colormap[0], cbar=False,
            xticklabels=['Predicted Negative', 'Predicted Positive'],
            yticklabels=['Actual Negative', 'Actual Positive'])
plt.title(f'Confusion Matrix for XGBoost', color='black')
plt.xlabel('Predicted Labels', color='black')
plt.ylabel('True Labels', color='black')
plt.xticks(color='black')  # Set x-ticks to black
plt.yticks(color='black')  # Set y-ticks to black

# save the plot
plt.savefig('confusion_matrices_plot.png', dpi=300)

# Display the plot
plt.show()

# ### Feature Importance

# In[70]:


feature_names = X_train.columns

# Get feature importance from the XGBoost model
xgb_importance = best_xgb.feature_importances_

# Create a DataFrame for easier visualization
importance_xgb_df = pd.DataFrame({
    'Feature': feature_names,
    'XGBoost Importance': xgb_importance
})

# Sort by importance for better visualization
importance_xgb_df = importance_xgb_df.sort_values(by='XGBoost Importance', ascending=False)

# Normalize importance for better comparison
importance_xgb_df['XGBoost Importance'] = importance_xgb_df['XGBoost Importance'] / np.max(importance_xgb_df['XGBoost Importance'])

# Plotting
plt.figure(figsize=(10, 8))
plt.barh(importance_xgb_df['Feature'], importance_xgb_df['XGBoost Importance'], color='green', alpha=0.6)
plt.xlabel('Normalized Feature Importance', color='black')
plt.title('XGBoost Feature Importance', color='black')
plt.yticks(color='black')
plt.xticks(color='black')

plt.gca().invert_yaxis()  # To display the highest importance at the top

# Adjust layout for better spacing
plt.tight_layout()
plt.show()

# In[71]:


from sklearn.model_selection import cross_val_score
import seaborn as sns
import matplotlib.pyplot as plt

# Cross-validated F1 scores for best_xgb
cv_scores_xgb = cross_val_score(best_xgb, X, y, cv=10, scoring='f1_weighted')

# Plotting the distribution of F1 scores
fig, ax = plt.subplots(figsize=(8, 6))

# Plot for XGBoost
sns.histplot(cv_scores_xgb, kde=True, ax=ax, color='green')
ax.set_title('Distribution of F1 Scores - XGBoost', color='black')
ax.set_xlabel('F1 Score', color='black')
ax.set_ylabel('Frequency', color='black')
ax.tick_params(axis='x', colors='black')  # Set x-ticks to black
ax.tick_params(axis='y', colors='black')  # Set y-ticks to black

plt.tight_layout()
plt.show()

# In[72]:


from sklearn.model_selection import cross_val_score
import seaborn as sns
import matplotlib.pyplot as plt

# Cross-validated F1 scores for best_logit
cv_scores_logit = cross_val_score(best_logit, X, y, cv=10, scoring='f1_weighted')

# Cross-validated F1 scores for best_svm
cv_scores_svm = cross_val_score(best_svm, X, y, cv=10, scoring='f1_weighted')

# Plotting the distribution of F1 scores
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

# Plot for Logistic Regression
sns.histplot(cv_scores_logit, kde=True, ax=axes[0], color='blue')
axes[0].set_title('Distribution of F1 Scores - Logistic Regression', color='black')
axes[0].set_xlabel('F1 Score', color='black')
axes[0].set_ylabel('Frequency', color='black')
axes[0].tick_params(axis='x', colors='black')  # Set x-ticks to black
axes[0].tick_params(axis='y', colors='black')  # Set y-ticks to black

# Plot for SVM
sns.histplot(cv_scores_svm, kde=True, ax=axes[1], color='orange')
axes[1].set_title('Distribution of F1 Scores - SVM', color='black')
axes[1].set_xlabel('F1 Score', color='black')
axes[1].tick_params(axis='x', colors='black')  # Set x-ticks to black
axes[1].tick_params(axis='y', colors='black')  # Set y-ticks to black

plt.tight_layout()
plt.show()

# In[ ]:




# In[ ]:



