"""
Loan Default Prediction - JPMorgan Chase Loan Data
===================================================
Analysis and prediction model using actual loan portfolio data.

This script trains multiple ML models on JPMorgan's loan data and provides
expected loss calculations with 10% recovery rate assumption.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*80)
print("JPMORGAN CHASE LOAN DEFAULT PREDICTION")
print("="*80)

# Load the data
print("\n--- Loading Data ---")
df = pd.read_csv('data/Task 3 and 4_Loan_Data.csv')

print(f"Dataset size: {len(df):,} loans")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head(10))

# Data overview
print("\n--- Data Summary ---")
print(df.describe())

print("\n--- Target Variable Distribution ---")
default_count = df['default'].sum()
no_default_count = len(df) - default_count
print(f"Non-defaults: {no_default_count:,} ({no_default_count/len(df)*100:.1f}%)")
print(f"Defaults: {default_count:,} ({default_count/len(df)*100:.1f}%)")

# Feature engineering
print("\n--- Feature Engineering ---")
df['debt_to_income'] = df['total_debt_outstanding'] / df['income']
df['loan_to_income'] = df['loan_amt_outstanding'] / df['income']
df['credit_utilization'] = df['total_debt_outstanding'] / (df['income'] * 0.4)  # Assume 40% DTI is max
df['credit_lines_per_year_employed'] = df['credit_lines_outstanding'] / (df['years_employed'] + 1)

print("Created new features:")
print("  - debt_to_income: Total debt / Income")
print("  - loan_to_income: Loan amount / Income")
print("  - credit_utilization: Debt / (Income * 0.4)")
print("  - credit_lines_per_year_employed: Credit lines / Years employed")

# Prepare features and target
X = df.drop(columns=['customer_id', 'default'])
y = df['default']

feature_names = list(X.columns)
print(f"\nFeatures used: {feature_names}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {len(X_train):,} samples")
print(f"Test set: {len(X_test):,} samples")

# Scale features for neural network
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # practic exam
X_test_scaled = scaler.transform(X_test)  #final exam

# Train models
print("\n" + "="*80)
print("MODEL TRAINING AND EVALUATION")
print("="*80)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10, min_samples_split=50),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15, min_samples_split=20),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5, learning_rate=0.1),
    'Neural Network': MLPClassifier(hidden_layer_sizes=(64, 32), random_state=42, max_iter=500, early_stopping=True)
}

results = []
trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train
    if name == 'Neural Network':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  AUC-ROC: {auc:.4f}")
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'AUC-ROC': auc
    })
    
    trained_models[name] = {
        'model': model,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'metrics': {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, 'auc': auc}
    }

# Results summary
results_df = pd.DataFrame(results)
print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)
print(f"\n{results_df.to_string(index=False)}")

best_model_name = results_df.loc[results_df['AUC-ROC'].idxmax(), 'Model']
print(f"\n🏆 Best Model: {best_model_name} (AUC-ROC: {results_df['AUC-ROC'].max():.4f})")

# Detailed analysis of best model
print("\n" + "="*80)
print(f"DETAILED ANALYSIS - {best_model_name}")
print("="*80)

best_model_data = trained_models[best_model_name]
print(f"\nClassification Report:")
print(classification_report(y_test, best_model_data['predictions'], 
                           target_names=['No Default', 'Default']))

print(f"\nConfusion Matrix:")
cm = confusion_matrix(y_test, best_model_data['predictions'])
print(cm)
print(f"\nTrue Negatives:  {cm[0,0]:,}")
print(f"False Positives: {cm[0,1]:,}")
print(f"False Negatives: {cm[1,0]:,}")
print(f"True Positives:  {cm[1,1]:,}")

# Feature importance
if best_model_name in ['Random Forest', 'Gradient Boosting', 'Decision Tree']:
    print(f"\n--- Feature Importance (Top 10) ---")
    importances = best_model_data['model'].feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance_df.head(10).to_string(index=False))

# Expected Loss Calculation
print("\n" + "="*80)
print("EXPECTED LOSS ANALYSIS")
print("="*80)

recovery_rate = 0.10
lgd = 1 - recovery_rate

print(f"\nRecovery Rate: {recovery_rate*100:.0f}%")
print(f"Loss Given Default (LGD): {lgd*100:.0f}%")

# Calculate expected loss for test set
test_probabilities = best_model_data['probabilities']
test_loan_amounts = X_test['loan_amt_outstanding'].values
expected_losses = test_probabilities * lgd * test_loan_amounts

print(f"\n--- Portfolio Expected Loss Statistics ---")
print(f"Total Loan Exposure: ${test_loan_amounts.sum():,.2f}")
print(f"Total Expected Loss: ${expected_losses.sum():,.2f}")
print(f"Expected Loss Rate: {expected_losses.sum()/test_loan_amounts.sum()*100:.2f}%")
print(f"Average Expected Loss per Loan: ${expected_losses.mean():,.2f}")
print(f"Median Expected Loss per Loan: ${np.median(expected_losses):,.2f}")
print(f"Max Expected Loss: ${expected_losses.max():,.2f}")

# Risk segmentation
print(f"\n--- Risk Segmentation ---")
high_risk = (test_probabilities > 0.5).sum()
medium_risk = ((test_probabilities > 0.3) & (test_probabilities <= 0.5)).sum()
low_risk = (test_probabilities <= 0.3).sum()

print(f"High Risk (PD > 50%): {high_risk:,} loans ({high_risk/len(test_probabilities)*100:.1f}%)")
print(f"Medium Risk (30% < PD ≤ 50%): {medium_risk:,} loans ({medium_risk/len(test_probabilities)*100:.1f}%)")
print(f"Low Risk (PD ≤ 30%): {low_risk:,} loans ({low_risk/len(test_probabilities)*100:.1f}%)")

# Visualizations
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

fig = plt.figure(figsize=(18, 14))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Model Comparison
ax1 = fig.add_subplot(gs[0, :2])
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
x = np.arange(len(results_df))
width = 0.15

for i, metric in enumerate(metrics_to_plot):
    offset = width * (i - 2)
    ax1.bar(x + offset, results_df[metric], width, label=metric, alpha=0.8)

ax1.set_xlabel('Model', fontsize=11)
ax1.set_ylabel('Score', fontsize=11)
ax1.set_title('Model Performance Comparison - JPMorgan Loan Data', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax1.legend(loc='lower right', fontsize=9)
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim([0, 1.05])

# 2. ROC Curves
ax2 = fig.add_subplot(gs[0, 2])
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

for i, (name, model_data) in enumerate(trained_models.items()):
    fpr, tpr, _ = roc_curve(y_test, model_data['probabilities'])
    auc = model_data['metrics']['auc']
    ax2.plot(fpr, tpr, label=f"{name} ({auc:.3f})", color=colors[i], linewidth=2)

ax2.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
ax2.set_xlabel('False Positive Rate', fontsize=10)
ax2.set_ylabel('True Positive Rate', fontsize=10)
ax2.set_title('ROC Curves', fontsize=12, fontweight='bold')
ax2.legend(loc='lower right', fontsize=7)
ax2.grid(True, alpha=0.3)

# 3. Confusion Matrix
ax3 = fig.add_subplot(gs[1, 0])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
           xticklabels=['No Default', 'Default'],
           yticklabels=['No Default', 'Default'])
ax3.set_xlabel('Predicted', fontsize=10)
ax3.set_ylabel('Actual', fontsize=10)
ax3.set_title(f'Confusion Matrix - {best_model_name}', fontsize=11, fontweight='bold')

# 4. Feature Importance
ax4 = fig.add_subplot(gs[1, 1:])
if best_model_name in ['Random Forest', 'Gradient Boosting', 'Decision Tree']:
    top_features = feature_importance_df.head(10)
    ax4.barh(range(len(top_features)), top_features['Importance'], color='#2ca02c', alpha=0.7)
    ax4.set_yticks(range(len(top_features)))
    ax4.set_yticklabels(top_features['Feature'])
    ax4.set_xlabel('Importance', fontsize=10)
    ax4.set_title(f'Top 10 Feature Importances - {best_model_name}', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')
else:
    ax4.text(0.5, 0.5, 'Feature importance not available\nfor this model type',
            ha='center', va='center', fontsize=12)
    ax4.axis('off')

# 5. Default Probability Distribution
ax5 = fig.add_subplot(gs[2, 0])
ax5.hist(test_probabilities[y_test == 0], bins=50, alpha=0.6, label='No Default', color='green', edgecolor='black')
ax5.hist(test_probabilities[y_test == 1], bins=50, alpha=0.6, label='Default', color='red', edgecolor='black')
ax5.set_xlabel('Predicted Probability of Default', fontsize=10)
ax5.set_ylabel('Frequency', fontsize=10)
ax5.set_title('PD Distribution by Actual Outcome', fontsize=11, fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3, axis='y')

# 6. Expected Loss Distribution
ax6 = fig.add_subplot(gs[2, 1])
ax6.hist(expected_losses, bins=50, color='orange', alpha=0.7, edgecolor='black')
ax6.set_xlabel('Expected Loss ($)', fontsize=10)
ax6.set_ylabel('Frequency', fontsize=10)
ax6.set_title('Expected Loss Distribution', fontsize=11, fontweight='bold')
ax6.grid(True, alpha=0.3, axis='y')

# 7. Risk Segmentation
ax7 = fig.add_subplot(gs[2, 2])
risk_counts = [low_risk, medium_risk, high_risk]
colors_risk = ['green', 'gold', 'red']
labels_risk = [f'Low Risk\n(PD ≤ 30%)\n{low_risk:,}',
               f'Medium Risk\n(30% < PD ≤ 50%)\n{medium_risk:,}',
               f'High Risk\n(PD > 50%)\n{high_risk:,}']
ax7.pie(risk_counts, labels=labels_risk, colors=colors_risk, autopct='%1.1f%%', startangle=90)
ax7.set_title('Risk Segmentation', fontsize=11, fontweight='bold')

plt.suptitle('JPMorgan Loan Default Prediction - Comprehensive Analysis', 
            fontsize=16, fontweight='bold', y=0.995)

plt.savefig('outputs/jpmorgan_loan_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualization saved to: /mnt/user-data/outputs/jpmorgan_loan_analysis.png")

# Example predictions
print("\n" + "="*80)
print("EXAMPLE LOAN PREDICTIONS")
print("="*80)

# Select 3 example loans from test set
example_indices = [0, len(X_test)//2, len(X_test)-1]

for idx in example_indices:
    loan_features = X_test.iloc[idx]
    actual_default = y_test.iloc[idx]
    
    if best_model_name == 'Neural Network':
        features_for_pred = scaler.transform(loan_features.values.reshape(1, -1))
    else:
        features_for_pred = loan_features.values.reshape(1, -1)
    
    pd_predicted = best_model_data['model'].predict_proba(features_for_pred)[0, 1]
    loan_amount = loan_features['loan_amt_outstanding']
    expected_loss = pd_predicted * lgd * loan_amount
    
    print(f"\n--- Example Loan #{idx+1} ---")
    print(f"FICO Score: {loan_features['fico_score']:.0f}")
    print(f"Income: ${loan_features['income']:,.2f}")
    print(f"Loan Amount: ${loan_amount:,.2f}")
    print(f"Debt-to-Income: {loan_features['debt_to_income']:.2f}")
    print(f"Credit Lines: {loan_features['credit_lines_outstanding']:.0f}")
    print(f"Years Employed: {loan_features['years_employed']:.0f}")
    print(f"\n→ Predicted PD: {pd_predicted:.2%}")
    print(f"→ Expected Loss: ${expected_loss:,.2f} ({expected_loss/loan_amount*100:.1f}% of loan)")
    print(f"→ Actual Outcome: {'DEFAULT' if actual_default == 1 else 'NO DEFAULT'}")
    
    if pd_predicted <= 0.3:
        recommendation = "✅ APPROVE"
    elif pd_predicted <= 0.5:
        recommendation = "⚠️  REVIEW"
    else:
        recommendation = "❌ DECLINE"
    print(f"→ Recommendation: {recommendation}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\n✓ Trained {len(models)} machine learning models")
print(f"✓ Best model: {best_model_name} (AUC-ROC: {results_df['AUC-ROC'].max():.4f})")
print(f"✓ Portfolio analyzed: {len(X_test):,} loans, ${test_loan_amounts.sum():,.2f} exposure")
print(f"✓ Total expected loss: ${expected_losses.sum():,.2f}")
print(f"✓ Visualizations generated")
print("\n" + "="*80 + "\n")

# Save the best model details for use in the function
print("Saving model details for production use...")
import pickle

model_package = {
    'best_model': best_model_data['model'],
    'best_model_name': best_model_name,
    'scaler': scaler,
    'feature_names': feature_names,
    'recovery_rate': recovery_rate,
    'results_df': results_df
}

with open('outputs/best_loan_model.pkl', 'wb') as f:
    pickle.dump(model_package, f)

print("✓ Model saved to: /mnt/user-data/outputs/best_loan_model.pkl")
print("\nModel is ready for production use!")
