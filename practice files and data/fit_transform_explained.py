"""
Understanding fit_transform() vs transform() in Machine Learning
================================================================

This is a critical concept in machine learning preprocessing that prevents
data leakage and ensures proper model validation.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

print("\n" + "="*80)
print("FIT_TRANSFORM() vs TRANSFORM() - COMPLETE EXPLANATION")
print("="*80)

# =============================================================================
# PART 1: THE FUNDAMENTAL DIFFERENCE
# =============================================================================

print("\n" + "="*80)
print("PART 1: WHAT'S THE DIFFERENCE?")
print("="*80)

print("""
FIT_TRANSFORM():
- LEARNS the statistics (mean, std) from the data
- THEN applies the transformation using those statistics
- Use this on TRAINING data only

TRANSFORM():
- ONLY applies transformation using previously learned statistics
- Does NOT learn anything new from the data
- Use this on TEST data and new predictions

Why this matters:
- Test data should be "unseen" by the model
- If we fit on test data, we're "leaking" information from test to training
- This would give falsely optimistic performance estimates
""")

# =============================================================================
# PART 2: VISUAL EXAMPLE WITH NUMBERS
# =============================================================================

print("\n" + "="*80)
print("PART 2: CONCRETE EXAMPLE WITH NUMBERS")
print("="*80)

# Create example data
np.random.seed(42)
train_data = np.array([10, 20, 30, 40, 50]).reshape(-1, 1)
test_data = np.array([15, 25, 35]).reshape(-1, 1)

print("\nOriginal Data:")
print(f"Training data: {train_data.flatten()}")
print(f"Test data: {test_data.flatten()}")

# Create scaler
scaler = StandardScaler()

# FIT_TRANSFORM on training data
train_scaled = scaler.fit_transform(train_data)

print(f"\nStatistics learned from TRAINING data:")
print(f"Mean: {scaler.mean_[0]:.2f}")
print(f"Std: {scaler.scale_[0]:.2f}")

print(f"\nTraining data after fit_transform():")
print(f"{train_scaled.flatten()}")

# TRANSFORM on test data (using training statistics)
test_scaled = scaler.transform(test_data)

print(f"\nTest data after transform() (using training statistics):")
print(f"{test_scaled.flatten()}")

# Show what WRONG approach would do
print("\n" + "-"*80)
print("❌ WRONG APPROACH - What happens if we fit_transform on test data:")
print("-"*80)

scaler_wrong = StandardScaler()
test_scaled_wrong = scaler_wrong.fit_transform(test_data)

print(f"\nStatistics learned from TEST data (WRONG!):")
print(f"Mean: {scaler_wrong.mean_[0]:.2f}")
print(f"Std: {scaler_wrong.scale_[0]:.2f}")

print(f"\nTest data after WRONG fit_transform():")
print(f"{test_scaled_wrong.flatten()}")

print("""
⚠️  Problem: Test data is now centered around its own mean (25), not 
   the training mean (30). This is DATA LEAKAGE!
""")

# =============================================================================
# PART 3: WHY THIS MATTERS FOR MODEL TRAINING
# =============================================================================

print("\n" + "="*80)
print("PART 3: WHY THIS MATTERS FOR MODEL PERFORMANCE")
print("="*80)

print("""
Scenario: You're training a loan default prediction model

CORRECT APPROACH:
1. Split data into train/test
2. scaler.fit_transform(X_train)  ← Learn statistics from training
3. scaler.transform(X_test)       ← Apply same statistics to test
4. Train model on scaled training data
5. Evaluate on scaled test data

Result: Model sees truly unseen data → Realistic performance

WRONG APPROACH:
1. Split data into train/test
2. scaler.fit_transform(X_train)  ← Learn from training
3. scaler.fit_transform(X_test)   ← Learn AGAIN from test (WRONG!)
4. Train model on scaled training data
5. Evaluate on scaled test data

Result: Test data has leaked information → Falsely optimistic performance
""")

# =============================================================================
# PART 4: REAL EXAMPLE FROM LOAN MODEL
# =============================================================================

print("\n" + "="*80)
print("PART 4: EXAMPLE FROM OUR LOAN DEFAULT MODEL")
print("="*80)

print("""
In our loan default prediction model:

# Step 1: Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 2: Create scaler
scaler = StandardScaler()

# Step 3: Scale TRAINING data - fit_transform()
# This learns: mean_income = $65,000, std_income = $20,000
# Then scales training data using these statistics
X_train_scaled = scaler.fit_transform(X_train)

# Step 4: Scale TEST data - transform()
# This uses THE SAME statistics (mean=$65k, std=$20k) from training
# Does NOT learn new statistics from test data
X_test_scaled = scaler.transform(X_test)

# Step 5: Train model
model.fit(X_train_scaled, y_train)

# Step 6: Predict on test data
predictions = model.predict(X_test_scaled)

Why this is correct:
- Test data is scaled using training statistics
- Model never "sees" test data statistics during training
- Performance metrics reflect real-world performance
""")

# =============================================================================
# PART 5: WHEN TO USE EACH METHOD
# =============================================================================

print("\n" + "="*80)
print("PART 5: QUICK REFERENCE GUIDE")
print("="*80)

reference_table = """
┌─────────────────────────────┬─────────────────────────────────────────┐
│ Situation                   │ Method to Use                           │
├─────────────────────────────┼─────────────────────────────────────────┤
│ Training data               │ fit_transform()                         │
│                             │ - Learns statistics                     │
│                             │ - Applies transformation                │
├─────────────────────────────┼─────────────────────────────────────────┤
│ Test data                   │ transform()                             │
│                             │ - Uses training statistics              │
│                             │ - No new learning                       │
├─────────────────────────────┼─────────────────────────────────────────┤
│ Validation data             │ transform()                             │
│                             │ - Uses training statistics              │
├─────────────────────────────┼─────────────────────────────────────────┤
│ New predictions in prod     │ transform()                             │
│                             │ - Uses saved training statistics        │
├─────────────────────────────┼─────────────────────────────────────────┤
│ Cross-validation folds      │ fit_transform() on training fold        │
│                             │ transform() on validation fold          │
└─────────────────────────────┴─────────────────────────────────────────┘
"""

print(reference_table)

# =============================================================================
# PART 6: VISUAL DEMONSTRATION
# =============================================================================

print("\n" + "="*80)
print("PART 6: CREATING VISUAL COMPARISON")
print("="*80)

# Create more realistic example data
np.random.seed(42)
train_income = np.random.normal(65000, 20000, 1000)
test_income = np.random.normal(65000, 20000, 200)

# Correct approach
scaler_correct = StandardScaler()
train_scaled_correct = scaler_correct.fit_transform(train_income.reshape(-1, 1))
test_scaled_correct = scaler_correct.transform(test_income.reshape(-1, 1))

# Wrong approach
scaler_train = StandardScaler()
scaler_test = StandardScaler()
train_scaled_wrong = scaler_train.fit_transform(train_income.reshape(-1, 1))
test_scaled_wrong = scaler_test.fit_transform(test_income.reshape(-1, 1))

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('fit_transform() vs transform() - Visual Comparison', 
             fontsize=16, fontweight='bold')

# Original data
axes[0, 0].hist(train_income, bins=30, alpha=0.6, label='Train', color='blue', edgecolor='black')
axes[0, 0].hist(test_income, bins=30, alpha=0.6, label='Test', color='red', edgecolor='black')
axes[0, 0].set_title('Original Data (Before Scaling)', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Income ($)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Correct approach - Training
axes[0, 1].hist(train_scaled_correct, bins=30, alpha=0.7, color='blue', edgecolor='black')
axes[0, 1].set_title('✅ CORRECT: Training Data (fit_transform)', 
                     fontsize=12, fontweight='bold', color='green')
axes[0, 1].set_xlabel('Scaled Value (μ=0, σ=1)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Mean = 0')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Correct approach - Test
axes[1, 0].hist(test_scaled_correct, bins=30, alpha=0.7, color='red', edgecolor='black')
axes[1, 0].set_title('✅ CORRECT: Test Data (transform with train stats)', 
                     fontsize=12, fontweight='bold', color='green')
axes[1, 0].set_xlabel('Scaled Value')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].axvline(x=test_scaled_correct.mean(), color='blue', linestyle='--', 
                   linewidth=2, label=f'Mean = {test_scaled_correct.mean():.3f}')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].text(0.5, 0.95, 'Note: Mean NOT exactly 0\n(uses training statistics)', 
               transform=axes[1, 0].transAxes, fontsize=9,
               verticalalignment='top', horizontalalignment='center',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Wrong approach - Test
axes[1, 1].hist(test_scaled_wrong, bins=30, alpha=0.7, color='red', edgecolor='black')
axes[1, 1].set_title('❌ WRONG: Test Data (fit_transform)', 
                     fontsize=12, fontweight='bold', color='red')
axes[1, 1].set_xlabel('Scaled Value')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].axvline(x=0, color='blue', linestyle='--', linewidth=2, label='Mean = 0')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].text(0.5, 0.95, 'DATA LEAKAGE!\nTest data centered on itself', 
               transform=axes[1, 1].transAxes, fontsize=9,
               verticalalignment='top', horizontalalignment='center',
               bbox=dict(boxstyle='round', facecolor='red', alpha=0.3))

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fit_transform_vs_transform.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualization saved to: /mnt/user-data/outputs/fit_transform_vs_transform.png")

# =============================================================================
# PART 7: COMMON MISTAKES AND HOW TO AVOID THEM
# =============================================================================

print("\n" + "="*80)
print("PART 7: COMMON MISTAKES")
print("="*80)

print("""
❌ MISTAKE 1: Fitting on entire dataset before split
────────────────────────────────────────────────────
scaler.fit_transform(X)  # Fits on ALL data including test
X_train, X_test = train_test_split(X)  # Too late!

✅ CORRECT:
────────────
X_train, X_test = train_test_split(X)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


❌ MISTAKE 2: Fitting scaler on test data
──────────────────────────────────────────
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.fit_transform(X_test)  # WRONG!

✅ CORRECT:
────────────
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


❌ MISTAKE 3: Creating new scaler for test data
────────────────────────────────────────────────
scaler_train = StandardScaler()
scaler_test = StandardScaler()  # New scaler!
X_train_scaled = scaler_train.fit_transform(X_train)
X_test_scaled = scaler_test.fit_transform(X_test)  # WRONG!

✅ CORRECT:
────────────
scaler = StandardScaler()  # One scaler
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


❌ MISTAKE 4: Forgetting to scale test data
────────────────────────────────────────────
X_train_scaled = scaler.fit_transform(X_train)
model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test)  # Used unscaled test data!

✅ CORRECT:
────────────
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)
""")

# =============================================================================
# PART 8: PRODUCTION DEPLOYMENT
# =============================================================================

print("\n" + "="*80)
print("PART 8: PRODUCTION DEPLOYMENT")
print("="*80)

print("""
When deploying to production, you must save the scaler along with the model!

Training Phase:
───────────────
# Train and save
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
model.fit(X_train_scaled, y_train)

# Save both model AND scaler
import pickle
pickle.dump({'model': model, 'scaler': scaler}, open('model.pkl', 'wb'))


Production Phase:
─────────────────
# Load model and scaler
model_package = pickle.load(open('model.pkl', 'rb'))
model = model_package['model']
scaler = model_package['scaler']

# New prediction (transform only!)
new_data = [[120000, 750, 5]]  # New borrower
new_data_scaled = scaler.transform(new_data)  # Use saved statistics
prediction = model.predict(new_data_scaled)

❗ Key Point: Always use transform() in production, NEVER fit_transform()!
""")

# =============================================================================
# SUMMARY
# =============================================================================

print("\n" + "="*80)
print("SUMMARY - KEY TAKEAWAYS")
print("="*80)

print("""
1️⃣  fit_transform() = LEARN + APPLY
   - Use ONLY on training data
   - Learns mean, std, min, max, etc.
   - Then applies transformation

2️⃣  transform() = APPLY ONLY
   - Use on test data, validation data, and production data
   - Uses previously learned statistics
   - Does NOT learn anything new

3️⃣  Why it matters:
   - Prevents data leakage
   - Ensures realistic performance estimates
   - Model sees truly unseen data during testing

4️⃣  Golden Rule:
   - ONE scaler, fit ONCE on training data
   - Use that SAME scaler to transform everything else

5️⃣  Think of it like teaching:
   - fit_transform() = Learning the subject AND taking the test
   - transform() = Taking the test with what you already learned
   
   You wouldn't let a student study the test questions before taking
   the test - same principle applies to ML models!
""")

print("\n" + "="*80)
print("✓ Explanation complete!")
print("="*80 + "\n")
