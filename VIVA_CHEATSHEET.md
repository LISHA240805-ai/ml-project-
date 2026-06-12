# 📋 QUICK VIVA REFERENCE CARDS

## MODEL COMPARISON AT A GLANCE

### Linear Regression
```
┌─────────────────────────────────────────────────┐
│ USE: Predicting continuous values (IC50)        │
├─────────────────────────────────────────────────┤
│ EQUATION: y = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ    │
├─────────────────────────────────────────────────┤
│ PROS:                  CONS:                     │
│ ✓ Simple              ✗ Linear only             │
│ ✓ Fast                ✗ Outlier sensitive       │
│ ✓ Interpretable       ✗ No confidence intervals │
├─────────────────────────────────────────────────┤
│ HYPERPARAMETERS:       METRICS:                 │
│ • fit_intercept        • MSE                    │
│ • positive coeffs      • RMSE                   │
│                        • R²                     │
└─────────────────────────────────────────────────┘
```

### Logistic Regression
```
┌─────────────────────────────────────────────────┐
│ USE: Binary classification (Sensitive/Resistant)│
├─────────────────────────────────────────────────┤
│ EQUATION: P(y=1) = 1/(1 + e^-z)                 │
│           where z = β₀ + β₁X₁ + β₂X₂ + ...     │
├─────────────────────────────────────────────────┤
│ PROS:                  CONS:                     │
│ ✓ Probabilistic        ✗ Linear boundary       │
│ ✓ Fast                 ✗ Binary only (need     │
│ ✓ Interpretable          softmax for multi)    │
│ ✓ Gives confidence      ✗ Imbalance sensitive  │
├─────────────────────────────────────────────────┤
│ HYPERPARAMETERS:       METRICS:                 │
│ • C (0.01-10)          • Accuracy              │
│ • max_iter             • Precision             │
│                        • Recall                │
│                        • F1                    │
└─────────────────────────────────────────────────┘
```

### Support Vector Machine (SVM)
```
┌─────────────────────────────────────────────────┐
│ USE: Non-linear classification                  │
├─────────────────────────────────────────────────┤
│ EQUATION: f(x) = sign(w·φ(x) + b)               │
│           φ(x) = kernel transformation          │
├─────────────────────────────────────────────────┤
│ PROS:                  CONS:                     │
│ ✓ Handles non-linear   ✗ Slower training       │
│ ✓ Works in high-dim    ✗ Black box             │
│ ✓ Robust outliers      ✗ Sensitive to scale    │
│ ✓ Memory efficient     ✗ Kernel tuning needed  │
├─────────────────────────────────────────────────┤
│ HYPERPARAMETERS:       KERNELS:                │
│ • C (0.01-20)          • linear                │
│ • kernel               • rbf (default)         │
│   - linear             • poly                  │
│   - rbf                                        │
│   - poly               METRICS:                │
│                        • Accuracy              │
│                        • Precision             │
│                        • Recall                │
│                        • F1                    │
└─────────────────────────────────────────────────┘
```

### Decision Tree
```
┌─────────────────────────────────────────────────┐
│ USE: Interpretable classification               │
├─────────────────────────────────────────────────┤
│ STRUCTURE: Hierarchy of binary splits           │
│            Each node: Feature > Threshold?      │
├─────────────────────────────────────────────────┤
│ PROS:                  CONS:                     │
│ ✓ Highly interpretable ✗ Prone to overfitting  │
│ ✓ Captures interactions✗ Unstable              │
│ ✓ No scaling needed    ✗ Biased to high-card   │
│ ✓ Non-linear naturally ✗ Can't extrapolate     │
├─────────────────────────────────────────────────┤
│ HYPERPARAMETERS:       METRICS:                 │
│ • max_depth (2-20)     • Accuracy              │
│ • min_samples_split    • Precision             │
│                        • Recall                │
│                        • F1                    │
└─────────────────────────────────────────────────┘
```

---

## KEY PREPROCESSING STEPS

```
┌─────────────────────────────────────────────────┐
│  STEP 1: LOAD DATA                              │
│  └─ Read CSV with drug features                 │
├─────────────────────────────────────────────────┤
│  STEP 2: HANDLE MISSING VALUES                  │
│  ├─ mean: Use column average                    │
│  ├─ median: Use column median (robust)          │
│  └─ drop: Remove rows with NaN (data loss)      │
├─────────────────────────────────────────────────┤
│  STEP 3: ENCODE CATEGORICALS                    │
│  └─ LabelEncoder: Convert text → numbers        │
│     Example: ["Sensitive", "Resistant"] →       │
│              [0, 1]                             │
├─────────────────────────────────────────────────┤
│  STEP 4: OPTIONAL - SMILES → FINGERPRINTS       │
│  └─ Morgan Fingerprints (128-bit vector)        │
│     Captures molecular structure                │
├─────────────────────────────────────────────────┤
│  STEP 5: FEATURE SCALING                        │
│  └─ StandardScaler: (X - mean) / std_dev        │
│     Result: mean=0, std=1                       │
│     WHY: Distance-based models need scale       │
├─────────────────────────────────────────────────┤
│  STEP 6: TRAIN-TEST SPLIT                       │
│  └─ Typically 80:20 or 70:30                    │
│     Train: Learn model | Test: Evaluate         │
└─────────────────────────────────────────────────┘
```

---

## HYPERPARAMETER TUNING RULES OF THUMB

### Decision Tree
```
Problem: Model underfitting (too simple)
  → Increase max_depth
  → Decrease min_samples_split

Problem: Model overfitting (too complex)
  → Decrease max_depth
  → Increase min_samples_split
```

### Logistic Regression / SVM
```
Problem: Model overfitting
  → Decrease C (increase regularization)
  → Keep it simple

Problem: Model underfitting
  → Increase C (decrease regularization)
  → Allow more complexity

Rule: Start with C=1.0, adjust from there
```

### General
```
Always use cross-validation to find best hyperparameters
Don't just rely on single train-test split
GridSearchCV or RandomizedSearchCV for automation
```

---

## METRICS INTERPRETATION GUIDE

### For Regression (Linear Regression)
```
R² = 0.95 → Excellent! Model explains 95% of variance
R² = 0.70 → Good, explains 70%
R² = 0.50 → Fair, explains only half
R² < 0.30 → Poor, model not capturing patterns

RMSE = smaller → better
RMSE = same units as target (IC50), so interpretable
```

### For Classification (Logistic, SVM, Tree)
```
Accuracy = 0.95
  → 95% of predictions correct (good if balanced)

High Precision (0.95), Low Recall (0.60)
  → When we predict "Resistant", we're right 95% of times
     But we miss 40% of actual Resistant cases
  → Good for: "Better to miss than be wrong"
  → Example: Avoiding side effects

High Recall (0.95), Low Precision (0.60)
  → We catch 95% of actual Resistant cases
     But 40% of our predictions are wrong
  → Good for: "Better to catch everything"
  → Example: Screening for rare diseases

Balanced F1 Score
  → Harmonic mean of Precision & Recall
  → Use when both matter equally
```

---

## COMMON VIVA TRAP QUESTIONS

### Q: "Why not use accuracy as the only metric?"
**A:** Because accuracy can be misleading with imbalanced data.
```
Example: 99 "Sensitive", 1 "Resistant"
Model always predicts "Sensitive":
  Accuracy = 99% (misleading!)
  Recall = 0% (caught no Resistant)

Better to use F1-score or Precision+Recall
```

### Q: "What's the difference between fit() and predict()?"
**A:** 
```
fit(): Model LEARNS from training data
  - Computes parameters/coefficients
  - Finds decision boundaries
  - Takes time (training phase)

predict(): Model APPLIES learned knowledge to new data
  - Uses learned parameters
  - Makes predictions
  - Fast (inference phase)
```

### Q: "Why scale features?"
**A:**
```
Without scaling:
  Feature X1 (range 100-900) dominates
  Feature X2 (range -3 to 7) is ignored
  Distance-based algorithms biased

With scaling:
  All features on same scale (mean=0, std=1)
  All features contribute equally
  Better model performance

Note: Decision Tree doesn't need scaling
      (It uses thresholds, not distances)
```

### Q: "What's cross-validation?"
**A:**
```
Instead of single 80-20 split:

K-fold cross-validation (e.g., K=5):
1. Split data into 5 equal parts
2. Train on 4 parts, test on 1
3. Repeat 5 times (different fold held out each time)
4. Average the 5 scores

Advantages:
  ✓ Uses all data for both training and testing
  ✓ More reliable evaluation
  ✗ Slower (train K times)
```

---

## YOUR PROJECT'S WORKFLOW IN 30 SECONDS

```
📥 Upload Drug Data
    ↓
🧹 Preprocess (Handle missing, encode, scale)
    ↓
🔍 Explore (PCA, clustering, correlations)
    ↓
🤖 Train Models (Linear Reg, Logistic, SVM, Tree)
    ↓
📊 Evaluate (Accuracy, precision, recall, confusion matrix)
    ↓
🎯 Compare Models & Select Best
    ↓
📤 Export Results (CSV, PDF)
```

---

## QUESTION-ANSWER FRAMEWORK

### "Explain your project"
**Answer Template:**
1. **Problem:** How to predict drug response from molecular properties
2. **Data:** IC50 values, molecular properties, gene expression
3. **Approach:** Tried 4 different ML models
4. **Implementation:** Streamlit dashboard with 5 pages
5. **Result:** Achieved [X]% accuracy on test set, [Best Model] was best

### "Why this approach?"
**Template:**
1. **Why preprocessing?** Features on different scales confuse some algorithms
2. **Why these models?** Wanted to compare - simple vs complex, linear vs non-linear
3. **Why train-test split?** To evaluate on unseen data and detect overfitting
4. **Why metrics?** Different metrics for different scenarios (precision vs recall)

### "What are limitations?"
**Template:**
1. Small dataset (300 samples) → May not generalize
2. Only tested on one domain → Needs validation on other drugs
3. Linear regression assumes linearity → May miss non-linear patterns
4. No neural networks → Could capture more complex patterns

---

## MASTER THESE EQUATIONS

### Linear Regression
```
ŷ = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ
where β's are learned coefficients
```

### Logistic Regression
```
P(y=1) = 1 / (1 + e^-z)     (Sigmoid function)
where z = β₀ + β₁X₁ + β₂X₂ + ...
```

### Confusion Matrix
```
           Predicted
         Pos    Neg
Actual Pos TP    FN
      Neg FP    TN
```

### Precision
```
Precision = TP / (TP + FP)
"Of predicted positive, how many are actually positive?"
```

### Recall
```
Recall = TP / (TP + FN)
"Of actual positive, how many did we catch?"
```

### F1 Score
```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
Harmonic mean balancing precision and recall
```

### R² Score
```
R² = 1 - (SS_res / SS_tot)
where SS_res = sum of squared residuals
      SS_tot = total sum of squares
```

---

## DEFENSE CHECKLIST

Before your viva, make sure you can:

- [ ] Explain what drug response prediction is and why it matters
- [ ] Describe each of 4 models (concept, pros/cons, when to use)
- [ ] Explain preprocessing steps and why each is needed
- [ ] Discuss train-test split and why it's important
- [ ] Interpret accuracy, precision, recall, and F1
- [ ] Explain at least 2 hyperparameters in detail
- [ ] Describe overfitting vs underfitting with examples
- [ ] Explain StandardScaler and why SVM needs it
- [ ] Compare the 4 models (which is best for what?)
- [ ] Propose improvements to your project
- [ ] Answer "What would you do if..."
  - Dataset was 10x larger?
  - Dataset was 10x smaller?
  - Classes were highly imbalanced?
  - You had more computational budget?
  - You had less time?

---

## CONFIDENCE BUILDERS

**These topics are NOT in your project (don't try to explain them):**
- ✗ Neural networks
- ✗ Reinforcement learning
- ✗ Time series forecasting
- ✗ Natural language processing
- ✗ Deep learning

**These topics ARE in your project (you should know them well):**
- ✓ Supervised learning (regression & classification)
- ✓ Scikit-learn algorithms
- ✓ Feature scaling & preprocessing
- ✓ Train-test evaluation
- ✓ Hyperparameter tuning
- ✓ Model comparison & selection
- ✓ Performance metrics

---

**Good luck! You've got this! 🎓**
