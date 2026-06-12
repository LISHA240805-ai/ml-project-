# 🧬 Drug Response Prediction: Complete Workflow & Code Explanation

## WHERE DOES DRUG RESPONSE PREDICTION HAPPEN?

Your drug response prediction happens in **Page 3: 🤖 Model Arena** of your dashboard.

```
Dashboard Navigation:
🗂️ Data Center → 🔬 Exploratory Lab → 🤖 Model Arena ← YOU ARE HERE → 📊 Analytics Suite → 📦 Export Center
                                    (Prediction happens here!)
```

---

## COMPLETE PREDICTION WORKFLOW

### STEP 1: DATA PREPARATION (Data Center)
```
CSV File Upload
    ↓
Load Features (MW, logP, H-donors, etc.) → X
Load Target (IC50 or Response) → y
    ↓
Handle Missing Values (mean/median/drop)
    ↓
Encode Categorical Features (text → numbers)
    ↓
StandardScaler: Normalize features
    ↓
Save in session_state:
  - st.session_state.X_scaled  (features)
  - st.session_state.y         (targets)
  - st.session_state.feature_names (column names)
```

**CODE (from Data Center section):**
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.session_state.df_clean = df_c
st.session_state.X_scaled = X_scaled
st.session_state.y = y_raw
st.session_state.feature_names = feature_cols
st.session_state.scaler = scaler
```

---

### STEP 2: TRAIN-TEST SPLIT (Model Arena)
```
All Preprocessed Data
    ↓
Split 80-20 (or user configurable)
    ├─ Training Data (80%) → Used to teach the model
    └─ Test Data (20%) → Used to evaluate the model
```

**CODE:**
```python
test_size = st.slider(
    "Test Set Size (%)",
    10,
    40,
    20,  # Default 20%
) / 100

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, 
    test_size=test_size, 
    random_state=42
)
```

**What it means:**
- `X_tr`: Training features (80% of data)
- `y_tr`: Training targets (80% of data)
- `X_te`: Test features (20% of data) - **Hidden from model during training**
- `y_te`: Test targets (20% of data) - **Hidden from model during training**

---

### STEP 3: MODEL TRAINING & PREDICTION

#### 3A. USER SELECTS MODEL & HYPERPARAMETERS
```
Model Choice: Linear Regression / Logistic Regression / SVM / Decision Tree

For each model:
  - Set hyperparameters (C value, max_depth, kernel, etc.)
  - Click "▶ Train Model" button
```

**CODE:**
```python
if model_choice == "Linear Regression":
    model = LinearRegression(
        fit_intercept=hp.get("fit_intercept", True),
        positive=hp.get("positive", False)
    )
    
elif model_choice == "Logistic Regression":
    model = LogisticRegression(
        C=hp["C"],                    # Regularization strength
        max_iter=hp["max_iter"],      # Max iterations
        random_state=42
    )
    
elif model_choice == "Support Vector Machine (SVM)":
    model = SVC(
        C=hp["C"],                    # Margin trade-off
        kernel=hp["kernel"],          # linear, rbf, poly
        probability=True,
        random_state=42
    )
    
else:  # Decision Tree
    model = DecisionTreeClassifier(
        max_depth=hp["max_depth"],
        min_samples_split=hp["min_samples_split"],
        random_state=42,
    )
```

---

#### 3B. FIT MODEL ON TRAINING DATA
```
Model + Training Data (X_tr, y_tr)
    ↓
    model.fit(X_tr, y_tr)
    ↓
Model learns patterns from training data
(learns coefficients for Linear Reg,
 learns boundaries for SVM/Tree,
 learns probabilities for Logistic Reg)
```

**CODE:**
```python
stage.info("Fitting model on training data...")
progress.progress(45, text="Fitting model on training data...")
model.fit(X_tr, y_tr)  # ← LEARNING HAPPENS HERE
```

**What happens inside `fit()`:**
- For **Linear Regression**: Calculates β coefficients
  ```
  β = (X^T X)^-1 X^T y
  ```

- For **Logistic Regression**: Uses gradient descent to minimize log loss

- For **SVM**: Finds optimal hyperplane maximizing margin

- For **Decision Tree**: Recursively splits features based on information gain

---

#### 3C. MAKE PREDICTIONS ON TEST DATA
```
Test Data (X_te) — Features the model has NEVER seen
    ↓
    y_pred = model.predict(X_te)
    ↓
Predicted Values (same length as X_te)
```

**CODE:**
```python
stage.info("Scoring and generating predictions...")
progress.progress(78, text="Scoring and generating predictions...")
y_pred = model.predict(X_te)  # ← PREDICTION ON TEST DATA

# Save for later use
st.session_state.trained_models[model_choice] = {
    "model": model,
    "y_pred": y_pred,        # Predictions on test set
    "y_true": y_te,          # Actual values on test set
    "X_tr": X_tr,
    "X_te": X_te,
    "time": elapsed,
    "task": task,
    "hyperparams": hp,
}
```

---

### STEP 4: REAL-TIME PREDICTION (What-If Analysis)
```
User enters drug features manually
(e.g., MW=650, logP=2.5, H-donors=3)
    ↓
Convert to numpy array
    ↓
    pred = model.predict(row)
    ↓
Output prediction
```

**CODE:**
```python
st.write("Enter feature values to make a prediction:")
wi_vals = {}
cols_wi = st.columns(min(4, len(display_feats)))

# Create input boxes for first 8 features
for i, fname in enumerate(display_feats):
    col_idx = i % 4
    col_mean = float(np.mean(X[:, i]))
    wi_vals[fname] = cols_wi[col_idx].number_input(
        fname,
        value=round(col_mean, 3),
        key=f"wi_{fname}",
        help=f"Mean value: {col_mean:.3f}",
    )

# When user clicks "Make Prediction"
if st.button("🔮 Make Prediction", type="primary", use_container_width=True):
    # Create input row with all features
    row = np.zeros((1, n_feats))
    
    for i, fname in enumerate(display_feats):
        row[0, i] = wi_vals[fname]  # Fill in user inputs
    
    # Make prediction
    pred = model.predict(row)[0]  # Get single prediction
    
    # Display result
    if task == "Regression":
        st.success(f"**Predicted IC50:** {pred:.4f}")
    else:
        label_map = {0: "Sensitive", 1: "Resistant"}
        st.success(f"**Predicted Response:** {label_map.get(int(pred), str(pred))}")
```

---

## HOW DRUG RESPONSE OUTPUT IS GENERATED

### FOR REGRESSION TASK (Linear Regression)

```
INPUT: Drug features
  row = [MW=650, logP=2.5, H-donors=3, ..., gene_expr_20=0.5]
       = [650, 2.5, 3, ..., 0.5]

PREDICTION:
  pred = β₀ + β₁(650) + β₂(2.5) + β₃(3) + ... + β₂₀(0.5)
  pred = -1.5 + 0.003(650) - 0.4(2.5) + 0.2(3) + ... + 0.1(0.5)
  pred = 1.2345

OUTPUT:
  "✅ Predicted IC50: 1.2345"
  
INTERPRETATION:
  IC50 = 1.2345 → Drug is potent (lower IC50 = better drug)
```

**Example Code Flow:**
```python
# After training Linear Regression
model = LinearRegression(fit_intercept=True)
model.fit(X_tr, y_tr)

# model.coef_ = [0.003, -0.4, 0.2, ..., β₂₀]
# model.intercept_ = -1.5

# User inputs: MW=650, logP=2.5, H-donors=3, ...
row = np.array([[650, 2.5, 3, ...]])

# Prediction
pred = model.predict(row)[0]
# Internally: pred = model.intercept_ + np.dot(model.coef_, row)

print(f"Predicted IC50: {pred:.4f}")
```

---

### FOR CLASSIFICATION TASK (Logistic Regression, SVM, Decision Tree)

#### LOGISTIC REGRESSION
```
INPUT: Drug features
  row = [MW=650, logP=2.5, H-donors=3, ..., gene_expr_20=0.5]

SIGMOID CALCULATION:
  z = β₀ + β₁(650) + β₂(2.5) + ... + β₂₀(0.5)
  z = 0.5 + 0.01(650) - 0.2(2.5) + ...
  z = 0.8
  
  P(Resistant) = 1 / (1 + e^-0.8)
  P(Resistant) = 1 / (1 + 0.449)
  P(Resistant) = 0.69 (69%)

DECISION:
  If P(Resistant) > 0.5 → Predict "Resistant"
  If P(Resistant) ≤ 0.5 → Predict "Sensitive"
  
  Since 0.69 > 0.5 → RESISTANT

OUTPUT:
  "✅ Predicted Response: Resistant"
  (Confidence: 69%)
```

---

#### SUPPORT VECTOR MACHINE (SVM)
```
INPUT: Drug features
  row = [MW=650, logP=2.5, H-donors=3, ...]

KERNEL TRANSFORMATION (if using rbf kernel):
  φ(x) = Radial Basis Function transformation
  Takes data to higher dimensional space

DECISION BOUNDARY:
  f(x) = sign(w · φ(x) + b)
  
  If f(x) > 0 → Predict "Resistant"
  If f(x) < 0 → Predict "Sensitive"

OUTPUT:
  "✅ Predicted Response: Resistant"
```

---

#### DECISION TREE
```
INPUT: Drug features
  row = [MW=650, logP=2.5, H-donors=3, ...]

TRAVERSE TREE:
  Start at root
  
  Q1: Is MW > 500?
      650 > 500? YES → Go left
  
  Q2: Is logP > 3?
      2.5 > 3? NO → Go right
  
  Q3: Is H_donors > 2?
      3 > 2? YES → Go left
  
  Reached LEAF NODE: 95% of samples here are "Resistant"
  
OUTPUT:
  "✅ Predicted Response: Resistant"

DECISION PATH:
  MW(650) > 500 YES → logP(2.5) ≤ 3 → H_donors(3) > 2 → RESISTANT
```

---

## COMPLETE DATA FLOW DIAGRAM

```
┌─────────────────────────────────────────────────────────────────┐
│ PAGE 1: DATA CENTER                                             │
│ ─────────────────────────────────────────────────────────────── │
│ Upload CSV with features: [MW, logP, H-donors, IC50, response] │
│         ↓                                                        │
│ Preprocessing:                                                  │
│   • Handle missing values                                       │
│   • Encode categorical features                                 │
│   • StandardScaler: Normalize to mean=0, std=1                 │
│         ↓                                                        │
│ Session State:                                                  │
│   X_scaled (features)                                           │
│   y (targets)                                                   │
│   feature_names                                                 │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ PAGE 3: MODEL ARENA                                             │
│ ─────────────────────────────────────────────────────────────── │
│ Step 1: Train-Test Split (80-20)                               │
│   X_tr, y_tr ──→ Training Data                                  │
│   X_te, y_te ──→ Test Data (hidden from model)                 │
│         ↓                                                        │
│ Step 2: Select Model & Hyperparameters                         │
│   • Linear Regression: fit_intercept, positive                 │
│   • Logistic Regression: C, max_iter                           │
│   • SVM: C, kernel                                              │
│   • Decision Tree: max_depth, min_samples_split                │
│         ↓                                                        │
│ Step 3: FIT MODEL                                               │
│   model.fit(X_tr, y_tr)  ← Learning happens                    │
│         ↓                                                        │
│ Step 4: TEST MODEL (Evaluation)                                │
│   y_pred = model.predict(X_te)  ← Predictions on unseen data  │
│         ↓                                                        │
│ Step 5: REAL-TIME PREDICTION (What-If Analysis)                │
│   User enters: MW=650, logP=2.5, H-donors=3, ...               │
│   row = np.array([[650, 2.5, 3, ...]])                         │
│   pred = model.predict(row)[0]  ← Single prediction            │
│   Display: "Predicted Response: Resistant"                     │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ PAGE 4: ANALYTICS SUITE                                         │
│ ─────────────────────────────────────────────────────────────── │
│ • Confusion Matrix (compare y_true vs y_pred)                  │
│ • Feature Importance (which features matter most?)             │
│ • Classification Report (precision, recall, F1)                │
│ • EDA (exploratory data analysis)                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## STEP-BY-STEP EXAMPLE: Making a Drug Response Prediction

### Scenario: You have a new drug compound with properties:
```
MW (Molecular Weight): 650
logP (Lipophilicity): 2.5
H-donors: 3
H-acceptors: 8
TPSA: 95
Rotatable Bonds: 5
Aromatic Rings: 2
Gene_expr_1: 0.3
Gene_expr_2: -0.5
... (more features)
```

### Workflow:

**STEP 1: User loads data in Data Center**
```python
# Data Center - Preprocessing
df = pd.read_csv("drugs.csv")
# Drop rows with NaN, encode categories, scale
X_scaled = StandardScaler().fit_transform(X)
# Save to session state
st.session_state.X_scaled = X_scaled
st.session_state.feature_names = ["MW", "logP", "H_donors", ...]
```

**STEP 2: User trains model in Model Arena**
```python
# Model Arena - Model Selection
model_choice = "Logistic Regression"
hp = {"C": 1.0, "max_iter": 300}

# Train-Test Split
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2)

# Create Model
model = LogisticRegression(C=1.0, max_iter=300, random_state=42)

# FIT (Learn from training data)
model.fit(X_tr, y_tr)

# PREDICT on test data
y_pred = model.predict(X_te)

# Store for later use
st.session_state.trained_models["Logistic Regression"] = {
    "model": model,
    "y_pred": y_pred,
    "y_true": y_te,
}
```

**STEP 3: User makes prediction in What-If Analysis**
```python
# What-If Analysis (Real-Time Prediction)
# User manually enters drug properties in input boxes:
wi_vals = {
    "MW": 650,
    "logP": 2.5,
    "H_donors": 3,
    "H_acceptors": 8,
    "TPSA": 95,
    "Rotatable_Bonds": 5,
    "Aromatic_Rings": 2,
    "Gene_expr_1": 0.3,
    "Gene_expr_2": -0.5,
    # ... (up to 8 features shown)
}

# Create input row
row = np.zeros((1, n_features))
for i, fname in enumerate(feature_names[:8]):
    row[0, i] = wi_vals[fname]

# MAKE PREDICTION
pred = model.predict(row)[0]
# pred = 1 (Resistant) or 0 (Sensitive)

# Display result
label_map = {0: "Sensitive", 1: "Resistant"}
st.success(f"**Predicted Response:** {label_map[int(pred)]}")
```

**OUTPUT ON DASHBOARD:**
```
✅ Predicted Response: Resistant
```

---

## OUTPUT VISUALIZATION IN YOUR DASHBOARD

### What you see on page 3 (Model Arena):

#### 1. Performance Snapshot
```
┌─────────────────┬─────────────────┬─────────────────┐
│   Accuracy      │   Precision     │   Recall        │
│   0.8750        │   0.8667        │   0.8462        │
└─────────────────┴─────────────────┴─────────────────┘
```

#### 2. For Regression (Linear Regression):
```
Predicted vs Actual Values (Scatter Plot)
│
│         ╱╱
│       ╱
│     ╱╱╱
│   ╱
│ ╱
└─────────────→
  Actual IC50
```

#### 3. For Classification (Logistic, SVM, Tree):
```
Confusion Matrix:
           Predicted
         Sens  Resist
Actual S   45      5
      R     2     48
```

#### 4. What-If Analysis Output:
```
🔮 MAKE PREDICTION BUTTON

User enters:
  MW: 650
  logP: 2.5
  H-donors: 3
  ...

✅ Predicted Response: Resistant
```

---

## KEY FUNCTIONS EXPLAINED

### 1. `model.fit(X_train, y_train)`
**What it does:** Trains the model on training data
**Returns:** Nothing (modifies model in-place)
**Time:** Takes longest time
**Example:**
```python
model = LogisticRegression()
model.fit(X_tr, y_tr)  # Model learns relationships
```

### 2. `model.predict(X_test)`
**What it does:** Makes predictions on new data
**Returns:** Array of predictions
**Time:** Very fast
**Example:**
```python
y_pred = model.predict(X_te)  # Returns [1, 0, 1, 1, ...]
```

### 3. `model.predict_proba(X_test)`
**What it does:** Returns probability for each class
**Returns:** Array of probabilities (e.g., [[0.3, 0.7]])
**Used for:** Confidence scores
**Example:**
```python
probs = model.predict_proba(X_te)
# Returns [[prob_class_0, prob_class_1], ...]
# Example: [[0.3, 0.7]] means 30% Sensitive, 70% Resistant
```

---

## COMMON QUESTIONS

### Q: Why is the prediction different when I change hyperparameters?
**A:** Because hyperparameters change how the model learns:
```
Different C value → Different decision boundary
Different max_depth → Different tree structure
Different kernel → Different transformation

Result: Different predictions
```

### Q: Why do I need training data?
**A:** The model learns from training data:
```
No training → Model doesn't know anything
Only training → Model memorizes, doesn't generalize
Training + Testing → Model learns AND generalizes
```

### Q: Can I predict on just 1 feature?
**A:** No, the model expects all features:
```python
# During fit: model.fit(X_tr)  # X_tr has 26 features
# During predict: model.predict(row)  # row must also have 26 features

# If you provide only 8 features:
row = np.zeros((1, 26))  # Initialize all 26
row[0, :8] = user_inputs  # Fill first 8
row[0, 8:] = 0  # Rest = 0 (assumes mean value)
```

### Q: What does "Predicted IC50: 1.2345" mean?
**A:** 
```
IC50 = 1.2345 (concentration needed to inhibit 50% of cells)
Lower IC50 → More potent drug (better)
Higher IC50 → Less potent drug (worse)

Example:
  IC50 = 0.5 → Very potent (works at low concentration)
  IC50 = 5.0 → Less potent (needs high concentration)
```

### Q: What does "Predicted Response: Resistant" mean?
**A:**
```
Resistant = Drug doesn't work well on this cell/compound
Sensitive = Drug works well on this cell/compound

Model predicts: "This drug will be RESISTANT to this compound"
Meaning: The cancer cells won't respond to this drug
```

---

## SUMMARY: FULL PREDICTION PIPELINE

```
┌─────────────────────────────────────────────────────────────┐
│                    YOUR WORKFLOW                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│ 1. UPLOAD DATA (Data Center)                                │
│    CSV → Load → Preprocess → Standardize                    │
│                                                              │
│ 2. SPLIT DATA (Model Arena)                                 │
│    All Data → 80% Train + 20% Test                          │
│                                                              │
│ 3. SELECT MODEL (Model Arena)                               │
│    Choose: Linear Reg / Logistic / SVM / Tree               │
│                                                              │
│ 4. TRAIN MODEL (Model Arena)                                │
│    Model learns from 80% training data                      │
│    [model.fit(X_train, y_train)]                            │
│                                                              │
│ 5. EVALUATE MODEL (Model Arena)                             │
│    Test on 20% unseen test data                             │
│    [y_pred = model.predict(X_test)]                         │
│    Calculate: Accuracy, Precision, Recall, etc.             │
│                                                              │
│ 6. MAKE PREDICTION (What-If Analysis)                       │
│    User enters: MW=650, logP=2.5, ...                       │
│    [pred = model.predict(row)]                              │
│                                                              │
│ 7. DISPLAY RESULT (Dashboard)                               │
│    "Predicted Response: Resistant"                          │
│    or                                                        │
│    "Predicted IC50: 1.2345"                                 │
│                                                              │
│ 8. ANALYZE & EXPORT (Analytics Suite + Export Center)       │
│    Confusion Matrix, Feature Importance, PDF Report         │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

Hope this clearly explains where and how drug response prediction happens in your project!
