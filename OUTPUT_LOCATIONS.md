# 📍 WHERE OUTPUTS ARE DISPLAYED ON YOUR DASHBOARD

## OVERVIEW: Output Locations in Model Arena

Your outputs are displayed in **Page 3: 🤖 Model Arena** with several sections:

```
┌─────────────────────────────────────────────────────────────────┐
│                     🤖 MODEL ARENA PAGE                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Section 1: Model Selection & Hyperparameters                  │
│  ├─ Dropdowns to choose model type                             │
│  ├─ Sliders to adjust hyperparameters                          │
│  └─ "▶ Train Model" button                                     │
│                                                                 │
│  Section 2: ✅ Success Message                                 │
│  └─ "✅ Logistic Regression trained in 0.234s"                │
│                                                                 │
│  Section 3: 📈 Performance Snapshot                            │
│  ├─ 4 Metric Boxes (top row)                                   │
│  │  ├─ Accuracy:  0.8750                                       │
│  │  ├─ Precision: 0.8667                                       │
│  │  ├─ Recall:    0.8462                                       │
│  │  └─ Train Time: 0.234s                                      │
│  │                                                              │
│  └─ 3 Tabs below metrics:                                      │
│     ├─ Tab 1: Distribution (Bar chart)                         │
│     ├─ Tab 2: Confusion Matrix (Heatmap)                       │
│     └─ Tab 3: Confidence (Histogram)                           │
│                                                                 │
│  Section 4: 🔮 What-If Analysis                                │
│  ├─ Input boxes (MW, logP, H-donors, etc.)                     │
│  ├─ "🔮 Make Prediction" button                                │
│  └─ ✅ Predicted Response: Resistant                           │
│                                                                 │
│  Section 5: 📊 Model Comparison                                │
│  └─ Comparison table of all trained models                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## SECTION 1: SUCCESS MESSAGE
**Location:** Right after clicking "▶ Train Model" button

**Code:**
```python
st.success(f"✅ {model_choice} trained in {elapsed:.3f}s")
```

**What you see:**
```
✅ Logistic Regression trained in 0.234s
```

**Visual Style:** Green success box with checkmark

---

## SECTION 2: PERFORMANCE SNAPSHOT

### For REGRESSION (Linear Regression):

**Location:** Below success message, in a bordered container

**What you see:**
```
┌─────────────────────────────────────────────────────┐
│              📈 Performance Snapshot                 │
├─────────────────────────────────────────────────────┤
│                                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │     MSE      │  │    RMSE      │  │     R2    │ │
│  │   0.2345     │  │   0.4840     │  │  0.8234   │ │
│  └──────────────┘  └──────────────┘  └───────────┘ │
│                                                      │
│        [Scatter Plot: Predicted vs Actual]          │
│        Showing trend line through data              │
│                                                      │
│        [Residual Plot]                              │
│        Showing prediction errors                    │
│                                                      │
│        [Prediction Trend Across Samples]            │
│        Line chart comparing actual vs predicted     │
│                                                      │
└─────────────────────────────────────────────────────┘
```

**Code:**
```python
# Display metrics in 3 columns
c1, c2, c3 = st.columns(3)
c1.metric("MSE", f"{mse:.4f}")
c2.metric("RMSE", f"{rmse:.4f}")
c3.metric("R2", f"{r2:.4f}")

# Display Plotly charts
st.plotly_chart(fig_pred, use_container_width=True)  # Scatter
st.plotly_chart(fig_res, use_container_width=True)   # Residual
st.plotly_chart(fig_seq, use_container_width=True)   # Trend
```

---

### For CLASSIFICATION (Logistic, SVM, Tree):

**Location:** Below success message

**What you see:**
```
┌─────────────────────────────────────────────────────┐
│              📈 Performance Snapshot                 │
├─────────────────────────────────────────────────────┤
│                                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────┐ │
│  │   Accuracy   │  │  Precision   │  │    Recall    │  │Train Time│ │
│  │   0.8750     │  │   0.8667     │  │   0.8462     │  │ 0.234s   │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────┘ │
│                                                      │
│  🎯 Prediction Visualization                        │
│                                                      │
│  [Tab 1] [Tab 2] [Tab 3]                            │
│  Distribution | Confusion Matrix | Confidence      │
│                                                      │
│  ┌────────────────────────────────────────────────┐ │
│  │ Currently showing: [Distribution Bar Chart]     │ │
│  │                                                │ │
│  │  Actual vs Predicted Class Counts             │ │
│  │                                                │ │
│  │  Sensitive: ████████ 50                       │ │
│  │  Resistant: ███████ 42                        │ │
│  └────────────────────────────────────────────────┘ │
│                                                      │
└─────────────────────────────────────────────────────┘
```

**Code:**
```python
# Display 4 metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{acc:.4f}")
c2.metric("Precision", f"{prec:.4f}")
c3.metric("Recall", f"{rec:.4f}")
c4.metric("Train Time", f"{info['time']:.3f}s")

# Create 3 tabs for visualization
vis_tabs = st.tabs(["Distribution", "Confusion Matrix", "Confidence"])

with vis_tabs[0]:  # Distribution Tab
    st.plotly_chart(fig_dist, use_container_width=True)

with vis_tabs[1]:  # Confusion Matrix Tab
    st.plotly_chart(fig_cm, use_container_width=True)

with vis_tabs[2]:  # Confidence Tab
    st.plotly_chart(fig_conf, use_container_width=True)
```

---

## SECTION 3: PERFORMANCE VISUALIZATION TABS

### Tab 1: Distribution
**What it shows:**
```
Bar chart comparing actual vs predicted class counts

      Count
        │
      50├─ Actual (Purple bar)
        │ │
        │ │ ██  Predicted (Pink bar)
      40├─ ██
        │ ██  ██
        │ ██  ██  ██
      30├─ ██  ██  ██
        │ ██  ██  ██  ██
        │ ██  ██  ██  ██
      20├─ ██  ██  ██  ██
        │ ██  ██  ██  ██
        │ ██  ██  ██  ██
      10├─ ██  ██  ██  ██
        │ ██  ██  ██  ██
        │ ██  ██  ██  ██
       0└─────────────────────
         Sensitive  Resistant
```

**Use Case:** See if model predictions match actual distribution

---

### Tab 2: Confusion Matrix
**What it shows:**
```
Heatmap showing true vs predicted

           Predicted
         Sensitive  Resistant
Actual
Sensitive   45         5       ← 45 correct, 5 wrong
Resistant    2        48       ← 2 wrong, 48 correct

Dark purple = low count
Bright pink = high count

Diagonal (45, 48) = Correct predictions ✓
Off-diagonal (5, 2) = Incorrect predictions ✗
```

**Code:**
```python
cm_mat = confusion_matrix(yt, yp, labels=labels)
fig_cm = px.imshow(
    cm_mat,
    x=[f"Pred {l}" for l in label_text],
    y=[f"True {l}" for l in label_text],
    text_auto=True,  # Show numbers in cells
    color_continuous_scale=[
        [0.0, "#1E1B4B"],    # Dark purple for low values
        [0.5, THEME_PRIMARY],
        [1.0, THEME_ACCENT], # Bright pink for high values
    ],
    title="Confusion Matrix",
)
st.plotly_chart(fig_cm, use_container_width=True)
```

---

### Tab 3: Confidence
**What it shows:**
```
Histogram of prediction confidence

Frequency
   │
10 ├─ ██
   │ ██ ██
 8 ├─ ██ ██ ██
   │ ██ ██ ██ ██
 6 ├─ ██ ██ ██ ██ ██
   │ ██ ██ ██ ██ ██
 4 ├─ ██ ██ ██ ██ ██
   │ ██ ██ ██ ██ ██ ██
 2 ├─ ██ ██ ██ ██ ██ ██ ██
   │ ██ ██ ██ ██ ██ ██ ██ ██
 0 └────────────────────────────
   0.0 0.2 0.4 0.6 0.8 1.0
   
   Correct (Green): High confidence ✓
   Incorrect (Orange): Lower confidence ✗
```

**Code:**
```python
probs = model_ref.predict_proba(info["X_te"])
confidence = np.max(probs, axis=1)  # Max probability per prediction
outcome = np.where(np.asarray(yt) == np.asarray(yp), "Correct", "Incorrect")

fig_conf = px.histogram(
    conf_df,
    x="Confidence",
    color="Outcome",
    nbins=20,
    barmode="overlay",
    color_discrete_map={
        "Correct": THEME_PRIMARY,
        "Incorrect": THEME_ACCENT,
    },
    title="Prediction Confidence Distribution",
)
st.plotly_chart(fig_conf, use_container_width=True)
```

---

## SECTION 4: WHAT-IF ANALYSIS (REAL-TIME PREDICTION)

**Location:** Below Performance Snapshot section

**What you see:**
```
┌─────────────────────────────────────────────────────┐
│      🔮 What-If Analysis (Real-Time Prediction)     │
├─────────────────────────────────────────────────────┤
│                                                      │
│  Enter feature values to make a prediction:         │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐                │
│  │ MW (Column)  │  │ logP (Col)   │                │
│  │   [650 ↑↓]   │  │  [2.5 ↑↓]    │                │
│  └──────────────┘  └──────────────┘                │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐                │
│  │ H-donors     │  │  H-acceptors │                │
│  │   [3 ↑↓]     │  │  [8 ↑↓]      │                │
│  └──────────────┘  └──────────────┘                │
│                                                      │
│  [🔮 Make Prediction]  ← Click to get prediction    │
│                                                      │
│  ✅ Predicted Response: Resistant                  │
│     (Output appears after clicking button)         │
│                                                      │
└─────────────────────────────────────────────────────┘
```

**Code:**
```python
st.subheader("🔮 What-If Analysis (Real-Time Prediction)")

# Create input boxes (max 4 per row)
wi_vals = {}
cols_wi = st.columns(min(4, len(display_feats)))

for i, fname in enumerate(display_feats):
    col_idx = i % 4
    col_mean = float(np.mean(X[:, i]))
    wi_vals[fname] = cols_wi[col_idx].number_input(
        fname,
        value=round(col_mean, 3),
        key=f"wi_{fname}",
    )

# Prediction button
if st.button("🔮 Make Prediction", type="primary", use_container_width=True):
    row = np.zeros((1, n_feats))
    for i, fname in enumerate(display_feats):
        row[0, i] = wi_vals[fname]
    
    pred = model.predict(row)[0]
    
    # Display output
    if task == "Regression":
        st.success(f"**Predicted IC50:** {pred:.4f}")
    else:
        label_map = {0: "Sensitive", 1: "Resistant"}
        st.success(f"**Predicted Response:** {label_map.get(int(pred), str(pred))}")
```

---

## SECTION 5: MODEL COMPARISON

**Location:** Below What-If Analysis

**What you see:**
```
┌─────────────────────────────────────────────────────┐
│              📊 Model Comparison                     │
├─────────────────────────────────────────────────────┤
│                                                      │
│                Model  Accuracy  Precision Recall F1 │
│  ──────────────────────────────────────────────────│
│  Logistic Reg  0.8750   0.8667   0.8462   0.8550   │
│  SVM           0.8900   0.8900   0.8750   0.8824   │
│  Decision Tree 0.8500   0.8333   0.8333   0.8333   │
│                                                      │
│  (Searchable, sortable table)                       │
│                                                      │
└─────────────────────────────────────────────────────┘
```

**Code:**
```python
st.subheader("📊 Model Comparison")
tm = st.session_state.trained_models

if len(tm) >= 1:
    rows = []
    for name, info in tm.items():
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(info["y_true"], info["y_pred"]), 4),
            "Precision": round(precision_score(...), 4),
            "Recall": round(recall_score(...), 4),
            "Train Time (s)": round(info["time"], 4),
        })
    
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
```

---

## COMPLETE VISUAL LAYOUT

```
┌─────────────────────────────────────────────────────────────────┐
│                     🤖 MODEL ARENA                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  INPUT CONTROLS (Top)                                           │
│  ├─ Model Selection (Radio buttons)                             │
│  │  ○ Linear Regression  ○ Logistic Regression                 │
│  │  ○ SVM                ○ Decision Tree                        │
│  │                                                              │
│  ├─ Hyperparameters (Sliders/Selectboxes)                       │
│  │  Regularization C ▁▁▁▁●▁▁▁▁ (1.0)                            │
│  │  Max Iterations ▁▁▁●▁▁▁▁▁▁ (300)                             │
│  │                                                              │
│  └─ [▶ Train Model] Button                                      │
│                                                                 │
│  ════════════════════════════════════════════════════════════  │
│                                                                 │
│  ✅ SUCCESS MESSAGE                                             │
│  ✅ Logistic Regression trained in 0.234s                      │
│                                                                 │
│  ════════════════════════════════════════════════════════════  │
│                                                                 │
│  📈 PERFORMANCE SNAPSHOT                                        │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌────────┐ │
│  │   Accuracy   │ │  Precision   │ │    Recall    │ │ Train  │ │
│  │   0.8750     │ │   0.8667     │ │   0.8462     │ │ 0.234s │ │
│  └──────────────┘ └──────────────┘ └──────────────┘ └────────┘ │
│                                                                 │
│  🎯 PREDICTION VISUALIZATION (Tabbed)                           │
│  ┌─[Distribution]─[Confusion Matrix]─[Confidence]─────────────┐│
│  │                                                             ││
│  │  [Bar Chart showing Actual vs Predicted Distribution]     ││
│  │                                                             ││
│  └─────────────────────────────────────────────────────────────┘│
│                                                                 │
│  ════════════════════════════════════════════════════════════  │
│                                                                 │
│  🔮 WHAT-IF ANALYSIS                                            │
│  ┌──────────────┐ ┌──────────────┐                             │
│  │ MW [650 ↑↓]  │ │ logP [2.5↑↓] │                             │
│  └──────────────┘ └──────────────┘                             │
│  ┌──────────────┐ ┌──────────────┐                             │
│  │ H-donors [3] │ │ H-accept [8] │                             │
│  └──────────────┘ └──────────────┘                             │
│                                                                 │
│  [🔮 Make Prediction]                                           │
│  ✅ Predicted Response: Resistant   ← OUTPUT APPEARS HERE     │
│                                                                 │
│  ════════════════════════════════════════════════════════════  │
│                                                                 │
│  📊 MODEL COMPARISON                                            │
│  ┌────────────────────────────────────────────────────────────┐│
│  │ Model         Accuracy  Precision  Recall  Train Time      ││
│  │ Logistic Reg   0.8750   0.8667    0.8462   0.2340         ││
│  │ SVM            0.8900   0.8900    0.8750   0.3560         ││
│  │ Decision Tree  0.8500   0.8333    0.8333   0.1200         ││
│  └────────────────────────────────────────────────────────────┘│
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## STREAMLIT DISPLAY FUNCTIONS USED

| Function | Purpose | Location |
|----------|---------|----------|
| `st.success()` | Green success message | After training |
| `st.metric()` | Large number display | Performance metrics |
| `st.columns()` | Side-by-side layout | Metrics arrangement |
| `st.plotly_chart()` | Interactive charts | Visualizations |
| `st.tabs()` | Tabbed content | Prediction viz tabs |
| `st.button()` | Clickable button | Train & Predict buttons |
| `st.number_input()` | Numeric input | What-If feature values |
| `st.dataframe()` | Table display | Model comparison |
| `st.subheader()` | Section title | Section headers |
| `st.container(border=True)` | Grouped content | Card-like containers |

---

## EXAMPLE: REGRESSION OUTPUT

When you train Linear Regression, you see:

```
✅ Linear Regression trained in 0.156s

📈 Performance Snapshot

┌─────────────┬─────────────┬─────────────┐
│     MSE     │    RMSE     │     R2      │
│  0.2567     │   0.5067    │   0.8234    │
└─────────────┴─────────────┴─────────────┘

[Scatter Plot: Predicted vs Actual Values]
 - X-axis: Actual IC50
 - Y-axis: Predicted IC50
 - Shows fitted trend line
 - Points near line = good predictions

[Residual Plot]
 - X-axis: Predicted IC50
 - Y-axis: Residuals (error)
 - Points near center line = good
 - Points far = poor predictions

[Prediction Trend Across Test Samples]
 - X-axis: Sample number (0-60)
 - Y-axis: IC50 value
 - Purple line = Actual values
 - Pink line = Predicted values
 - Close lines = good predictions
```

---

## EXAMPLE: CLASSIFICATION OUTPUT

When you train Logistic Regression, you see:

```
✅ Logistic Regression trained in 0.234s

📈 Performance Snapshot

┌──────────────┬──────────────┬──────────────┬──────────────┐
│   Accuracy   │  Precision   │    Recall    │  Train Time  │
│   0.8750     │   0.8667     │   0.8462     │   0.2340s    │
└──────────────┴──────────────┴──────────────┴──────────────┘

🎯 Prediction Visualization

[Distribution Tab]
Bar chart comparing Actual vs Predicted class counts

[Confusion Matrix Tab]
Heatmap showing:
           Predicted
         Sens  Resist
Actual S   45      5
      R     2     48

[Confidence Tab]
Histogram showing model confidence scores
Correct predictions: High confidence ✓
Incorrect predictions: Lower confidence ✗
```

---

## KEY TAKEAWAY

**All outputs are displayed in Page 3 (Model Arena):**

✅ **After Training:**
- Success message
- Performance metrics (4 boxes)
- Visualization tabs (Distribution/Confusion/Confidence)

✅ **Real-Time Prediction:**
- User input boxes
- Prediction button
- Output: "Predicted Response: Resistant" or "Predicted IC50: 1.2345"

✅ **Comparison:**
- Table showing all trained models

Everything is beautifully styled with purple/pink theme, responsive layout, and interactive Plotly charts! 🎨
