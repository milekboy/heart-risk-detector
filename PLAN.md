# 🫀 Heart Disease Risk Prediction Mobile App — Implementation Plan

## Goal

Build a clean and professional mobile application using Expo React Native that predicts the likelihood of heart disease risk using machine learning.

The application will:
- collect cardiovascular-related user inputs
- send the data to a deployed ML backend
- return a heart disease risk prediction
- display risk level and confidence clearly
- provide simple explainability insights

The app should remain:
- lightweight
- academic
- presentation-ready
- medically cautious
- easy to maintain

---

# Important Project Constraints

Focus on:
- polished mobile UI
- reliable ML predictions
- smooth user experience
- stable API integration
- maintainable architecture

Avoid:
- authentication systems
- cloud databases
- complex animations
- unnecessary third-party services
- over-engineering
- excessive medical claims

Predictions must be framed as:
- “risk assessment”
NOT:
- “medical diagnosis”

---

# Design Reference

Visual Style Requirements:

- Clean modern healthcare aesthetic
- Soft off-white/light gray background
- Elegant dark typography
- Minimal UI with spacious layout
- Rounded cards and inputs
- Subtle shadows and borders
- Calm red/pink accent colors for risk-related UI
- Professional academic appearance
- Avoid clutter and overly playful visuals

Characteristics:
- soft light background
- elegant dark typography
- subtle red/pink accents
- minimal premium UI
- rounded cards
- calm medical aesthetic
- readable spacing
Use comfortable spacing and layouts optimized for phone screens.

Avoid:
- cartoonish visuals
- heavy gradients
- overly playful styling
- cluttered dashboards

---

# App Navigation Structure

## Bottom Tabs
1. Home
2. Risk Check

## Stack Screen
3. Result Screen

The Result screen should NOT appear in bottom tabs.

---

# [x] Step 1 — Prepare Dataset and Train XGBoost Model

Tasks:
- Use the Kaggle Cardiovascular Disease Dataset only
- Inspect dataset columns and understand feature meanings
- Clean and preprocess the dataset
- Convert age from days to years
- Calculate BMI using height and weight
- Remove unrealistic or invalid records:
  - impossible blood pressure values
  - unrealistic height/weight values
  - duplicate records if present
- Handle missing values if present
- Normalize numerical features where necessary
- Select important predictive features

Recommended Features:

Numerical Features:
- age
- height
- weight
- BMI (calculated internally)
- systolic blood pressure
- diastolic blood pressure

Categorical Features:
- gender
- cholesterol level
- glucose level
- smoking status
- alcohol consumption
- physical activity

Feature Encoding:

Gender:
- Female = 1
- Male = 2

Cholesterol:
- Normal = 1
- Above Normal = 2
- Well Above Normal = 3

Glucose:
- Normal = 1
- Above Normal = 2
- Well Above Normal = 3

Smoking:
- No = 0
- Yes = 1

Alcohol Consumption:
- No = 0
- Yes = 1

Physical Activity:
- Not Active = 0
- Active = 1

Train:
- XGBoost classifier

Evaluate using:
- Accuracy
- Precision
- Recall
- AUC-ROC

Important:
Prioritize:
- prediction stability
- deployment simplicity
- medically understandable inputs
- mobile-friendly user input experience

The model should function as:
- a cardiovascular risk assessment tool
NOT:
- a medical diagnosis system

Success Criteria:
- Clean training dataset prepared
- XGBoost model trained successfully
- Evaluation metrics recorded
- Model produces stable and reliable predictions
- Selected features align with mobile app form inputs

# [x] Step 2 — Save Trained Artifacts

Save:
- model.pkl
- scaler.pkl
- features.json

Create:
- train.py

Requirements:
- Ensure reproducibility
- Maintain consistent feature ordering
- Keep training pipeline clean and modular

Success Criteria:
- Artifacts load correctly
- Predictions are reproducible

---

# [x] Step 3 — Build FastAPI Backend

Create FastAPI backend inside:
- backend/

Endpoints:
- POST /predict
- GET /health

Requirements:
- Load model and scaler on startup
- Validate input using Pydantic
- Return:
  - risk prediction
  - confidence score
  - risk category

Prediction categories:
- Low Risk
- Moderate Risk
- High Risk

Important:
Use medically safe wording.

Avoid:
- “You have heart disease”

Prefer:
- “Higher likelihood of cardiovascular risk”

Success Criteria:
- Backend works locally
- API responses are stable and validated

---

# [x] Step 4 — Test Backend Locally

Tasks:
- Run FastAPI using uvicorn
- Test endpoints in Swagger (/docs)
- Validate sample predictions
- Test invalid inputs
- Confirm /health endpoint works

Success Criteria:
- Backend handles requests reliably
- No crashes during validation testing

---

# [x] Step 5 — Create Expo React Native Mobile App

Initialize:
- Expo React Native app

Create folders:
- screens/
- components/
- services/
- constants/

Install:
- axios
- react-navigation
- react-native-safe-area-context

Configure:
- bottom tabs
- stack navigation

App Structure:
Tabs:
- Home
- Risk Check

Stack:
- Result Screen

Success Criteria:
- App launches successfully in Expo Go
- Navigation works correctly

---

# [x] Step 6 — Build Home Screen

Create a polished Home screen containing:

Sections:
- Project title
- Student details
- Supervisor
- Department
- Institution
- Short project description
- Brief explanation of AI heart risk prediction

Optional:
- small cardiovascular health tips section

UI Requirements:
- elegant card layout
- rounded containers
- subtle shadows
- professional academic feel

Success Criteria:
- Home screen looks polished
- Information hierarchy is clear

---

# [x] Step 7 — Build Risk Check Screen

Create mobile-friendly form for user inputs.

Input Fields:

Numerical Inputs:
- Age
- Height (cm)
- Weight (kg)
- Systolic Blood Pressure
- Diastolic Blood Pressure

Dropdown Inputs:
- Gender
- Cholesterol Level
- Glucose Level
- Smoking Status
- Alcohol Consumption
- Physical Activity
Additional Form Logic:
- Calculate BMI internally using height and weight
- Validate all user inputs before submission
- Convert dropdown and toggle selections into model-compatible numerical values

Input Validation Rules:
- Age must be between 18 and 100
- Height must be between 120 and 220 cm
- Weight must be between 30 and 250 kg
- Systolic BP must be between 70 and 250
- Diastolic BP must be between 40 and 180

Requirements:
- ScrollView support
- KeyboardAvoidingView
- Validation before submit
- Mobile-friendly spacing
- Large touch-friendly inputs

Add:
- “Check My Risk” button
- loading state
- helper text

Important:
Keep form visually simple and non-intimidating.

Success Criteria:
- Form works smoothly on mobile
- Validation prevents invalid submissions

---

# [x] Step 8 — Connect Frontend to Backend

Create:
- services/api.ts

Requirements:
- Use axios
- Centralize API requests
- Connect Risk Check screen to /predict endpoint

Handle:
- loading state
- network failure
- timeout
- invalid responses

On successful prediction:
- navigate to Result Screen

Success Criteria:
- App communicates successfully with backend
- Prediction flow works end-to-end

---

# [x] Step 9 — Build Result & Explainability Screen

Create a dedicated Result screen.

Display:
- Risk category
- Confidence percentage
- Short explanation
- Simple contributing factors

Risk States:
- Low Risk → green
- Moderate Risk → yellow/orange
- High Risk → red

Explainability:
Use lightweight explainability only.

Display simple insights like:
- “High cholesterol increased estimated risk”
- “Low physical activity may contribute to cardiovascular risk”

Avoid:
- overly technical SHAP visualizations
- complex medical analytics
- confusing graphs

Important:
Keep explanations human-readable and academically safe.

Success Criteria:
- Results are visually clear
- Users understand prediction meaning easily

---

# [ ] Step 10 — Deploy Backend and Finalize Mobile App

Backend Deployment:
- Deploy FastAPI backend on Render
- Configure:
  - requirements.txt
  - start command
  - environment settings

Frontend Finalization:
- Update mobile app with live backend URL
- Test on physical phone
- Verify:
  - navigation
  - prediction flow
  - result rendering
  - loading states
  - error handling

Optional:
- Build APK using Expo EAS

Final Success Criteria:
- Mobile app works end-to-end
- Backend deployed successfully
- App is presentation-ready
- Stable enough for final year defense

---

# ✅ Final Application Flow

User opens app
→ Reads project overview
→ Navigates to Risk Check
→ Inputs cardiovascular information
→ Taps “Check My Risk”
→ Mobile app calls ML backend
→ Backend predicts cardiovascular risk
→ Result screen displays:
   - risk level
   - confidence
   - simple explanation
