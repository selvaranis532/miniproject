
import shap

from risk_prediction import risk_model, X_te

# Create SHAP explainer
explainer = shap.TreeExplainer(risk_model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_te)

# Display feature importance
shap.summary_plot(
    shap_values,
    X_te,
    show=True
)
