import gradio as gr
import numpy as np
import spaces  # <-- Import spaces package
from sklearn.linear_model import LinearRegression

# 1. Train a simple Linear Regression model on-the-fly
X_train = np.array([[1.0], [2.5], [4.0], [6.0], [8.5], [10.0]])
y_train = np.array([0.5, 1.2, 2.0, 3.1, 4.2, 5.0])

model = LinearRegression()
model.fit(X_train, y_train)


# 2. Add the @spaces.GPU decorator to satisfy the Hugging Face hardware check
@spaces.GPU
def calculate_grant(income):
  predicted_grant = model.predict([[income]])[0]
  return f"₹ {max(0, predicted_grant):.2f} Lakhs"


# 3. Build the Web UI using Gradio
demo = gr.Interface(
    fn=calculate_grant,
    inputs=gr.Number(
        label="Enter Citizen Annual Income (in Lakhs ₹)", value=3.0
    ),
    outputs=gr.Textbox(
        label="AI Predicted Welfare Grant Eligibility", lines=1
    ),
    title="🏛️ NIC e-Governance: Linear Regression AI Demo",
    description="Enter an income value below to see how a trained Linear Regression model instantly calculates citizen welfare benefits.",
)

if __name__ == "__main__":
  demo.launch()