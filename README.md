# Airbnb Price Predictor

A Streamlit web application that predicts the price of an Airbnb listing based on its features. This project demonstrates a complete end-to-end machine learning pipeline, from data analysis to model deployment.

## ✨ Features

- **Interactive Price Prediction:** Predict the price of a listing by adjusting key features like number of guests, bedrooms, and room type.
- **Multivariable Linear Regression Model:** Uses a trained model to make accurate predictions.
- **Model Performance Visualization:** Displays a scatter plot of predicted vs. actual prices to showcase the model's performance on unseen data.
- **Intuitive User Interface:** A clean and easy-to-use interface built with Streamlit.

## 🛠️ Technologies Used

- **Python**: The core language for the project.
- **Streamlit**: For creating the interactive web application.
- **Pandas**: For data manipulation and handling.
- **Scikit-learn**: For building and training the machine learning model (Linear Regression, OneHotEncoder, ColumnTransformer).
- **Joblib**: For saving and loading the trained model pipeline.
- **Matplotlib & Seaborn**: For creating the data visualizations.

## 🚀 Setup and Installation

To run this application locally, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/ismailrzw/Airbnb-Predictor.git](https://github.com/ismailrzw/Airbnb-Predictor.git)
    cd Airbnb-Predictor
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

## 🗺️ How to Use the App

1.  Use the sliders and select boxes in the sidebar to configure the details of your hypothetical Airbnb listing.
2.  Click the **"Predict Price"** button to see the estimated price per night.
3.  View the static plot below to see how the model's predictions compare to actual prices.

## 📈 Screenshots

_You can add a screenshot or a GIF of your app here to give users a visual preview._

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## 📝 License

This project is licensed under the MIT License.