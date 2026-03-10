Telco Customer Churn: Predictive Modeling & BI Dashboard
This project provides an end-to-end solution for analyzing and predicting customer attrition in the telecommunications industry. By combining Machine Learning with Business Intelligence, we identify at-risk customers and provide actionable insights to improve retention rates.

Project Overview
Predictive Model: A Logistic Regression model trained to predict churn probability based on customer demographics and service usage.

Web Application: A real-time deployment using Streamlit, allowing users to input customer data and get instant churn predictions.

BI Dashboard: A professional, one-page Power BI report that visualizes key churn drivers and financial impacts for stakeholders.

Repository Structure
Customer_chrun.ipynb: Jupyter notebook containing Data Cleaning, EDA, and Model Training.

tele_customer_model.joblib: The serialized pre-trained machine learning model.

telecustomerapp.py: Streamlit application code for web deployment.

Telecom customer churn.pbix: Power BI file featuring complex DAX measures and interactive visualizations.

Telco_Customer_Churn.csv: The raw dataset used for training and analysis.

Technical Stack
Language: Python 3.x
Libraries: Pandas, Scikit-learn, Matplotlib, Seaborn, Joblib
Web Framework: Streamlit
Visualization: Power BI (DAX, AI Visuals)
Key Insights from Dashboard
Primary Drivers: Customers on Month-to-Month contracts and Fiber Optic services show the highest churn propensity.
Retention Curve: Most churn occurs within the first 6 months of the customer lifecycle.
Financial Impact: Identified a significant portion of monthly revenue currently at risk due to high-charge segments.