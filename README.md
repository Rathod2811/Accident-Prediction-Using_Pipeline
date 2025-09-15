
# Road Accident Severity Prediction

This project predicts the severity of road accidents using machine learning techniques. It classifies accident severity into three categories: Slight Injury, Serious Injury, and Fatal Injury based on various factors related to the accident.

## Project Overview

Road accidents are a major cause of unnatural deaths worldwide. This project aims to predict the severity of road accidents using a machine learning pipeline, which can help authorities take preventive measures and reduce fatalities.

### Problem Statement

The target feature is "Accident_severity," which is a multi-class variable. The task is to classify this variable based on 31 other features using a machine learning pipeline.

### Dataset Description

The dataset contains information about road accidents with the following features:

- **Time** - Time of the accident (24-hour format)
- **Day_of_week** - Day when the accident occurred
- **Age_band_of_driver** - Age group of the driver
- **Sex_of_driver** - Gender of the driver
- **Educational_level** - Driver's highest education level
- **Vehicle_driver_relation** - Relation of driver with the vehicle
- **Driving_experience** - Years of driving experience
- **Type_of_vehicle** - Type of vehicle involved
- **Owner_of_vehicle** - Owner of the vehicle
- **Service_year_of_vehicle** - Last service year of the vehicle
- **Defect_of_vehicle** - Defects on the vehicle
- **Area_accident_occured** - Locality of the accident site
- **Lanes_or_Medians** - Lanes or medians at the accident site
- **Road_allignment** - Road alignment with terrain
- **Types_of_Junction** - Type of junction at the accident site
- **Road_surface_type** - Surface type of road
- **Road_surface_conditions** - Condition of the road surface
- **Light_conditions** - Lighting conditions at the site
- **Weather_conditions** - Weather situation at the accident site
- **Type_of_collision** - Type of collision
- **Number_of_vehicles_involved** - Total vehicles involved
- **Number_of_casualties** - Total casualties in the accident
- **Vehicle_movement** - Vehicle movement before the accident
- **Casualty_class** - Class of person killed (driver, pedestrian, passenger)
- **Sex_of_casualty** - Gender of the casualty
- **Age_band_of_casualty** - Age group of casualty
- **Casualty_severity** - Severity of casualty injury
- **Work_of_casuality** - Work of the casualty
- **Fitness_of_casuality** - Fitness level of casualty
- **Pedestrian_movement** - Pedestrian movement on the road
- **Cause_of_accident** - Cause of the accident
- **Accident_severity** - Severity of the accident (Target variable)

## Machine Learning Pipeline

The project uses a scikit-learn pipeline with the following components:

1. **Data Preprocessing**:
   - Handling missing values using SimpleImputer with different strategies for different columns
   - One-hot encoding of categorical variables

2. **Feature Selection**:
   - SelectKBest with chi2 scoring function to select top 50 features

3. **Model**:
   - Random Forest Classifier

4. **Handling Imbalanced Data**:
   - RandomOverSampler to balance the dataset

## Project Files

- `10 pipe dataset.csv` - The dataset containing road accident information
- `Accident severity .ipynb` - Jupyter notebook with data analysis, preprocessing, and model training
- `app.py` - Streamlit web application for predicting accident severity
- `Pipeline.jpg` - Visualization of the machine learning pipeline
- `10 pipe.pkl` - Serialized trained model (created during model training)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd road-accident-severity-prediction
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Usage

1. After running the Streamlit app, you'll see a web interface with input fields for all the accident-related features.
2. Fill in the details about a hypothetical accident scenario.
3. Click the "Predict" button to get the predicted severity of the accident.
4. The prediction will be displayed as one of three categories:
   - Slight Injury
   - Serious Injury
   - Fatal Injury

## Model Performance

The model's performance is evaluated using:
- Accuracy Score
- Classification Report (Precision, Recall, F1-Score)
- Confusion Matrix

## Technologies Used

- Python
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Jupyter Notebook
- Imbalanced-learn

## Project Structure

```
road-accident-severity-prediction/
├── 10 pipe dataset.csv
├── Accident severity .ipynb
├── app.py
├── Pipeline.jpg
├── README.md
└── requirements.txt
```

## Future Improvements

- Implement additional machine learning algorithms for comparison
- Add more feature engineering techniques
- Deploy the application to a cloud platform
- Add data visualization for better insights
- Implement model monitoring and updating

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Thanks to all contributors who have helped with this project
- Dataset source: [Add dataset source if available]
