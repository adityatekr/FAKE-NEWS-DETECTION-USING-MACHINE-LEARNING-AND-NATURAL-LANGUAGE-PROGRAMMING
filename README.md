# 📰 Fake News Detection Using Machine Learning

## 📌 Project Overview

Fake News Detection is a machine learning-based project designed to identify whether a given news article is **Real or Fake**.

The project uses Natural Language Processing (NLP) and machine learning techniques to analyze news headlines and article content, identify patterns in textual data, and classify news into appropriate categories.

The main objective is to help users identify potentially misleading information and promote awareness about misinformation.

## 🎯 Objectives

- Develop an automated fake news detection system.
- Apply Natural Language Processing (NLP) techniques to news data.
- Train machine learning models to classify fake and real news.
- Compare model performance using evaluation metrics.
- Provide a simple web interface for users to check news authenticity.

## 🚀 Features

- Fake and Real News Classification.
- News headline and article text input.
- Text preprocessing and cleaning.
- TF-IDF feature extraction.
- Machine Learning-based prediction.
- Model performance evaluation.
- Flask-based web application.
- User-friendly interface.
- Explainable AI integration, where supported by the model.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Machine Learning | News classification |
| NLP | Text processing |
| Scikit-learn | Model training and evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification |
| Linear SVM | Classification |
| Flask | Backend web framework |
| HTML & CSS | Frontend development |
| JavaScript | User interface functionality |
| Pandas & NumPy | Data processing |

## 📂 Project Structure

```text
FakeNewsDetection/
│
├── app.py
├── predict.py
├── predict_distilbert.py
├── preprocess.py
│
├── Fake(2).csv
├── True.csv
│
├── fake_news_model.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── requirements.txt
│
└── README.md
```

*Note: The structure is a suggested layout. Keep only the files and folders that actually exist in your repository.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to Project Directory

```bash
cd FakeNewsDetection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## 🔬 Machine Learning Methodology

The project follows these major steps:

1. **Dataset Collection:** Collect real and fake news datasets.
2. **Data Preprocessing:** Remove unnecessary characters, punctuation, and unwanted text.
3. **Feature Extraction:** Convert textual information into numerical features using TF-IDF.
4. **Model Training:** Train machine learning classifiers.
5. **Model Evaluation:** Evaluate models using accuracy, precision, recall, and F1-score.
6. **Prediction:** Classify user-provided news as Real or Fake.

## 📊 Model Evaluation

The machine learning models can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Models considered for comparison:

- Logistic Regression
- Linear Support Vector Machine (SVM)
- DistilBERT (if included in the final implementation)

Actual performance scores should be added after running the experiments.

## 💻 Application Workflow

1. User opens the web application.
2. User enters a news headline and article content.
3. The application processes the submitted text.
4. The trained model analyzes the text.
5. The system displays the prediction result as Real or Fake.

## 🔮 Future Enhancements

- Improve prediction accuracy using advanced NLP models.
- Integrate explainable AI techniques.
- Support multiple languages.
- Add real-time news verification.
- Improve the user interface and user experience.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

**Aditya Raj Tekriwal**

B.Tech – Computer Science  
Ramaiah University of Applied Sciences

LinkedIn: https://www.linkedin.com/in/aditya-tekriwal-141120294/

## ⭐ Support

If you find this project useful, consider giving the repository a star ⭐ on GitHub.

---

**Disclaimer:** This project is developed for educational and research purposes. Machine learning predictions are not a guarantee of news authenticity. Users should verify important information through reliable sources.
