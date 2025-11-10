# 💓 Cardiac Abnormality Detection Using ML & Deep Learning

## 🚀 Project Overview
This project detects **Cardiac Abnormalities** by classifying medical sensor data into **Normal** or **Abnormal** using multiple Machine Learning and Deep Learning models. The system compares model performance and predicts the patient heart condition with high accuracy.

---

## 🧠 Models Used
| Model | Type |
|-------|------|
| RNN | Deep Learning |
| CNN | Deep Learning |
| SVM | Machine Learning |
| Random Forest | Machine Learning |
| Hist Gradient Boosting Classifier | Machine Learning |

---

## 📊 Dataset Processing
✔ Handles missing values  
✔ Removes unnecessary columns (`no`, `Time`)  
✔ Feature Scaling using StandardScaler  
✔ Label Encoding (`Normal` = 0, `Abnormal` = 1)

---

## 🧪 Model Testing & Accuracy
All models are evaluated on test data, predictions are generated and stored in:

```
test_with_predictions.csv
```

Accuracy is printed for each model during execution.

---

## 📁 Project Structure
```
Cardiac-Abnormality-Detection/
│
├── data/
│   ├── new_test_data.csv
│
├── models/
│   ├── rnn_model.h5
│   ├── cnn_model.h5
│   ├── svm_model.pkl
│   ├── rf_model.pkl
│   ├── HGBC_model.pkl
│
├── all_models_tester.py
├── requirements.txt
├── .gitignore
├── README.md
└── test_with_predictions.csv
```

---

## ⚙️ Installation & Execution

```bash
# Clone the repository
git clone https://github.com/veeru2307/Cardiac-Abnormality-Detection.git

# Navigate into project
cd Cardiac-Abnormality-Detection

# Install dependencies
pip install -r requirements.txt

# Run model testing script
python all_models_tester.py
```

---

## 🛠 Technologies Used
- Python
- TensorFlow / Keras
- Scikit-Learn
- Pandas, NumPy
- Joblib

---

## ✅ Output Includes
✔ Predictions of heart condition  
✔ Accuracy score for each model  
✔ Saved results in CSV file  

---

## 🔮 Real-World Use Case
- Early heart disease detection
- AI assistance for healthcare diagnosis
- Supports multi-model comparison
- Improves medical decision making

---

## 🤝 Connect With Me
👤 **Veeresh Chippalakatti**  
🔗 GitHub: https://github.com/veeru2307  
📧 Email:\ veereshc2307@gmail.com 
💼 LinkedIn: https://www.linkedin.com/in/veeresh-chippalakatti/

---

⭐ If you find this project useful, don't forget to **star the repository**!
