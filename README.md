<div align="center">

# 🚗 Lemon Car Classification — From-Scratch ML & Metrics
### *Klassifikatsiya muammosi: Noldan yozilgan modellar, ROC-AUC, Gini va Target Encoding*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=00F5D4)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

---

## 📌 Overview · Loyiha haqida

**🇬🇧 English:**  
A supervised classification solution for the **Don't Get Kicked!** (*"lemon" / bad-buy car detection*) problem. Alongside `scikit-learn` baselines, this notebook implements classifiers and evaluation metrics **from scratch** in NumPy, pairs them with leak-free **Target Encoding**, and explains why **Recall / $F_2$-score** and **Gini** align with business risk when missing defective auction vehicles is costly.

**🇺🇿 O'zbekcha:**  
*Don't Get Kicked!* muammosi asosida nosoz ("lemon") avtomobillarni aniqlash klassifikatsiya loyihasi. `scikit-learn` modellaridan tashqari **noldan NumPy'da** klassifikatorlar va baholash metrikalari yozilgan hamda ma'lumot sizib chiqishini (data leakage) oldini oluvchi Target Encoding qo'llanilgan.

---

## ⚙️ Implemented Components · Amalga oshirilgan qismlar

| Component | Details |
| :--- | :--- |
| **From-Scratch Classifiers** | `CustomLogisticRegression` (gradient descent + clipped sigmoid), `CustomGaussianNB`, `CustomKNN` |
| **From-Scratch Metrics** | `custom_roc_auc` (Wilcoxon–Mann–Whitney rank-sum AUC), `custom_gini`, `custom_precision`, `custom_recall`, `custom_f1`, `custom_auc_pr` |
| **Feature Engineering & Encoding** | Domain feature extraction (`add_engineered_features`) + leak-free Target Encoding for high-cardinality categories |
| **Model Comparison & Tuning** | Benchmarking custom models vs. `LogisticRegression (class_weight='balanced')`, `GaussianNB`, and `KNeighborsClassifier`, plus regularization (`C`) tuning |

---

## 📂 Structure & Usage

```text
ml-lemon-car-classification/
├── notebooks/
│   └── lemon_car_classification.ipynb
├── data/                # Place training.csv / train.csv here (fallback synthetic mode included)
├── requirements.txt
├── .gitignore
└── LICENSE
```

```bash
pip install -r requirements.txt
jupyter notebook notebooks/lemon_car_classification.ipynb
```

---

<p align="center">
  Author: <b>Abdumannonov Amirxon</b> (<a href="https://github.com/Amirxonx7">@Amirxonx7</a> · Telegram: <a href="https://t.me/robettal">@robettal</a>)
</p>
