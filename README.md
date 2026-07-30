# 🎬 Movie Recommendation System

An AI-powered **Content-Based Movie Recommendation System** that recommends similar movies based on genres, keywords, cast, crew, and movie descriptions. The application leverages Natural Language Processing (NLP) techniques and provides recommendations through an interactive Streamlit interface.

---

## 📌 Features

- Content-based movie recommendation engine
- Interactive Streamlit web application
- TF-IDF vectorization for feature extraction
- Cosine similarity-based recommendation algorithm
- Movie poster and details integration using TMDB API
- Fast and user-friendly interface

---

## 🛠️ Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity
- Pickle
- TMDB API

---

## 📂 Project Structure

```
Movie Recommendation System/
│
├── app.py
├── main.py
├── movies.ipynb
├── movies_metadata.csv
├── df.pkl
├── indices.pkl
├── tfidf.pkl
├── tfidf_matrix.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/ayushsangal1707/movie-recommendation-system.git
cd movie-recommendation-system
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Create a `.env` file

```env
TMDB_API_KEY=YOUR_API_KEY
```

### Run the application

```bash
streamlit run app.py
```

---

## 🧠 How It Works

1. Movie metadata is preprocessed using NLP techniques.
2. TF-IDF vectorization transforms movie descriptions into numerical feature vectors.
3. Cosine similarity identifies movies with similar content.
4. The application recommends the most relevant movies based on the selected title.
5. Movie posters and additional information are fetched using the TMDB API.

---

## 📊 Dataset

This project utilizes the **TMDB Movies Metadata Dataset** for building the recommendation engine.

---

## 👨‍💻 Author

**Ayush Sangal**

- GitHub: https://github.com/ayushsangal1707
- LinkedIn: https://www.linkedin.com/in/ayush-sangal-218b9a214/

---

## ⭐ If you found this project useful, consider giving it a star!