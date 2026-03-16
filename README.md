# Resume Screening & Candidate Ranking System

## Overview
An ML-powered resume screening system that automatically scores and ranks
candidates based on their match with a given job description using NLP.

---

## Output Preview

### Top 10 Candidates — Data Science Role
![Top 10 Candidates](top_candidates.png)

### Skill Match vs Skill Gap
![Skill Gap Chart](skill_gap_chart.png)

---

## Features
- Text cleaning and preprocessing using NLTK
- Skill extraction using keyword matching
- TF-IDF vectorization and Cosine Similarity scoring
- Candidate ranking by match score
- Skill gap identification per candidate
- Bar chart visualization of results

---

## Dataset
Kaggle Resume Dataset:
https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset

---

## Tech Stack
- Python 3.14
- pandas, NumPy
- scikit-learn (TF-IDF, Cosine Similarity)
- NLTK (text preprocessing)
- matplotlib (visualization)

---

## Project Structure
```
FUTURE_ML_03/
├── data/
│   └── Resume.csv
├── resume_screening.py
├── screening_results.csv
├── top_candidates.png
├── skill_gap_chart.png
├── requirements.txt
└── README.md
```

---

## How to Run

**Step 1 — Install dependencies:**
```bash
pip install -r requirements.txt
```

**Step 2 — Run the program:**
```bash
python resume_screening.py
```

---

## Output Files Generated
| File | Description |
|------|-------------|
| `screening_results.csv` | Full ranked candidate list with skill gaps |
| `top_candidates.png` | Bar chart of top 10 matched candidates |
| `skill_gap_chart.png` | Matched vs missing skills for top 5 |

---

## How It Works
1. Loads resume dataset from Kaggle
2. Cleans and preprocesses all resume text
3. Defines a job description for a target role
4. Extracts required skills from the job description
5. Scores each resume using TF-IDF and Cosine Similarity
6. Ranks candidates from highest to lowest match
7. Shows matched and missing skills per candidate

---

## Results
- **Top Candidate:** Candidate_1340 with **23.67% match score**
- Total candidates screened: 100+ Data Science resumes
- Skills like Python, Machine Learning, NLP, TensorFlow were matched

---

*Built as part of Future Interns — Machine Learning Internship Task 3*