# ============================================================
#   RESUME SCREENING & CANDIDATE RANKING SYSTEM
#   ML-based system using NLP | Future Interns Task 3
#   Fixed for Python 3.14 — no spaCy required
# ============================================================

import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# STEP 1 — Download NLTK data
# ============================================================
print("=" * 60)
print("STEP 1: Setting up NLTK...")
print("=" * 60)

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

stop_words = set(stopwords.words('english'))
print("NLTK setup complete.")


# ============================================================
# STEP 2 — Load Dataset
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Loading Dataset...")
print("=" * 60)

csv_path = os.path.join('data', 'Resume.csv')

if not os.path.exists(csv_path):
    print("ERROR: Resume.csv not found in data/ folder!")
    print("Download from: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset")
    exit()

df = pd.read_csv(csv_path)

print(f"Dataset loaded successfully!")
print(f"Total rows     : {df.shape[0]}")
print(f"Total columns  : {df.shape[1]}")
print(f"Columns        : {df.columns.tolist()}")
print(f"\nAvailable Job Categories:")
print(df['Category'].value_counts().to_string())


# ============================================================
# STEP 3 — Text Cleaning Function
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Cleaning Resume Text...")
print("=" * 60)

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)

df['cleaned_resume'] = df['Resume_str'].apply(clean_text)

print("Text cleaning done for all resumes.")
print(f"\nSample cleaned resume (first 300 chars):")
print(df['cleaned_resume'][0][:300])


# ============================================================
# STEP 4 — Define Job Description
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Defining Job Description...")
print("=" * 60)

job_description = """
We are looking for a Data Scientist with strong experience in Python,
machine learning, deep learning, TensorFlow, Keras, pandas, NumPy,
data visualization, SQL, NLP, and statistical analysis.
Experience with Scikit-learn, model deployment, and working with
large datasets is required. Strong communication and problem solving skills.
"""

cleaned_jd = clean_text(job_description)

print("Job description defined and cleaned.")
print(f"\nCleaned JD preview:")
print(cleaned_jd[:300])


# ============================================================
# STEP 5 — Skill Extraction
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Extracting Skills from JD...")
print("=" * 60)

SKILL_LIST = [
    'python', 'java', 'sql', 'machine learning', 'deep learning',
    'tensorflow', 'keras', 'pytorch', 'nlp', 'pandas', 'numpy',
    'scikit-learn', 'data visualization', 'matplotlib', 'seaborn',
    'statistics', 'spark', 'hadoop', 'excel', 'tableau',
    'power bi', 'communication', 'problem solving', 'git', 'github',
    'docker', 'aws', 'azure', 'flask', 'django', 'html', 'css',
    'javascript', 'data analysis', 'model deployment', 'opencv',
    'computer vision', 'time series', 'neural networks', 'mysql',
    'postgresql', 'mongodb', 'linux', 'scala'
]

def extract_skills(text):
    text = text.lower()
    found_skills = set()
    for skill in SKILL_LIST:
        if skill in text:
            found_skills.add(skill)
    return found_skills

jd_skills = extract_skills(job_description)

print(f"Skills found in Job Description ({len(jd_skills)} total):")
print(sorted(jd_skills))


# ============================================================
# STEP 6 — Filter Resumes by Category
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Filtering Resumes by Category...")
print("=" * 60)

target_category = "Data Science"

filtered_df = df[
    df['Category'].str.strip().str.lower() == target_category.lower()
].copy().reset_index(drop=True)

print(f"Target category : {target_category}")
print(f"Resumes found   : {len(filtered_df)}")

if len(filtered_df) == 0:
    print("\nWARNING: Category not found. Using ALL resumes instead.")
    filtered_df = df.copy().reset_index(drop=True)
    print(f"Total resumes loaded: {len(filtered_df)}")


# ============================================================
# STEP 7 — Score Resumes (TF-IDF + Cosine Similarity)
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Scoring Resumes with TF-IDF...")
print("=" * 60)

def score_resumes(job_desc_clean, resume_list):
    all_docs = [job_desc_clean] + resume_list
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_docs)
    scores = cosine_similarity(
        tfidf_matrix[0:1], tfidf_matrix[1:]
    ).flatten()
    return scores

resume_texts = filtered_df['cleaned_resume'].tolist()
scores = score_resumes(cleaned_jd, resume_texts)

print("Scoring complete.")
print(f"Sample scores (first 5): {scores[:5].round(4)}")


# ============================================================
# STEP 8 — Rank Candidates + Skill Gap Analysis
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Ranking Candidates & Analysing Skill Gaps...")
print("=" * 60)

results = []

for i in range(len(filtered_df)):
    resume_skills = extract_skills(filtered_df['Resume_str'][i])
    matched = jd_skills & resume_skills
    missing = jd_skills - resume_skills

    results.append({
        'Candidate'     : f'Candidate_{i+1}',
        'Score (%)'     : round(scores[i] * 100, 2),
        'Matched Skills': ', '.join(sorted(matched)) if matched else 'None',
        'Missing Skills': ', '.join(sorted(missing)) if missing else 'None',
        'Matched Count' : len(matched),
        'Missing Count' : len(missing)
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    'Score (%)', ascending=False
).reset_index(drop=True)
results_df.index += 1

print("Ranking complete!")
print(f"\nTop 10 Candidates:\n")
print(
    results_df[
        ['Candidate', 'Score (%)', 'Matched Count', 'Missing Count']
    ].head(10).to_string()
)


# ============================================================
# STEP 9 — Detailed Results for Top 5
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Detailed Results — Top 5 Candidates")
print("=" * 60)

for i in range(min(5, len(results_df))):
    row = results_df.iloc[i]
    print(f"\n  Rank {i+1}: {row['Candidate']}")
    print(f"  Score          : {row['Score (%)']}%")
    print(f"  Matched Skills : {row['Matched Skills']}")
    print(f"  Missing Skills : {row['Missing Skills']}")
    print(f"  Matched Count  : {row['Matched Count']}")
    print(f"  Missing Count  : {row['Missing Count']}")
    print("  " + "-" * 55)


# ============================================================
# STEP 10 — Save Results to CSV
# ============================================================
print("\n" + "=" * 60)
print("STEP 10: Saving Results...")
print("=" * 60)

results_df.to_csv('screening_results.csv', index=True)
print("Saved: screening_results.csv")
print(f"Total candidates screened: {len(results_df)}")


# ============================================================
# STEP 11 — Bar Chart: Top 10 Candidates
# ============================================================
print("\n" + "=" * 60)
print("STEP 11: Generating Charts...")
print("=" * 60)

top10 = results_df.head(10)

plt.figure(figsize=(12, 7))
colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(top10))]
bars = plt.barh(top10['Candidate'], top10['Score (%)'], color=colors)
plt.xlabel('Match Score (%)', fontsize=13)
plt.title(
    f'Top 10 Candidates — {target_category} Role',
    fontsize=15,
    fontweight='bold'
)
plt.gca().invert_yaxis()

for bar, score in zip(bars, top10['Score (%)']):
    plt.text(
        bar.get_width() + 0.2,
        bar.get_y() + bar.get_height() / 2,
        f'{score}%',
        va='center',
        fontsize=10
    )

plt.tight_layout()
plt.savefig('top_candidates.png', dpi=150)
plt.show()
print("Saved: top_candidates.png")


# ============================================================
# STEP 12 — Skill Gap Chart
# ============================================================
top5 = results_df.head(5)
x = np.arange(len(top5))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))
ax.bar(x - width/2, top5['Matched Count'], width,
       label='Matched Skills', color='#2ecc71')
ax.bar(x + width/2, top5['Missing Count'], width,
       label='Missing Skills', color='#e74c3c')

ax.set_xlabel('Candidate')
ax.set_ylabel('Number of Skills')
ax.set_title('Skill Match vs Skill Gap — Top 5 Candidates')
ax.set_xticks(x)
ax.set_xticklabels(top5['Candidate'], rotation=15)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('skill_gap_chart.png', dpi=150)
plt.show()
print("Saved: skill_gap_chart.png")


# ============================================================
# ALL DONE
# ============================================================
print("\n" + "=" * 60)
print("ALL STEPS COMPLETE!")
print("=" * 60)
print("Output files generated:")
print("  screening_results.csv  — full ranked candidate list")
print("  top_candidates.png     — bar chart of top 10")
print("  skill_gap_chart.png    — skill match vs gap chart")
print("=" * 60)