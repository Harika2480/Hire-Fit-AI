from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF ante enti?
# TF = Term Frequency — oka word resume lo enni sarlu vastuindho
# IDF = Inverse Document Frequency — aa word anni resumes lo untundha lekundha
# Rendu kalipite — important words ki high score, common words ki low score

sample_resumes = [
    "python machine learning tensorflow deep learning statistics",
    "html css javascript react responsive design frontend",
    "docker kubernetes linux aws ci/cd devops pipeline",
]

tfidf = TfidfVectorizer(
    max_features=8000,    # top 8000 words matrame teesukuntam
    ngram_range=(1, 3),   # single words + 2word + 3word combinations
    stop_words="english", # 'the', 'is', 'and' lanti words remove
    sublinear_tf=True,    # log scaling — chala sarlu vastinadhi words ki too much weight ivvadam
    min_df=1              # minimum 1 resume lo undali
)

X = tfidf.fit_transform(sample_resumes)
print(f"Shape: {X.shape}")
print(f"Sample features: {tfidf.get_feature_names_out()[:20]}")