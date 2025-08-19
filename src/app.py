import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer


url = "https://raw.githubusercontent.com/4GeeksAcademy/naive-bayes-project-tutorial/main/playstore_reviews.csv"
df = pd.read_csv(url)
print(df.head())

df = df.drop(columns=['package_name'])
df['review'] = df['review'].str.strip().str.lower()
print(df.head())


X = df['review']
y = df['polarity']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Dimensiones de X_train: {X_train.shape}")
print(f"Dimensiones de X_test: {X_test.shape}")


vec_model = CountVectorizer(stop_words='english')
X_train_vect = vec_model.fit_transform(X_train).toarray()
X_test_vect = vec_model.transform(X_test).toarray()
print(f"Dimensiones de X_train_vect: {X_train_vect.shape}")
print(f"Dimensiones de X_test_vect: {X_test_vect.shape}")


nb_model = MultinomialNB()
nb_model.fit(X_train_vect, y_train)
y_pred = nb_model.predict(X_test_vect)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy Naive Bayes: {accuracy:.4f}")
print("Reporte de clasificación:\n", classification_report(y_test, y_pred))


rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_vect, y_train)
y_pred_rf = rf_model.predict(X_test_vect)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"Accuracy Random Forest: {accuracy_rf:.4f}")
print("Reporte de clasificación:\n", classification_report(y_test, y_pred_rf))


joblib.dump(nb_model, 'models/naive_bayes_model.pkl')
print("Modelo Naive Bayes guardado en: models/naive_bayes_model.pkl")


tfidf_vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train).toarray()
X_test_tfidf = tfidf_vectorizer.transform(X_test).toarray()
nb_model_tfidf = MultinomialNB()
nb_model_tfidf.fit(X_train_tfidf, y_train)
y_pred_tfidf = nb_model_tfidf.predict(X_test_tfidf)
accuracy_tfidf = accuracy_score(y_test, y_pred_tfidf)
print(f"Accuracy Naive Bayes con TF-IDF: {accuracy_tfidf:.4f}")
print("Reporte de clasificación:\n", classification_report(y_test, y_pred_tfidf))
