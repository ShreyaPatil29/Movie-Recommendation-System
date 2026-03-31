from flask_cors import CORS
from flask import Flask, request, jsonify
import pandas as pd

app = Flask(__name__)
CORS(app)

movies = pd.read_csv('movies.csv')
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Fill empty overview
movies['overview'] = movies['overview'].fillna('')

# Convert text to numbers
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['overview']).toarray()

# Find similarity
similarity = cosine_similarity(vectors)

@app.route('/')
def home():
    return "Backend Running 🚀"

@app.route('/search')
def search():
    name = request.args.get('movie')
    result = movies[movies['title'].str.contains(name, case=False)]
    return jsonify(result.head(5).to_dict(orient='records'))

@app.route('/recommend')
def recommend():
    movie = request.args.get('movie')
    
    if movie not in movies['title'].values:
        return jsonify(["Movie not found"])
    
    index = movies[movies['title'] == movie].index[0]
    
    distances = list(enumerate(similarity[index]))
    movies_list = sorted(distances, reverse=True, key=lambda x: x[1])[1:6]
    
    recommended = []
    for i in movies_list:
        recommended.append(movies.iloc[i[0]].title)
    
    return jsonify(recommended)

@app.route('/genre')
def genre():
    genre_name = request.args.get('genre')

    result = movies[movies['genres'].str.contains(genre_name, case=False, na=False)]
    
    return jsonify(result.head(5)['title'].tolist())

app.run(debug=True)