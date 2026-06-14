import streamlit as st
import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# LOAD FILES
courses = pickle.load(open("courses.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))  # vectorizer
tfidf_matrix = pickle.load(open("tfidf_matrix.pkl", "rb"))  # matrix

# TITLE
st.title("🎓 Course Recommendation System")

# INPUTS
skill1 = st.text_input("Enter Skill 1")
skill2 = st.text_input("Enter Skill 2")
role = st.text_input("Enter Target Role")

def recommend(skill1, skill2, role):

    user_input = skill1 + " " + skill2 + " " + role

    user_vector = tfidf.transform([user_input])

    similarity = cosine_similarity(user_vector, tfidf_matrix).flatten()

    temp_courses = courses.copy()
    temp_courses["similarity"] = similarity

    result = temp_courses.sort_values(by="similarity", ascending=False)

    return result[["title", "platform", "level", "rating", "similarity"]].head(10)

if st.button("Get Recommendations"):

    if skill1.strip() or skill2.strip() or role.strip():
        results = recommend(skill1, skill2, role)
        st.write("### Top Recommended Courses")
        st.dataframe(results)
    else:
        st.warning("Please enter at least one input")