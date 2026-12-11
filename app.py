import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")
st.title("💬 CodeAlpha Internship FAQ Chatbot")
st.write("Ask a question about the internship. The chatbot finds the closest FAQ.")

# FAQ knowledge base: add more question-answer pairs here.
faqs = [
    (
        "What is CodeAlpha?",
        "CodeAlpha is the organization named in this internship task sheet. "
        "Check its official website and messages for current program details."
    ),
    (
        "How many tasks do I need to complete?",
        "According to the task sheet, complete any 2 or 3 tasks from the listed "
        "tasks. At least two tasks are required for internship completion."
    ),
    (
        "What are the available tasks?",
        "The listed tasks are Language Translation Tool, Chatbot for FAQs, "
        "Music Generation with AI, and Object Detection and Tracking."
    ),
    (
        "Where should I upload my source code?",
        "Upload your complete source code to GitHub in a repository named "
        "CodeAlpha_ProjectName."
    ),
    (
        "What should I post on LinkedIn?",
        "Share your internship status on LinkedIn and tag @CodeAlpha. "
        "The instructions also ask you to post a video explanation of your "
        "project with the GitHub repository link."
    ),
    (
        "Do I need to make a video?",
        "Yes. The instructions ask you to post a video explanation of your "
        "project on LinkedIn with the GitHub repository link."
    ),
    (
        "Where do I submit my completed task?",
        "Submit your completed task using the Submission Form shared in your "
        "respective WhatsApp group."
    ),
    (
        "How do I get the certificate?",
        "The task sheet says you must complete at least two tasks and submit "
        "them as instructed. Completing only one task is considered incomplete."
    ),
    (
        "What is NLP?",
        "NLP stands for Natural Language Processing. It helps computers "
        "process and understand human language."
    ),
    (
        "What is TF-IDF?",
        "TF-IDF is a method that gives importance to words based on how often "
        "they appear in a document and how rare they are across documents."
    ),
    (
        "What if the chatbot does not understand my question?",
        "Try asking in a different or simpler way, using words related to "
        "the internship tasks."
    ),
]

questions = [question for question, answer in faqs]
answers = [answer for question, answer in faqs]

# Convert the stored FAQ questions into numerical text vectors.
vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
faq_vectors = vectorizer.fit_transform(questions)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Type your question here...")

if user_question:
    st.session_state.messages.append(
        {"role": "user", "content": user_question}
    )
    with st.chat_message("user"):
        st.write(user_question)

    question_vector = vectorizer.transform([user_question])
    scores = cosine_similarity(question_vector, faq_vectors)[0]
    best_index = scores.argmax()
    best_score = scores[best_index]

    if best_score >= 0.15:
        reply = answers[best_index]
        reply += f"\n\n_Matched FAQ: {questions[best_index]}_"
    else:
        reply = (
            "Sorry, I could not find a close FAQ match. "
            "Try asking with simpler words or check the internship instructions."
        )

    st.session_state.messages.append(
        {"role": "assistant", "content": reply}
    )
    with st.chat_message("assistant"):
        st.write(reply)

if st.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()
