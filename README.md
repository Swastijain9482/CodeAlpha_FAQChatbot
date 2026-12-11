# FAQ Chatbot

A beginner-friendly FAQ chatbot built with **Python**, **Streamlit**, and **scikit-learn**.

## Features
- Stores frequently asked questions and answers.
- Accepts questions through a chat interface.
- Uses TF-IDF to convert text into numerical vectors.
- Uses cosine similarity to find the closest matching FAQ.
- Displays the matching answer or a fallback message.

## Requirements
- Python 3.10 or newer

## Installation and Run
Open a terminal in this project folder and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will show a local address to open in your browser.

## How it works
1. FAQ questions and answers are stored in the `faqs` list.
2. `TfidfVectorizer` converts the FAQ questions into numerical vectors.
3. The user's question is converted into a vector.
4. `cosine_similarity` compares it with the stored questions.
5. The chatbot displays the answer for the closest match if the similarity is high enough.

## Customize
Add more question-answer pairs to the `faqs` list in `app.py`.

## Limitation
This is a similarity-based FAQ chatbot, not a generative AI chatbot. It answers using the FAQ knowledge base included in the code.
