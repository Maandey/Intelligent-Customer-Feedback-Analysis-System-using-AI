# generate_synthetic_feedback.py
from faker import Faker
import random
import pandas as pd

fake = Faker()
n = 2000
sentiments = ['Positive', 'Negative', 'Neutral']
templates = {
    'Positive': ["Great service!", "Loved the product, will buy again.", "Very satisfied with support."],
    'Negative': ["Terrible experience, product broke.", "Support didn't help at all.", "I want a refund."],
    'Neutral': ["Okay experience.", "It was fine.", "No comment."]
}

rows = []
for i in range(n):
    s = random.choices(sentiments, weights=[0.4,0.3,0.3])[0]
    text = random.choice(templates[s]) + " " + fake.sentence(nb_words=10)
    date = fake.date_between(start_date='-90d', end_date='today')
    source = random.choice(['email','chat','twitter','facebook'])
    rows.append({'feedback_id': i+1, 'text': text, 'date': str(date), 'source': source, 'label': s})

df = pd.DataFrame(rows)
df.to_csv('data/raw/synthetic_feedback.csv', index=False)