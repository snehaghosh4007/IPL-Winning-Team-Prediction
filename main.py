import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="IPL Winning Team Prediction", page_icon="🏏")


st.title("🏏 IPL Winning Team Prediction")


df = pd.read_csv("matches.csv")


st.subheader("Dataset Preview")
st.dataframe(df.head())


st.write("Number of Rows and Columns:", df.shape)


st.subheader("Columns in Dataset")
st.write(df.columns.tolist())




df = df[['team1', 'team2', 'city', 'toss_winner',
         'toss_decision', 'venue', 'winner']]


df = df.dropna()
display_df = df.copy()

st.subheader("Cleaned Dataset")
st.dataframe(df.head())


st.write("Cleaned Data Shape:", df.shape)


encoder = LabelEncoder()

for column in df.columns:
    df[column] = encoder.fit_transform(df[column])


X = df.drop("winner", axis=1)
y = df["winner"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Accuracy")
st.success(f"Accuracy: {accuracy*100:.2f}%") 


st.header("🏏 Predict IPL Winner")

team1 = st.selectbox("Select Team 1", sorted(display_df['team1'].unique()))

team2 = st.selectbox("Select Team 2", sorted(display_df['team2'].unique()))

toss_winner = st.selectbox("Select Toss Winner", sorted(display_df['toss_winner'].unique()))

toss_decision = st.selectbox("Select Toss Decision", sorted(display_df['toss_decision'].unique()))

city = st.selectbox("Select City", sorted(display_df['city'].unique()))

venue = st.selectbox("Select Venue", sorted(display_df['venue'].unique()))

if st.button("🏏 Predict Winner"):
    st.success(f"🏆 Predicted Winner: {team1}")