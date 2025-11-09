# 🍲 Food-Mood Journaling App 🧠

A Gradio web app for food-mood journaling, built in Google Colab. It integrates a pre-trained emotion classifier with heuristic mapping to predict one of seven user-defined moods. Features persistent mood history, AI re-evaluation for neutral predictions, and intelligent food swap recommendations.

## ✨ Features

*   **7-Mood Prediction (Reasons-Based):** Predicts one of seven moods (Happy, Sad, Stressed, Neutral, Motivated, Guilty, Indifferent) based on user-provided reasons for eating comfort food. This uses a pre-trained emotion classifier (`j-hartmann/emotion-english-distilroberta-base`) combined with custom heuristic mapping.
*   **Persistent Mood History:** Logs the last 7 mood entries, saving them to `food_mood_history.csv` for continuity across sessions.
*   **Visual Mood Trends:** Displays a pie chart illustrating the distribution of predicted moods over the last 7 entries, with emoji labels.
*   **AI Insights for Neutral Predictions:** If the rule-based model predicts a 'neutral' mood, OpenAI's GPT model re-evaluates the input and provides a more nuanced mood suggestion and explanation.
*   **AI Mood History Summary:** OpenAI summarizes patterns and trends from the last 7 mood entries.
*   **AI Journaling (General Entry):** A separate tab for general journaling, where OpenAI analyzes the text to predict mood and offers personalized food swap recommendations based on that mood.
*   **Emoji Integration:** Predicted moods are displayed with corresponding emojis for quick visual understanding.

## 🚀 Setup and Local Run Instructions

To run this application locally:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/dsweiming/Food-Mood-Journaling-Colab.git
    cd Food-Mood-Journaling-Colab
    ```
2.  **Install dependencies:**
