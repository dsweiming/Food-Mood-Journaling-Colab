import pandas as pd
from io import StringIO
import gradio as gr
import os
import json
import datetime
import openai
from transformers import pipeline
import string
import matplotlib.pyplot as plt # For charting
import numpy as np # For numerical operations in charting

from google.colab import userdata # For Colab Secrets

# --- Configuration ---
MOOD_HISTORY_FILE = "food_mood_history.csv" # File to store the mood history

# --- 0. Setup OpenAI API Key (for AI Journaling part) ---
# It's best practice to load your API key from an environment variable for security.
# Make sure you've set OPENAI_API_KEY in your environment before running this script.
# If running in Google Colab, use:
# from google.colab import userdata
# os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
openai.api_key = os.getenv("OPENAI_API_KEY")

# --- Global Emotion Classifier (Loaded once at startup) ---
emotion_classifier = None

def load_emotion_classifier():
    """Loads the pre-trained emotion classifier if not already loaded."""
    global emotion_classifier
    if emotion_classifier is None:
        print("Loading pre-trained emotion classifier... This might take a moment.")
        emotion_classifier = pipeline("sentiment-analysis", model="j-hartmann/emotion-english-distilroberta-base")
        print("Model loaded successfully.")
    return emotion_classifier

# --- Persistence Functions ---
def load_mood_history():
    """Loads mood history from a CSV file."""
    if os.path.exists(MOOD_HISTORY_FILE):
        try:
            df = pd.read_csv(MOOD_HISTORY_FILE)
            # Use format='mixed' to let pandas infer the format for each element,
            # handling both 'YYYY-MM-DD' and 'YYYY-MM-DD HH:MM:SS' if present.
            df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=False)
            # Ensure it's sorted by date if not already, and take last 7
            df = df.sort_values(by='Date', ascending=False).head(7)
            # Convert back to list of dicts for in-memory manipulation
            return df.to_dict(orient='records')
        except Exception as e:
            print(f"Error loading mood history from {MOOD_HISTORY_FILE}: {e}")
            # If loading fails, return an empty list to prevent app crash
            return []
    return []

def save_mood_history(history_list):
    """Saves the current mood history list to a CSV file."""
    df = pd.DataFrame(history_list)
    if not df.empty:
        df.to_csv(MOOD_HISTORY_FILE, index=False)
    else:
        # If history is empty, ensure the file is also empty or removed
        if os.path.exists(MOOD_HISTORY_FILE):
            os.remove(MOOD_HISTORY_FILE)

# Global list to store mood history for the last 7 days
# Initialize by loading from file
mood_history = load_mood_history()

# --- Mood Emojis Mapping ---
MOOD_EMOJIS = {
    'happy': '😊',
    'sad': '😔',
    'stressed': '😟',
    'neutral': '😐',
    'motivated': '💪',
    'guilty': '😳',
    'indifferent': '😑'
}

# --- 2. Your Heuristic Mapping to 7 Moods (from your provided code) ---
def map_to_7_moods(emotion_label: str, processed_text: str) -> str:
    """
    Maps a general emotion label and processed text to one of your 7 moods.
    (happy, sad, stressed, neutral, motivated, guilty, indifferent)
    """
    # Define keywords for more nuanced moods
    motivated_keywords = ['goal', 'achieve', 'improve', 'work', 'future', 'better', 'progress', 'drive', 'ambition', 'study', 'healthy', 'coffee', 'energy', 'protein', 'fruit', 'vegetables', 'salad', 'smoothie']
    guilty_keywords = ['guilty', 'regret', 'shouldnt', 'bad', 'cheat', 'indulge', 'overeat', 'unhealthy', 'junk food', 'pizza', 'burger', 'fries', 'fast food', 'chips', 'candy', 'donuts', 'mac and cheese', 'soda', 'ritz']
    indifferent_keywords = ['dont care', 'whatever', 'no preference', 'nothing special', 'just food', 'okay', 'bland', 'plain', 'toast', 'eggs', 'oatmeal']
    sad_food_keywords = ['icecream', 'chocolate', 'cake', 'sweets'] # Common comfort foods when sad
    stressed_food_keywords = ['stress eating', 'binge', 'quick snack', 'comfort food'] # Explicitly for stress

    # Prioritize specific keywords that imply a mood, regardless of primary emotion from classifier
    # Order matters: more specific/stronger indicators first
    if any(keyword in processed_text for keyword in guilty_keywords):
        return 'guilty'
    if any(keyword in processed_text for keyword in stressed_food_keywords):
        return 'stressed'
    if any(keyword in processed_text for keyword in sad_food_keywords):
        return 'sad'
    if any(keyword in processed_text for keyword in motivated_keywords):
        return 'motivated'
    if any(keyword in processed_text for keyword in indifferent_keywords):
        return 'indifferent'

    # Direct mapping from general emotions (if no strong food/reason keywords found)
    if emotion_label == 'joy':
        return 'happy'
    elif emotion_label == 'sadness':
        return 'sad'
    elif emotion_label in ['anger', 'fear']: # Stress often involves anger or fear/anxiety
        return 'stressed'
    elif emotion_label == 'neutral':
        # If primary emotion is neutral, and no strong keywords above,
        # then it's truly neutral.
        return 'neutral'

    # For 'surprise', 'disgust', or other unmapped emotions, default to indifferent
    return 'indifferent'

# --- 3. Your 7-Mood Prediction Function (integrating your model) ---
def predict_user_7_moods_from_reason(comfort_food_reason_raw_text: str) -> str:
    """
    Predicts one of your 7 moods based on the raw comfort food reason text,
    using your pre-trained emotion classifier and heuristic mapping.
    """
    classifier = load_emotion_classifier() # Ensure the classifier is loaded

    # Preprocessing step (similar to how comfort_food_reasons_processed was generated)
    # Convert to lowercase and remove punctuation
    processed_text = comfort_food_reason_raw_text.lower()
    processed_text = processed_text.translate(str.maketrans('', '', string.punctuation))

    # Predict general emotion using the loaded classifier
    if not processed_text.strip(): # Handle empty input
        primary_emotion_label = 'neutral'
    else:
        # The classifier expects a list of strings, even for a single input
        prediction = classifier(processed_text)[0]
        primary_emotion_label = prediction['label']

    # Apply your heuristic mapping
    predicted_mood = map_to_7_moods(primary_emotion_label, processed_text)
    return predicted_mood

# --- NEW: OpenAI Re-evaluation and Summary Function ---
def ai_re_evaluate_and_summarize(neutral_reason_input: str, current_mood_history_list: list) -> str:
    """
    Uses OpenAI to re-evaluate a 'neutral' mood prediction and summarize the mood history.
    """
    if not openai.api_key:
        return "Error: OpenAI API key not found. Please set the OPENAI_API_KEY environment variable."

    ai_output = ""

    # --- Part 1: Re-evaluate the neutral entry ---
    re_evaluation_prompt = f"""The user entered '{neutral_reason_input}' as a reason for eating comfort food, and our rule-based system predicted 'neutral'. Please re-evaluate this input and suggest a more specific mood from [happy, sad, stressed, neutral, motivated, guilty, indifferent]. Also, provide a brief explanation for your choice.
    Format your response as: 'AI Re-evaluation: [Mood] - [Explanation]'"""

    try:
        re_eval_response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": re_evaluation_prompt}],
            max_tokens=150
        )
        re_eval_output = re_eval_response.choices[0].message.content.strip()
        ai_output += f"**AI Re-evaluation for '{neutral_reason_input}':**\n{re_eval_output}\n\n"
    except openai.APIError as e:
        ai_output += f"AI Re-evaluation Error: {e}\n\n"
    except Exception as e:
        ai_output += f"An unexpected error during AI re-evaluation: {e}\n\n"

    # --- Part 2: Summarize the mood history ---
    if not current_mood_history_list:
        ai_output += "**AI Summary of Mood History:**\nNo recent mood entries to summarize."
    else:
        # Remove emojis from history for cleaner summary prompt
        clean_history_list = []
        for entry in current_mood_history_list:
            clean_entry = entry.copy()
            # Extract mood text by splitting off the emoji
            mood_text = clean_entry['Predicted Mood'].split(' ')[0].lower()
            clean_entry['Predicted Mood'] = mood_text
            clean_history_list.append(clean_entry)

        formatted_history = "\n".join([
            f"- Date: {entry['Date']}, Food/Reason: '{entry['Reason for Comfort Food']}', Predicted Mood: {entry['Predicted Mood']}"
            for entry in clean_history_list
        ])
        summary_prompt = f"""Here is a list of recent food and mood entries from a user's journal:\n{formatted_history}\n
        Provide a concise summary of any patterns, trends, or interesting observations from these entries. Focus on the relationship between food and mood. If there are no entries, state that.
        Format your response as: 'AI Summary: [Your summary here]'"""

        try:
            summary_response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": summary_prompt}],
                max_tokens=300
            )
            summary_output = summary_response.choices[0].message.content.strip()
            ai_output += f"**AI Summary of Mood History:**\n{summary_output}"
        except openai.APIError as e:
            ai_output += f"AI Summary Error: {e}"
        except Exception as e:
            ai_output += f"An unexpected error during AI summary: {e}"

    return ai_output

# --- Chart Generation Function ---
# THIS IS THE UPDATED FUNCTION FOR PIE CHART WITH EMOJI LABELS
def generate_mood_chart(history_df: pd.DataFrame):
    """Generates a pie chart of mood frequencies from the last 7 days with emoji labels."""
    if history_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No mood data to display.", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
        ax.axis('off')
        return fig

    # Extract mood text by splitting off the emoji
    # This column now contains strings like 'sad', 'happy', etc.
    history_df['Mood_Text_Clean'] = history_df['Predicted Mood'].apply(lambda x: x.split(' ')[0].lower())

    # Ensure 'Mood_Text_Clean' is treated as categorical for consistent ordering
    all_moods_order = list(MOOD_EMOJIS.keys()) # Use the order from your emoji mapping
    history_df['Mood_Text_Clean'] = pd.Categorical(history_df['Mood_Text_Clean'], categories=all_moods_order, ordered=True)

    mood_counts = history_df['Mood_Text_Clean'].value_counts().sort_index()

    # Filter out moods with 0 count for the pie chart
    mood_counts = mood_counts[mood_counts > 0]

    if mood_counts.empty: # Handle case where all counts are zero after filtering
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No mood data to display.", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
        ax.axis('off')
        return fig

    # Create labels for the pie chart including emoji
    pie_labels = [f"{mood.capitalize()} {MOOD_EMOJIS.get(mood, '')}" for mood in mood_counts.index]

    fig, ax = plt.subplots(figsize=(10, 8)) # Adjust figure size for pie chart
    ax.pie(mood_counts, labels=pie_labels, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
    ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

    ax.set_title('Mood Distribution Over Last 7 Entries', fontsize=14)
    plt.tight_layout() # Adjust layout to prevent labels from overlapping
    return fig

# --- 4. OpenAI AI Journaling Function (MODIFIED for Food Swap Recommendations) ---
def analyze_journal_entry_openai(journal_entry: str) -> tuple[str, str]: # Returns two strings now
    """
    Analyzes a general journal entry using OpenAI's GPT model to predict primary emotion and mood,
    and provides food swap recommendations based on the predicted mood.
    """
    if not openai.api_key:
        return ("Error: OpenAI API key not found. Please set the OPENAI_API_KEY environment variable.", "")

    # Define the categories for primary emotions and predicted moods for OpenAI.
    primary_emotion_categories = ["sadness", "anger", "neutral", "joy", "fear", "surprise", "disgust", "anticipation", "trust"]
    predicted_mood_categories = list(MOOD_EMOJIS.keys()) # Use your defined moods

    # --- Part 1: Predict Mood ---
    mood_prediction_prompt = [
        {"role": "system", "content": f"""You are an emotion and mood analysis assistant for a food-mood journaling app.
        Analyze the user's journal entry and identify the primary emotion and a corresponding mood.
        Choose the primary emotion from: {', '.join(primary_emotion_categories)}.
        Choose the predicted mood from: {', '.join(predicted_mood_categories)}.
        If a direct match isn't clear, choose the closest one or 'neutral'.
        Respond ONLY in JSON format with keys 'primary_emotion' and 'predicted_mood'."""},
        {"role": "user", "content": f"Analyze the following journal entry:\n\nJournal Entry: \"{journal_entry}\""}
    ]

    predicted_mood_output = ""
    food_recommendation_output = ""
    predicted_mood_raw = "neutral" # Default in case of error

    try:
        mood_response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=mood_prediction_prompt,
            max_tokens=100,
            response_format={"type": "json_object"}
        )

        mood_content = mood_response.choices[0].message.content
        mood_result = json.loads(mood_content)

        primary_emotion = mood_result.get("primary_emotion", "N/A").capitalize()
        predicted_mood_raw = mood_result.get("predicted_mood", "N/A").lower() # Get lower for emoji lookup

        # Add emoji to predicted mood for display
        predicted_mood_with_emoji = f"{predicted_mood_raw.capitalize()} {MOOD_EMOJIS.get(predicted_mood_raw, '')}"
        predicted_mood_output = f"**Primary Emotion (AI):** {primary_emotion}\n**Predicted Mood (AI):** {predicted_mood_with_emoji}"

    except openai.APIError as e:
        predicted_mood_output = f"OpenAI API Error during mood prediction: {e}"
        return predicted_mood_output, "" # Return error and empty recommendation
    except json.JSONDecodeError:
        predicted_mood_output = "Error parsing OpenAI mood prediction response. The model might not have returned valid JSON."
        return predicted_mood_output, ""
    except Exception as e:
        predicted_mood_output = f"An unexpected error occurred during mood prediction: {e}"
        return predicted_mood_output, ""

    # --- Part 2: Generate Food Swap Recommendations based on predicted_mood_raw ---
    recommendation_prompt = f"""Based on the predicted mood of '{predicted_mood_raw}', suggest 2-3 healthy food swaps or general food types that could either support this mood (if positive) or help alleviate it (if negative). Focus on general food categories or types, not specific brands. Be concise and encouraging.
    For example, if the mood is 'sad', suggest comforting but healthy alternatives to unhealthy comfort foods.
    Format your response as: 'Food Recommendations: [List of recommendations]'"""

    try:
        rec_response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": recommendation_prompt}],
            max_tokens=200
        )
        food_recommendation_output = f"**Food Swap Recommendations:**\n{rec_response.choices[0].message.content.strip()}"
    except openai.APIError as e:
        food_recommendation_output = f"OpenAI API Error during recommendation: {e}"
    except Exception as e:
        food_recommendation_output = f"An unexpected error occurred during recommendation: {e}"

    return predicted_mood_output, food_recommendation_output


# --- 5. Gradio Interface Logic ---

def log_mood_entry(comfort_food_reason_input: str):
    """
    Predicts mood using the user's integrated model based on comfort food reasons,
    logs it to history, and saves to file.
    Also triggers AI re-evaluation and summary if the prediction is neutral.
    """
    global mood_history # Correctly placed at the beginning of the function

    # Use your actual model's prediction logic
    predicted_mood_raw = predict_user_7_moods_from_reason(comfort_food_reason_input)
    today = datetime.date.today().strftime("%Y-%m-%d")

    # Add emoji to the predicted mood for storing in history and display
    predicted_mood_with_emoji_for_history = f"{predicted_mood_raw.capitalize()} {MOOD_EMOJIS.get(predicted_mood_raw.lower(), '')}"

    # Add new entry to the beginning of the list
    mood_history.insert(0, {
        "Date": today,
        "Reason for Comfort Food": comfort_food_reason_input, # Log the raw input
        "Predicted Mood": predicted_mood_with_emoji_for_history # Store with emoji
    })

    # Keep only the last 7 entries
    mood_history = mood_history[:7]

    # Save the updated history to CSV
    save_mood_history(mood_history)

    # Convert history to a DataFrame for Gradio's Dataframe component
    history_df = pd.DataFrame(mood_history)
    if history_df.empty:
        # Ensure headers are present even if empty
        history_df = pd.DataFrame(columns=["Date", "Reason for Comfort Food", "Predicted Mood"])

    # Generate the chart
    mood_chart_fig = generate_mood_chart(history_df)

    # Trigger AI re-evaluation and summary if predicted mood is neutral
    ai_summary_output = ""
    if predicted_mood_raw.lower() == 'neutral':
        ai_summary_output = ai_re_evaluate_and_summarize(comfort_food_reason_input, mood_history)

    # The predicted mood for the single output should also have the emoji
    predicted_mood_for_single_output = f"{predicted_mood_raw.capitalize()} {MOOD_EMOJIS.get(predicted_mood_raw.lower(), '')}"

    return predicted_mood_for_single_output, history_df, ai_summary_output, mood_chart_fig

# Initial DataFrame for the history table, loaded from file
initial_history_df = pd.DataFrame(mood_history)
if initial_history_df.empty:
    initial_history_df = pd.DataFrame(columns=["Date", "Reason for Comfort Food", "Predicted Mood"])

# Initial chart for display
initial_mood_chart = generate_mood_chart(initial_history_df)

# --- 6. Create Gradio Interface ---
with gr.Blocks(title="🍲 Food-Mood Journaling App 🧠") as demo:
    gr.Markdown("""
    # 🍲 Food-Mood Journaling App 🧠
    Welcome to your personalized Food-Mood Journal!
    """)

    with gr.Tab("Your 7-Mood Prediction (Reasons-Based)"):
        gr.Markdown("""
        ## Predict Your Mood Based on Reasons for Eating Comfort Food
        Enter the reasons why you're eating comfort food, and our model will predict one of your 7 moods: **Happy, Sad, Stressed, Neutral, Motivated, Guilty, Indifferent**.
        """)
        with gr.Row():
            comfort_food_reason_input = gr.Textbox(
                label="Reason for eating comfort food",
                placeholder="e.g., I ate icecream and chocolate because I was sad; I had coffee for energy; I ate pizza because I was bored...",
                lines=2
            )
            predicted_mood_output = gr.Markdown(label="Predicted Mood (Your Model)")

        log_button = gr.Button("Predict & Log Mood")

        gr.Markdown("---")
        gr.Markdown("## Last 7 Days Reasons & Mood History")
        mood_history_table = gr.Dataframe(
            value=initial_history_df,
            headers=["Date", "Reason for Comfort Food", "Predicted Mood"],
            label="Reasons & Mood History"
        )

        # New component for AI re-evaluation and summary
        ai_re_evaluation_summary_output = gr.Markdown(label="AI Insights (for Neutral Predictions & History Summary)")

        gr.Markdown("---")
        gr.Markdown("## Mood Trends (Last 7 Entries)")
        mood_chart_output = gr.Plot(label="Mood Frequency Chart", value=initial_mood_chart) # New Plot component

        # Link the button click to the function, updating all relevant outputs
        log_button.click(
            fn=log_mood_entry,
            inputs=[comfort_food_reason_input],
            outputs=[predicted_mood_output, mood_history_table, ai_re_evaluation_summary_output, mood_chart_output]
        )


    with gr.Tab("AI Journaling (General Entry)"):
        gr.Markdown("""
        ## AI-Powered General Journaling
        Describe your day, what you ate, and how you're feeling. Our AI will analyze your text and predict your primary emotion and a corresponding mood from your 7 moods: **Happy, Sad, Stressed, Neutral, Motivated, Guilty, Indifferent**. It will also provide food swap recommendations.
        """)
        journal_entry_input = gr.Textbox(
            lines=7,
            label="Your General Journal Entry",
            placeholder="E.g., 'I had a stressful day at work, so I ate a whole pizza. Now I feel guilty and sad.'",
            interactive=True
        )
        openai_prediction_output = gr.Markdown(label="AI Predicted Emotion and Mood")
        food_recommendation_output = gr.Markdown(label="AI Food Swap Recommendations") # New output component

        gr.Button("Analyze Journal Entry").click(
            fn=analyze_journal_entry_openai,
            inputs=[journal_entry_input],
            outputs=[openai_prediction_output, food_recommendation_output] # Updated outputs
        )

# --- 7. Launch the Gradio App ---
if __name__ == "__main__":
    demo.launch()

