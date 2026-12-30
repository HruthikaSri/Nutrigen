import os
import json
import time

from flask import Flask, request, jsonify, render_template
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Flask
app = Flask(__name__)

# Gemini API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "Missing GEMINI_API_KEY. Check your .env file."
    )

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)

# Model configuration
MODEL_NAME = "gemini-3.8-flash"

GENERATION_CONFIG = types.GenerateContentConfig(
    temperature=1,
    top_p=0.95,
    top_k=40,
    max_output_tokens=8192,
    response_mime_type="text/plain",
)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Generate meal suggestions
@app.route("/generate", methods=["POST"])
def generate_meal_plan():

    print("========== GENERATE FUNCTION STARTED ==========", flush=True)
    app.logger.warning("GENERATE FUNCTION STARTED")

    try:
        data = request.get_json(silent=True) or {}

        print("\nReceived Data:")
        print(json.dumps(data, indent=4))

        # Construct prompt
        user_prompt = f"""
        Generate general balanced meal suggestions
        based on these preferences:

        - Age: {data.get('age')}
        - Gender: {data.get('gender')}
        - Activity Level: {data.get('activity')}
        - Diet Preferences: {data.get('diet_restrictions', [])}
        - Custom Diet: {data.get('custom_diet')}
        - Allergies: {data.get('allergies')}
        - Health Conditions: {data.get('health')}
        - Preferred Cuisine: {data.get('cuisine')}
        - Number of Meals: {data.get('meals')}
        - Foods to Include: {data.get('include_foods')}
        - Foods to Avoid: {data.get('avoid_foods')}

        Provide balanced meal suggestions for breakfast,
        lunch, dinner and snacks.

        Include simple recipes and variety.
        Avoid restrictive diet prescriptions and
        personalized weight-loss recommendations.
        """

        # Prepare Gemini request
        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=user_prompt)
                ],
            )
        ]

        # Generate response with retry
        response_text = ""

        for attempt in range(3):

            try:
                response_text = ""

                for chunk in client.models.generate_content_stream(
                    model=MODEL_NAME,
                    contents=contents,
                    config=GENERATION_CONFIG
                ):

                    if chunk.text:
                        response_text += chunk.text

                break

            except Exception as e:

                app.logger.exception(
                    "Gemini request failed on attempt %s",
                    attempt + 1
                )

                if "503" in str(e) and attempt < 2:
                    time.sleep(5 * (attempt + 1))
                else:
                    raise

        # Check generated response
        if not response_text.strip():
            raise ValueError("Gemini returned an empty response.")

        print("\nAI Generated Meal Suggestions:")
        print(response_text)

        return jsonify({
            "meal_plan": response_text.strip()
        }), 200

    except Exception as e:

        app.logger.exception("MEAL PLAN GENERATION FAILED")

        error_message = str(e)

        if "503" in error_message:
            return jsonify({
                "error": "AI service is temporarily busy. Please try again later."
            }), 503

        return jsonify({
            "error": "Something went wrong. Please check the server terminal for details."
        }), 500


# Run Flask application
if __name__ == "__main__":
    app.run(debug=True)