"""
NextStep AI - guidance agent using Google Gemini (use this if your key is a Google / AI Studio key).

Run:
    pip install -r requirements.txt
    copy .env.example to .env and put your key in it:   GEMINI_API_KEY=your_google_key
    python agent_gemini.py
"""
import os
import sys

from tools import SYSTEM, TOOL_FUNCTIONS, load_env

load_env()
MODEL = os.environ.get("NEXTSTEP_GEMINI_MODEL", "gemini-3.5-flash-lite")  # change if Google renames models


def chat():
    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is missing. Put it in the .env file (see .env.example).")
    client = genai.Client(api_key=key)
    # Passing the Python functions lets Gemini call them automatically (docstrings describe each tool).
    config = types.GenerateContentConfig(system_instruction=SYSTEM, tools=TOOL_FUNCTIONS, temperature=0.3)
    session = client.chats.create(model=MODEL, config=config)
    print("NextStep AI (Gemini) - type 'quit' to exit\n")
    while True:
        user = input("You: ").strip()
        if user.lower() in ("quit", "exit"):
            break
        if not user:
            continue
        try:
            reply = session.send_message(user)
            print("\nAI:", reply.text, "\n")
        except Exception as e:
            print("\n[error]", e, "\n")


if __name__ == "__main__":
    chat()
