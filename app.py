"""
FutureWay AI - web chat page (Streamlit).

Run:
    pip install -r requirements.txt
    (put your key in the .env file)
    streamlit run app.py
If "streamlit" is not recognised on Windows, use:  python -m streamlit run app.py
"""
import json
import os

import streamlit as st

from tools import CLAUDE_TOOLS, FUNCS, SYSTEM, TOOL_FUNCTIONS, load_env

load_env()
try:  # on Streamlit Community Cloud the keys come from "Secrets" instead of a .env file
    for _k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "NEXTSTEP_MODEL", "NEXTSTEP_GEMINI_MODEL"):
        if _k in st.secrets:
            os.environ.setdefault(_k, str(st.secrets[_k]))
except Exception:
    pass
MAX_QUESTIONS = int(os.environ.get("NEXTSTEP_MAX_QUESTIONS", "25"))  # per chat; protects your API quota
CLAUDE_MODEL = os.environ.get("NEXTSTEP_MODEL", "claude-sonnet-5-6")
GEMINI_MODEL = os.environ.get("NEXTSTEP_GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(page_title="FutureWay AI", page_icon="🎓", layout="centered")

WELCOME = ("Hello! I'm **FutureWay AI** 🎓 I help Sri Lankan students choose what to do after **O/L** and **A/L**: "
           "university courses (using Z-score cut-offs), diplomas, NVQ, private degrees and other paths.\n\n"
           "Tell me your **A/L stream, Z-score and district**, or ask me anything about your future options.")
EXAMPLES = [
    "I did Commerce, Z-score 1.65, I live in Kandy. Which courses can I get?",
    "What A/L subjects do I need for Medicine?",
    "I did not get a university place. What other options do I have?",
]

# ---------------------------------------------------------------- providers --
providers = {}
if os.environ.get("ANTHROPIC_API_KEY"):
    providers["Claude"] = "claude"
if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
    providers["Gemini"] = "gemini"

with st.sidebar:
    st.title("🎓 FutureWay AI")
    st.caption("Future guidance after O/L and A/L - Sri Lanka")
    if providers:
        choice = st.selectbox("AI model", list(providers)) if len(providers) > 1 else list(providers)[0]
    st.markdown("---")
    st.markdown("**Data used**\n- UGC Z-score cut-offs 2025/2026\n- UGC Student Handbook 2025/2026\n- Diplomas, NVQ, private & vocational paths")
    st.info("Please do not type your name, phone number or ID number.")
    st.warning("This is guidance, not a guarantee. Cut-offs change every year. Always confirm with the UGC, the university or the institute.")
    if st.button("🗑️ Start a new chat"):
        for k in ("ui", "claude_msgs", "gemini_chat", "gemini_client", "provider"):
            st.session_state.pop(k, None)
        st.rerun()

if not providers:
    st.error("No API key found.")
    st.markdown("Create a file named `.env` in the project folder with ONE of these lines, then restart the app:\n\n"
                "```\nGEMINI_API_KEY=your_google_key\nANTHROPIC_API_KEY=your_anthropic_key\n```")
    st.stop()

provider = providers[choice] if len(providers) > 1 else choice
if st.session_state.get("provider") != provider:  # switching model starts a fresh conversation
    for k in ("ui", "claude_msgs", "gemini_chat", "gemini_client"):
        st.session_state.pop(k, None)
    st.session_state["provider"] = provider
st.session_state.setdefault("ui", [])


# ------------------------------------------------------------------ replies --
def claude_reply(user_text):
    import anthropic
    client = anthropic.Anthropic()
    msgs = st.session_state.setdefault("claude_msgs", [])
    snapshot = len(msgs)
    msgs.append({"role": "user", "content": user_text})
    used = []
    try:
        while True:
            resp = client.messages.create(model=CLAUDE_MODEL, max_tokens=1500, system=SYSTEM,
                                          tools=CLAUDE_TOOLS, messages=msgs)
            msgs.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text"), used
            results = []
            for b in resp.content:
                if b.type == "tool_use":
                    used.append(b.name)
                    try:
                        out = FUNCS[b.name](**b.input)
                    except Exception as e:
                        out = {"error": str(e)}
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": json.dumps(out, ensure_ascii=False, default=str)})
            msgs.append({"role": "user", "content": results})
    except Exception:
        del msgs[snapshot:]  # keep the history valid if something failed half-way
        raise


def gemini_reply(user_text):
    from google import genai
    from google.genai import types
    if "gemini_chat" not in st.session_state:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        # Keep the client in session_state: if it is garbage-collected, Google closes the connection
        # and the 2nd message fails with "client has been closed".
        st.session_state["gemini_client"] = genai.Client(api_key=key)
        cfg = types.GenerateContentConfig(system_instruction=SYSTEM, tools=TOOL_FUNCTIONS, temperature=0.3)
        st.session_state["gemini_chat"] = st.session_state["gemini_client"].chats.create(model=GEMINI_MODEL, config=cfg)
    return st.session_state["gemini_chat"].send_message(user_text).text, []


# --------------------------------------------------------------------- page --
st.header("Plan your future 🎓")
with st.chat_message("assistant"):
    st.markdown(WELCOME)
for role, text in st.session_state["ui"]:
    with st.chat_message(role):
        st.markdown(text)

pending = None
if not st.session_state["ui"]:
    st.caption("Try one of these:")
    cols = st.columns(len(EXAMPLES))
    for i, ex in enumerate(EXAMPLES):
        if cols[i].button(ex, key=f"ex{i}", use_container_width=True):
            pending = ex

typed = st.chat_input("Type your question here (English, සිංහල or தமிழ்)...")
question = pending or typed

if question and sum(r == "user" for r, _ in st.session_state["ui"]) >= MAX_QUESTIONS:
    st.warning("You reached the question limit for this chat. Click 'Start a new chat' in the sidebar to continue.")
    question = None
if question:
    st.session_state["ui"].append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the data..."):
            try:
                answer, used = (claude_reply if provider == "claude" else gemini_reply)(question)
            except Exception as e:
                answer, used = f"Sorry, something went wrong: `{e}`\n\nCheck your API key and internet connection, then try again.", []
        st.markdown(answer)
        if used:
            st.caption("🔎 Looked up: " + ", ".join(dict.fromkeys(used)))
    st.session_state["ui"].append(("assistant", answer))
