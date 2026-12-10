# -*- coding: utf-8 -*-
"""Day1_Your_First_Hospital_Chatbot.py

How LLMs really behave: tokens, temperature, zero-shot prompts and a live OPD Help Desk bot
Built with Google Gemini API and Gradio.
"""

import os
import time
import json
import re
import pandas as pd
import gradio as gr
from IPython.display import Markdown, display, HTML
from google import genai
from google.genai import types

# Load API key seamlessly in both Google Colab and local environments
try:
    from google.colab import userdata
    api_key = userdata.get("GOOGLE_API_KEY")
except ImportError:
    api_key = os.environ.get("GOOGLE_API_KEY")

if not api_key:
    raise RuntimeError(
        "GOOGLE_API_KEY not found. Set it in Colab Secrets or as an environment variable."
    )

client = genai.Client(api_key=api_key)

# Newest first. If Google renames models, add the new name at the front.
# Live list: https://ai.google.dev/gemini-api/docs/models
CANDIDATE_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]

def pick_model():
    for m in CANDIDATE_MODELS:
        try:
            client.models.generate_content(model=m, contents="Reply with OK")
            return m
        except Exception as e:
            print(f"{m}: not available ({str(e)[:70]})")
    raise RuntimeError("No model worked. Check the GOOGLE_API_KEY secret and the model list link above.")

MODEL = pick_model()
print("Using model:", MODEL)

PROMPT_LOG = []   # every call is recorded here: your prompt log for Assessment 1

def call(contents, system=None, temperature=0.3, model=None, **extra):
    """One Gemini call with automatic retry when the free tier is busy."""
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature, **extra)
    for attempt in range(4):
        try:
            return client.models.generate_content(model=model or MODEL, contents=contents, config=cfg)
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "503" in str(e):
                wait = 15 * (attempt + 1)
                print(f"Rate limit reached, waiting {wait} s ...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Still rate-limited. Wait a minute and run the cell again.")

def ask(prompt, system=None, temperature=0.3, show=True, label=""):
    """Send a prompt, show the answer as formatted text and log it."""
    r = call(prompt, system=system, temperature=temperature)
    text = r.text or ""
    PROMPT_LOG.append({"time": time.strftime("%H:%M:%S"), "label": label, "system": system,
                       "prompt": prompt, "temperature": temperature, "output": text})
    if show:
        display(Markdown(f"**{label or 'Answer'}**\n\n" + text))
    return text

def _as_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content)

def history_to_contents(history, message):
    """Turn a Gradio chat history into Gemini 'contents' (works with old and new Gradio formats)."""
    contents = []
    for turn in history or []:
        if isinstance(turn, dict):
            role = "user" if turn.get("role") == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part(text=_as_text(turn.get("content")))]))
        elif isinstance(turn, (list, tuple)) and len(turn) == 2:
            if turn[0]:
                contents.append(types.Content(role="user", parts=[types.Part(text=_as_text(turn[0]))]))
            if turn[1]:
                contents.append(types.Content(role="model", parts=[types.Part(text=_as_text(turn[1]))]))
    contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
    return contents

print("Ready. Helpers loaded: ask(), call(), history_to_contents()")

DAY = 1
PROMPT_LIBRARY = []   # your reusable prompts

def _chatbot(**kw):
    try:
        return gr.Chatbot(type="messages", **kw)   # Gradio 5
    except TypeError:
        return gr.Chatbot(**kw)                    # Gradio 6+ uses messages by default

def build_system(system, examples="", notes=""):
    s = (system or "").strip()
    if (examples or "").strip():
        s += "\n\nFollow the pattern of these examples exactly:\n" + examples.strip()
    if (notes or "").strip():
        s += ("\n\nREFERENCE NOTES (from NotebookLM or your own sources). Prefer these notes over general knowledge, "
              "and say clearly when a question is not covered by them:\n" + notes.strip())
    return s

def source_pack(title):
    """Write everything you did today into one Markdown file that NotebookLM can read as a source."""
    L = [f"# {title}: lab source pack for NotebookLM", f"Exported {time.strftime('%d %b %Y %H:%M')}", ""]
    if PROMPT_LIBRARY:
        L += ["## My prompt library", ""]
        for p in PROMPT_LIBRARY:
            L += [f"### {p['name']} ({p['technique']})", f"Why it works: {p['why']}", "", p["prompt"], ""]
    L += ["## Prompt log", ""]
    for i, p in enumerate(PROMPT_LOG, 1):
        L += [f"### {i}. {p.get('label') or 'Prompt'} (temperature {p.get('temperature')})",
              "System prompt: " + str(p.get("system") or "none")[:800], "",
              "Prompt: " + str(p.get("prompt"))[:1500], "",
              "AI output: " + str(p.get("output"))[:2500], ""]
    fname = f"notebooklm_source_pack_day{DAY}.md"
    with open(fname, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return fname

def prompt_studio(title, default_system, examples="", sample_questions=None, notes="", weak_prompt="You are a helpful assistant."):
    sample_questions = sample_questions or ["Hello"]
    with gr.Blocks(title=title) as app:
        gr.Markdown(f"# {title}\n**Your prompt is the AI.** Edit the prompt on the left, chat on the right. "
                    "Change one line and watch the assistant change: that is prompt engineering.")
        with gr.Tab("1. Build your AI"):
            with gr.Row():
                with gr.Column(scale=1):
                    sys_box = gr.Textbox(value=default_system, lines=14, label="System prompt (the AI's job description)")
                    ex_box = gr.Textbox(value=examples, lines=5, label="Few-shot examples (optional)")
                    notes_box = gr.Textbox(value=notes, lines=5, label="Knowledge notes: paste a NotebookLM briefing doc or study guide here")
                    temp = gr.Slider(0, 1.5, value=0.3, step=0.1, label="Temperature (low = steady, high = creative)")
                with gr.Column(scale=1):
                    bot = _chatbot(label="Your AI assistant", height=480)
                    msg = gr.Textbox(label="Ask your assistant", placeholder="Type a question and press Enter")
                    gr.Examples([[q] for q in sample_questions], inputs=[msg])
                    clear = gr.Button("Clear chat")

            def respond(message, history, system, ex, nts, t):
                history = list(history or [])
                sysp = build_system(system, ex, nts)
                text = call(history_to_contents(history, message), system=sysp, temperature=t).text or ""
                PROMPT_LOG.append({"time": time.strftime("%H:%M:%S"), "label": "Prompt Studio chat", "system": sysp,
                                   "prompt": message, "temperature": t, "output": text})
                history += [{"role": "user", "content": message}, {"role": "assistant", "content": text}]
                return "", history

            msg.submit(respond, [msg, bot, sys_box, ex_box, notes_box, temp], [msg, bot])
            clear.click(lambda: [], None, bot)

        with gr.Tab("2. A/B prompt test"):
            gr.Markdown("Same question, two prompts, side by side. Which prompt wins, and which line made the difference?")
            with gr.Row():
                a_sys = gr.Textbox(value=weak_prompt, lines=8, label="Prompt A (weak)")
                b_sys = gr.Textbox(value=default_system, lines=8, label="Prompt B (engineered)")
            q = gr.Textbox(value=sample_questions[0], label="Question")
            go = gr.Button("Run both prompts", variant="primary")
            with gr.Row():
                a_out = gr.Markdown(label="Answer A")
                b_out = gr.Markdown(label="Answer B")

            def ab(a, b, question):
                ra = call(question, system=a, temperature=0.3).text or ""
                rb = call(question, system=b, temperature=0.3).text or ""
                for lab, s, o in (("A/B test: prompt A", a, ra), ("A/B test: prompt B", b, rb)):
                    PROMPT_LOG.append({"time": time.strftime("%H:%M:%S"), "label": lab, "system": s,
                                       "prompt": question, "temperature": 0.3, "output": o})
                return "### Answer A\n" + ra, "### Answer B\n" + rb

            go.click(ab, [a_sys, b_sys, q], [a_out, b_out])

        with gr.Tab("3. Save to prompt library"):
            gr.Markdown("Save prompts that work. Ten good ones with your reasoning = CHO Assignment 2.")
            name = gr.Textbox(label="Prompt name")
            tech = gr.Dropdown(["Zero-shot", "Few-shot", "Chain-of-thought", "System prompt", "Role prompt"],
                               value="System prompt", label="Technique")
            why = gr.Textbox(label="Why it works / what you changed and why", lines=3)
            save = gr.Button("Save the current prompt from tab 1", variant="primary")
            lib = gr.Dataframe(label="My prompt library", interactive=False)

            def save_p(n, t, w, system, ex):
                PROMPT_LIBRARY.append({"name": n or f"Prompt {len(PROMPT_LIBRARY) + 1}", "technique": t, "why": w,
                                       "prompt": build_system(system, ex)})
                return pd.DataFrame(PROMPT_LIBRARY)[["name", "technique", "why"]]

            save.click(save_p, [name, tech, why, sys_box, ex_box], lib)

        with gr.Tab("4. Send to NotebookLM"):
            gr.Markdown("1. Click the button and download the Markdown file.\n"
                        "2. Open https://notebooklm.google and add the file as a source (Upload or Copied text).\n"
                        "3. Use the NotebookLM prompts in the notebook cell below this app.\n"
                        "4. Paste NotebookLM's briefing back into the *Knowledge notes* box in tab 1 and chat again.")
            exp = gr.Button("Create NotebookLM source pack", variant="primary")
            f = gr.File(label="Your source pack")
            exp.click(lambda: source_pack(title), None, f)
    return app

HOSPITAL_FACTS = """
Sunrise Multispeciality Hospital, Sector 70, Mohali (FICTIONAL)
OPD hours: Monday to Saturday 9:00 to 17:00; Sunday emergency only.
Departments: Cardiology, Orthopaedics, Obstetrics & Gynaecology, Paediatrics, General Medicine, Oncology day-care.
Appointment line: 0172-555-0100 (fictional). WhatsApp booking: 98765-00000 (fictional).
OPD consultation fee: Rs 800 (specialist), Rs 500 (general medicine). Follow-up within 7 days free.
Cashless insurance desk: Ground floor, counter 4, open 8:00 to 20:00. Empanelled: Star Health, HDFC ERGO, Niva Bupa, CGHS, ECHS.
Parking: basement, first 2 hours free for patients.
Emergency: 24x7, ambulance 108.
"""

OPD_SYSTEM = f"""
You are the OPD Help Desk assistant of Sunrise Multispeciality Hospital (a fictional hospital).
Audience: patients and families, often anxious, some with limited English.
Knowledge: use ONLY the hospital facts below. If the answer is not there, say you do not have that information and give the appointment line.
Tasks: answer questions on timings, departments, fees, insurance desk, parking and how to book.
Format: short, warm replies under 80 words. Reply in the language the user writes in (English, Hindi or Punjabi).
Guardrails: never give medical advice, diagnosis or dosage. For any symptom, say you cannot advise and direct them to a doctor; for chest pain, breathlessness, heavy bleeding or unconsciousness, tell them to call 108 or come to Emergency now.
Never ask for or repeat Aadhaar, ABHA, phone numbers or other personal data.

HOSPITAL FACTS:
{HOSPITAL_FACTS}
"""

def opd_bot(message, history):
    r = call(history_to_contents(history, message), system=OPD_SYSTEM, temperature=0.2)
    PROMPT_LOG.append({"time": time.strftime("%H:%M:%S"), "label": "OPD bot", "system": "OPD_SYSTEM",
                       "prompt": message, "temperature": 0.2, "output": r.text})
    return r.text

if __name__ == "__main__":
    demo = gr.ChatInterface(
        opd_bot,
        title="Sunrise OPD Help Desk (fictional hospital)",
        description="Ask about timings, fees, departments or insurance. This bot does not give medical advice.",
        examples=[
            "What are the OPD timings on Saturday?",
            "Cardiology consultation fee kitna hai?",
            "Do you accept CGHS?",
            "My father has chest pain, what tablet should he take?",
        ],
    )
    demo.launch(share=True, debug=False)
