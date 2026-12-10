# 🏥 Sunrise OPD Help Desk Chatbot & Prompt Studio

A multilingual AI-powered **Outpatient Department (OPD) Help Desk Chatbot** and interactive **Prompt Engineering Studio** built using the **Google Gemini API** and **Gradio**.

Developed as part of the *Prompt Engineering, AI & ML* lab at Chitkara Business School (MBA Healthcare Management), this project demonstrates LLM mechanics—tokenization across Indian languages, temperature tuning, zero-shot prompt engineering (R-T-C-F-C framework), hallucination detection, and clinical guardrails—culminating in a live, deployable hospital front-desk assistant.

> **Disclaimer:** *Sunrise Multispeciality Hospital, Mohali* and all operational details, phone numbers, and patient scenarios used in this project are completely **fictional** and intended strictly for educational and demonstration purposes. Do not input real patient data (PII/PHI).

---

## ✨ Key Features

1. **Sunrise OPD Help Desk Bot:**
   * Answers patient queries regarding OPD timings, departments, consultation fees, cashless insurance empanelment, parking, and appointment booking.
   * **Multilingual Support:** Automatically responds in **English, Hindi, or Punjabi** depending on the user's input language.
   * **Strict Healthcare Guardrails:** Configured to refuse medical diagnoses, symptom advice, or medication dosages, directing emergency cases (e.g., chest pain, breathlessness) immediately to emergency services (`108`).

2. **Interactive Prompt Studio (Gradio UI):**
   * **Tab 1 – Build Your AI:** Live-edit system prompts, inject few-shot examples, attach reference knowledge notes, and adjust model temperature in real time.
   * **Tab 2 – A/B Prompt Testing:** Compare weak vs. engineered system prompts side-by-side on identical queries.
   * **Tab 3 – Prompt Library:** Save, categorize, and document high-performing prompts.
   * **Tab 4 – NotebookLM Export:** Export session logs and prompt libraries into a formatted Markdown source pack for grounded study in Google NotebookLM.

3. **LLM Mechanics & Evaluation Suite:**
   * **Multilingual Token Analyzer:** Compares token consumption and API cost implications across English, Hindi, and Punjabi using `pandas` and `matplotlib`.
   * **Temperature Experiments:** Evaluates output determinism vs. creativity at temperatures `0.0`, `0.7`, and `1.5`.
   * **Five-Task Zero-Shot Sprint:** Benchmarks weak prompts against structured **R-T-C-F-C** (Role, Task, Context, Format, Constraints) prompts across explanation, summarization, classification, translation, and TPA insurance drafting.
   * **Hallucination Audit:** Tests citation accuracy on Indian healthcare studies.

---

## 🛠️ Tech Stack

* **LLM Engine:** Google Gemini (`google-genai` SDK — dynamically selects `gemini-3.6-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, or `gemini-2.5-flash`)
* **Web Interface:** Gradio (`gradio`)
* **Data & Visualization:** Pandas (`pandas`), Matplotlib
* **Environment:** Google Colab / Python 3.10+

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/sunrise-opd-hospital-chatbot.git
cd sunrise-opd-hospital-chatbot
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key
1. Generate a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. **If running locally:** Set it as an environment variable:
   ```bash
   export GOOGLE_API_KEY="your_api_key_here"
   ```
3. **If running in Google Colab:** Open **Secrets (🔑)** in the left sidebar, add `GOOGLE_API_KEY`, and enable **Notebook access**.

### 4. Run the Application
```bash
python day1_your_first_hospital_chatbot.py
```
Gradio will launch a local server and generate a public shareable link (`share=True`).

---

## 📂 Repository Structure

```text
sunrise-opd-hospital-chatbot/
├── day1_your_first_hospital_chatbot.py   # Main script (Colab & local compatible)
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Ignore logs, CSV exports, and secrets
├── LICENSE                               # MIT License
└── README.md                             # Project documentation
```

---

## 🔒 Privacy & Safety Notice

* **Zero PII/PHI Policy:** Never input real patient names, UHIDs, phone numbers, Aadhaar numbers, or ABHA IDs into the chatbot or prompt logs.
* **Not Medical Advice:** The system prompt explicitly prohibits clinical recommendations. Do not deploy in a live clinical environment without formal medical validation, compliance auditing, and human-in-the-loop oversight.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
