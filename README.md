# 🚀 ExamGenius Agent

An AI-powered exam assistant built on the Fetch.ai Agentverse ecosystem using ASI:ONE LLM. It accepts PDFs, images, and text to generate step-by-step solutions, exam-ready answers, flowcharts, and predicted questions.

---

## ✨ Features

* 📄 Upload PDFs → Extract + solve questions
* 🖼️ Image OCR → Read and answer questions
* ✍️ Text input → Instant solutions
* 🧠 Smart question detection & parsing
* 📝 Exam-ready answers (structured for marks)
* 🔢 Step-by-step solutions
* 📊 Flowchart generation
* 🔮 Exam question prediction from notes
* ⚡ Parallel LLM processing for fast responses

---

## 🏗️ Tech Stack

* **Agent Framework:** uAgents (Fetch.ai Agentverse)
* **LLM:** ASI:ONE (`asi1-mini`)
* **Backend:** Python (asyncio, httpx)
* **Parsing:** Regex + JSON extraction
* **PDF Processing:** pypdf
* **PPT Support (optional):** python-pptx

---

## ⚙️ How It Works

1. User sends input (text / PDF / image)
2. Agent extracts content (OCR / parsing)
3. Splits into individual questions
4. Runs 4 parallel AI tasks:

   * Concept explanation
   * Step-by-step solution
   * Exam answer formatting
   * Flowchart generation
5. Returns structured, exam-ready output

---

## 🧑‍💻 Usage

### 🔹 Basic Commands

```bash
What is normalization in DBMS?
```

### 🔹 Exam Mode (concise answers)

```bash
mode:exam What is OSI model?
```

### 🔹 Prediction Mode (from notes)

```bash
mode:predict + upload PDF
```

### 🔹 Subject-aware answers

```bash
subject:DBMS Explain normalization
```

### 🔹 Image input

```bash
Upload image of question
```

---

## 📎 File Support

| Type  | Support                     |
| ----- | --------------------------- |
| PDF   | ✅ Extract + solve           |
| PPT   | ✅ Extract slides (optional) |
| Image | ✅ OCR + solve               |
| Text  | ✅ Direct                    |

---

## 🔐 Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/examgenius-agent.git
cd examgenius-agent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add API Key

Set your ASI:ONE API key:

```bash
export ASI1_API_KEY=your_api_key_here
```

---

## ▶️ Run the Agent

```bash
python agent.py
```

---

## 🧠 Free Tier Limits

* 5 questions per user per day
* Resets at midnight UTC

---

## 📌 Roadmap

* [ ] Full PPT understanding (diagrams + context)
* [ ] Web UI (ChatGPT-like interface)
* [ ] User memory (subject tracking)
* [ ] Ranker mode (topper-style answers)
* [ ] Voice input support

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first to discuss what you'd like to improve.

---

## 📄 License

MIT License

---

## 🌟 Star This Repo

If you find this useful, give it a ⭐ and share with your friends!
