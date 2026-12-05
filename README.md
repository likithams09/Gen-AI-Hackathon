# CareerIQ — AI-Based Career Guidance and Skill Gap Analysis Platform

<p align="center">
  <strong>Transforming Resume Insights into Career Direction with AI</strong>
</p>

<p align="center">
  <a href="https://career-iq.streamlit.app/">🚀 Live Application</a> |
  <a href="https://github.com/likithams09/Gen-AI-Hackathon">💻 GitHub Repository</a>
</p>

---

## Overview

CareerIQ is a hybrid Machine Learning and Generative AI-powered career guidance platform designed to help individuals understand their career readiness and improve their employability.

The platform analyzes resumes, evaluates ATS compatibility, identifies technical skills, matches candidates with job descriptions, recommends suitable career paths, and generates personalized learning roadmaps.

It combines deterministic Python-based analytics with LLM-powered career intelligence to provide structured, evidence-oriented insights.

**Try CareerIQ:** https://career-iq.streamlit.app/

## Key Features

### 1. Resume Analysis & ATS Evaluation
- Upload resumes in PDF, DOCX, TXT, and MD formats.
- Extract and process resume content.
- Evaluate resume completeness and ATS compatibility.
- Identify missing sections, action verbs, and quantifiable achievements.
- Generate AI-assisted resume improvement suggestions.

### 2. Intelligent Job Matching
- Analyze job descriptions against extracted resume skills.
- Identify matching and missing skills.
- Calculate job alignment scores.
- Generate tailored keywords to improve job-description alignment.

### 3. Skill Gap Analysis & Learning Roadmap
- Extract technical skills from resumes.
- Categorize skills into relevant groups.
- Identify missing skills for selected career roles.
- Generate a personalized four-week learning roadmap.
- Recommend practical capstone projects.

### 4. AI-Powered Career Recommendations
- Recommend suitable career paths based on resume information.
- Identify transferable skills.
- Generate career transition suggestions.
- Provide AI-assisted career guidance.

### 5. Skill Verification & Proof-of-Work
- Generate skill verification quizzes.
- Identify skills without sufficient supporting evidence.
- Audit resume claims using evidence-oriented analysis.
- Suggest practical projects to demonstrate technical skills.

### 6. Performance Evaluation & Monitoring
- Measure application processing latency.
- Track session cache hits and misses.
- Evaluate structured output reliability.
- Export evaluation results in CSV and JSON formats.
- Monitor GenAI execution metrics.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Styling | HTML, CSS |
| Machine Learning | Scikit-learn |
| Generative AI | Google Gemini API, Groq API |
| LLM Integration | Gemini, Llama |
| Data Processing | Pandas |
| Resume Parsing | pdfplumber, python-docx |
| Data Validation | Pydantic |
| Environment Management | python-dotenv |
| Version Control | Git, GitHub |

## System Architecture

CareerIQ follows a modular hybrid AI architecture combining deterministic analytics, Machine Learning, and Generative AI.

1. **Input Layer:** Accepts resumes and job descriptions.
2. **Resume Processing Layer:** Extracts and preprocesses resume information.
3. **Machine Learning & Analytics Layer:** Performs resume classification, skill extraction, ATS analysis, job matching, and skill-gap analysis.
4. **Generative AI Layer:** Generates career recommendations, resume feedback, and personalized learning roadmaps.
5. **Evaluation Layer:** Monitors performance, latency, and structured output reliability.
6. **Presentation Layer:** Displays interactive results through a Streamlit interface.

## Project Structure

```text
Gen-AI-Hackathon/
│
├── app.py
│
├── assets/
│   └── style.css
│
├── modules/
│   ├── ats_analyzer.py
│   ├── career_recommender.py
│   ├── genai_engine.py
│   ├── job_matcher.py
│   ├── metrics_evaluator.py
│   ├── orphan_skill_auditor.py
│   ├── resume_classifier.py
│   ├── resume_parser.py
│   ├── skill_extractor.py
│   └── skill_gap.py
│
├── .env.example
├── .gitignore
└── requirements.txt
```

## Installation & Setup

### Prerequisites
- Python 3.10 or later
- Git
- Gemini API key
- Groq API key (if using Groq)

### Step 1: Clone the repository

```bash
git clone https://github.com/likithams09/Gen-AI-Hackathon.git
```

### Step 2: Navigate to the project directory

```bash
cd Gen-AI-Hackathon
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```powershell
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure environment variables

Create a `.env` file in the root directory and configure your API keys:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

Never upload your `.env` file or expose API credentials publicly.

### Step 6: Run the application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Module Descriptions

| Module | Responsibility |
|---|---|
| `ats_analyzer.py` | Resume ATS scoring and evaluation |
| `career_recommender.py` | Career recommendations |
| `genai_engine.py` | Generative AI integration |
| `job_matcher.py` | Resume and job-description matching |
| `metrics_evaluator.py` | Performance evaluation |
| `orphan_skill_auditor.py` | Evidence-oriented skill auditing |
| `resume_classifier.py` | Resume classification |
| `resume_parser.py` | Resume text extraction |
| `skill_extractor.py` | Technical skill extraction |
| `skill_gap.py` | Skill-gap identification |

## What Makes CareerIQ Different?

CareerIQ combines deterministic analytical methods with Generative AI instead of relying entirely on LLM-generated responses.

- Hybrid ML and GenAI architecture.
- Evidence-oriented skill verification.
- Structured AI-generated career recommendations.
- Personalized skill-gap analysis.
- Practical learning roadmaps.
- Modular and extensible architecture.
- Performance monitoring and evaluation.

## Future Enhancements

- Integration with live job portals and job-market data.
- Personalized course and certification recommendations.
- Industry-specific resume benchmarking.
- Expanded career-domain classification.
- User authentication and personalized profiles.
- Enhanced model evaluation and benchmarking.

## Live Demo

**Explore CareerIQ:** https://career-iq.streamlit.app/

**Source Code:** https://github.com/likithams09/Gen-AI-Hackathon

## Contributors

Developed as part of a Generative AI Hackathon project.

## License

Currently intended for educational and demonstration purposes. No formal open-source license has been specified.

---

<p align="center">
  <strong>CareerIQ — Turning Resume Insights into Career Direction.</strong>
</p>
