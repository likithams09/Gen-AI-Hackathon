# CareerIQ — AI-Based Career Guidance and Skill Gap Analysis Platform

**An intelligent career guidance platform combining Machine Learning, deterministic analytics, and Generative AI to help job seekers evaluate their resumes, identify skill gaps, and build personalized career roadmaps.**

## Overview

CareerIQ is a hybrid Machine Learning and Generative AI-powered career guidance platform designed to help individuals understand their career readiness and improve their employability.

The platform analyzes resumes, evaluates ATS compatibility, identifies technical skills, matches candidates with job descriptions, recommends suitable career paths, and generates personalized learning roadmaps.

It combines deterministic Python-based analytics with LLM-powered career intelligence to provide structured, evidence-oriented insights.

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
- Generate career transition and pivot suggestions.
- Provide AI-assisted career guidance.

### 5. Skill Verification & Proof-of-Work
- Generate skill verification quizzes.
- Audit skills that lack supporting evidence in the resume.
- Generate suggestions for demonstrating skills through projects.
- Simulate the potential impact of additional proof of work.

### 6. Performance & Evaluation
- Measure processing latency.
- Track session cache hits and misses.
- Evaluate structured output reliability.
- Export evaluation results in CSV and JSON formats.
- Monitor GenAI execution telemetry.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / UI | Streamlit, HTML, CSS |
| Machine Learning | Scikit-learn |
| Generative AI | Google Gemini API, Groq API |
| LLM Models | Gemini and Llama |
| Data Processing | Pandas |
| Resume Parsing | pdfplumber, python-docx |
| Structured Validation | Pydantic |
| Environment Management | python-dotenv |
| Version Control | Git, GitHub |

## System Architecture

CareerIQ follows a modular architecture:

1. **Resume Input Layer:** Accepts uploaded resumes or pasted resume text.
2. **Resume Processing Layer:** Extracts, cleans, and preprocesses resume content.
3. **ML & Analytics Layer:** Performs skill extraction, domain classification, ATS scoring, job matching, and skill-gap analysis.
4. **Generative AI Layer:** Generates career recommendations, resume feedback, learning roadmaps, and structured insights.
5. **Evaluation Layer:** Measures system performance, reliability, and execution metrics.
6. **Presentation Layer:** Displays interactive dashboards and analytical results through Streamlit.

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
- Google Gemini API key
- Groq API key (optional backup provider)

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

Activate it:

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

### Step 5: Configure API keys

Create a `.env` file in the root project directory and add:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

The Groq API key is optional when using the Gemini provider.

**Important:** Never upload your `.env` file or expose API keys publicly.

### Step 6: Run the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## Application Modules

| Module | Responsibility |
|---|---|
| `ats_analyzer.py` | Resume ATS scoring and detailed analysis |
| `career_recommender.py` | Career recommendation logic |
| `genai_engine.py` | LLM integration and structured AI generation |
| `job_matcher.py` | Resume and job-description matching |
| `metrics_evaluator.py` | System performance and evaluation |
| `orphan_skill_auditor.py` | Evidence-based skill auditing |
| `resume_classifier.py` | Resume domain classification |
| `resume_parser.py` | Resume text extraction and cleaning |
| `skill_extractor.py` | Skill extraction and categorization |
| `skill_gap.py` | Role-based skill-gap analysis |

## What Makes CareerIQ Different?

CareerIQ combines deterministic analytical methods with Generative AI rather than relying entirely on LLM-generated responses.

- Rule-based and ML-assisted resume analytics.
- Evidence-oriented skill auditing.
- Structured AI-generated recommendations.
- Personalized career development roadmaps.
- Performance monitoring and evaluation.
- Modular architecture for maintainability.

## Future Enhancements

- Integration with live job portals and job-market data.
- Personalized course and certification recommendations.
- Resume benchmarking against industry-specific requirements.
- Expanded career-domain classification.
- Cloud deployment and user authentication.
- Additional evaluation datasets and benchmarking.

## Contributors

Developed as part of a Generative AI Hackathon project.

## License

This project is currently available for educational and demonstration purposes. A formal open-source license has not yet been specified.

---

**CareerIQ — Turning Resume Insights into Career Direction.**
