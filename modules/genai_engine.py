import json
import os
import re
import time
from typing import List, Literal, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv(override=True)

MODEL_NAME = "gemini-3.8-flash"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"]
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
REQUEST_TIMEOUT_MS = 12000
GROQ_TIMEOUT_SECONDS = 15.0
RETRY_DELAY_SECONDS = 1
MAX_RESUME_CHARS = 5000

_RUNTIME_GEMINI_KEY: Optional[str] = None
_RUNTIME_GROQ_KEY: Optional[str] = None
_LLM_TELEMETRY_LOG: List[dict] = []


def get_llm_telemetry() -> List[dict]:
    """Return a copy of recorded GenAI execution telemetry events."""
    return list(_LLM_TELEMETRY_LOG)


def clear_llm_telemetry() -> None:
    """Clear recorded GenAI execution telemetry events."""
    _LLM_TELEMETRY_LOG.clear()


def _record_llm_event(
    schema_name: str,
    provider: str,
    model_name: str,
    latency_ms: float,
    prompt_chars: int,
    failover_triggered: bool,
    offline_fallback: bool,
    schema_valid: bool = True,
) -> None:
    _LLM_TELEMETRY_LOG.append(
        {
            "schema": schema_name,
            "provider": provider,
            "model": model_name,
            "latency_ms": round(latency_ms, 2),
            "prompt_chars": prompt_chars,
            "estimated_tokens": max(1, prompt_chars // 4),
            "failover_triggered": failover_triggered,
            "offline_fallback": offline_fallback,
            "schema_valid": schema_valid,
        }
    )
    if len(_LLM_TELEMETRY_LOG) > 50:
        del _LLM_TELEMETRY_LOG[:-50]


class GenAIConfigError(RuntimeError):
    """Raised when Gemini API configuration is missing or invalid."""


class RewrittenBullet(BaseModel):
    before: str
    after: str
    rationale: str


class ResumeAnalysisSchema(BaseModel):
    strengths: List[str]
    weaknesses: List[str]
    missing_impact_metrics: List[str]
    rewritten_bullets: List[RewrittenBullet] = Field(min_length=3, max_length=3)


class PrioritizedSkill(BaseModel):
    skill: str
    priority: Literal["High", "Medium", "Low"]
    prerequisites: List[str]
    reason: str


class RoadmapWeek(BaseModel):
    week: str
    focus_topic: str
    action_items: List[str]
    recommended_resource_type: str


class CapstoneProject(BaseModel):
    title: str
    description: str
    tech_stack: List[str]
    acceptance_criteria: List[str] = Field(min_length=3, max_length=3)


class SkillGapRoadmapSchema(BaseModel):
    role_fit_summary: str
    prioritized_missing_skills: List[PrioritizedSkill]
    four_week_roadmap: List[RoadmapWeek] = Field(min_length=4, max_length=4)
    capstone_mini_project: CapstoneProject


class CareerPath(BaseModel):
    role_title: str
    match_percentage: int
    why_it_fits: str
    next_step: str


class CareerRecommendationsSchema(BaseModel):
    career_paths: List[CareerPath] = Field(min_length=3, max_length=3)


class QuizQuestion(BaseModel):
    question: str
    options: List[str] = Field(min_length=4, max_length=4)
    correct_answer: str
    explanation: str


class SkillQuizSchema(BaseModel):
    questions: List[QuizQuestion] = Field(min_length=3, max_length=3)


class TailoredKeywordsSchema(BaseModel):
    priority_keywords: List[str]
    tailoring_tips: List[str]


class OrphanProofItem(BaseModel):
    orphan_skill: str
    target_project_or_role: str
    suggested_bullet: str
    verification_tip: str


class OrphanProofSchema(BaseModel):
    suggestions: List[OrphanProofItem]


class SkillROIItem(BaseModel):
    skill: str
    estimated_hours: int = Field(ge=1, le=200)
    impact_weight: int = Field(ge=1, le=10)
    why_it_matters: str


class SkillROISchema(BaseModel):
    items: List[SkillROIItem]


class RedFlagItem(BaseModel):
    category: str
    issue: str
    exact_quote_or_gap: str
    fix: str


class TrapQuestionItem(BaseModel):
    question: str
    what_interviewer_is_testing: str
    how_to_defend: str


class BrutalRecruiterSchema(BaseModel):
    overall_verdict: Literal["Strong Pass", "Borderline", "High Rejection Risk"]
    six_second_impression: str
    red_flags: List[RedFlagItem]
    trap_interview_questions: List[TrapQuestionItem] = Field(min_length=3, max_length=3)


class TransferableBridgeItem(BaseModel):
    existing_project_or_skill: str
    target_role_equivalent: str
    how_to_reframe_in_interview: str


class PivotBridgeSchema(BaseModel):
    pivot_feasibility_summary: str
    transferable_bridges: List[TransferableBridgeItem] = Field(min_length=3, max_length=4)
    reframed_pitch: str


class ProofOfWorkCapstone(BaseModel):
    project_title: str
    problem_statement: str
    skills_proven: List[str]
    tech_stack: List[str]
    acceptance_criteria: List[str] = Field(min_length=3, max_length=3)
    github_readme_outline: List[str] = Field(min_length=4, max_length=4)
    resume_proof_bullet: str
    interview_defense_tip: str


def set_runtime_api_keys(
    gemini_api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
) -> None:
    """Store optional runtime API key overrides (e.g., from Streamlit sidebar)."""
    global _RUNTIME_GEMINI_KEY, _RUNTIME_GROQ_KEY
    _RUNTIME_GEMINI_KEY = (gemini_api_key or "").strip() or None
    _RUNTIME_GROQ_KEY = (groq_api_key or "").strip() or None


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve Gemini API key from explicit override, runtime override, or .env."""
    load_dotenv(override=True)
    key = (api_key or _RUNTIME_GEMINI_KEY or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key == "your_api_key_here":
        raise GenAIConfigError(
            "GEMINI_API_KEY is missing. Add it to your .env file or enter it in the sidebar."
        )
    return key


def resolve_groq_api_key(groq_api_key: Optional[str] = None) -> str:
    """Resolve Groq API key from explicit override, runtime override, or .env."""
    load_dotenv(override=True)
    key = (groq_api_key or _RUNTIME_GROQ_KEY or os.getenv("GROQ_API_KEY") or "").strip()
    if not key or key == "your_groq_api_key_here":
        raise GenAIConfigError(
            "GROQ_API_KEY is missing. Add it to your .env file or enter it in the sidebar."
        )
    return key


def _get_client(api_key: Optional[str] = None) -> genai.Client:
    return genai.Client(
        api_key=resolve_api_key(api_key),
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )


def _get_groq_client(groq_api_key: Optional[str] = None) -> Groq:
    return Groq(
        api_key=resolve_groq_api_key(groq_api_key),
        timeout=GROQ_TIMEOUT_SECONDS,
    )


def _parse_json_response(raw_text: str) -> dict:
    if not raw_text:
        raise RuntimeError("LLM returned an empty response.")
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _is_retryable_status_error(exc: Exception) -> bool:
    """Return True when Gemini responds with transient 503/429 or timeout errors."""
    if isinstance(exc, genai_errors.APIError):
        if getattr(exc, "code", None) in (429, 503):
            return True
        status = str(getattr(exc, "status", "") or "").upper()
        if status in {"UNAVAILABLE", "RESOURCE_EXHAUSTED"}:
            return True

    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "TIMEOUT")
    )


def _build_generation_config(
    model_name: str, response_schema: type[BaseModel]
) -> types.GenerateContentConfig:
    config_kwargs = {
        "response_mime_type": "application/json",
        "response_schema": response_schema,
        "temperature": 0.3,
    }
    if "3." in model_name:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
    return types.GenerateContentConfig(**config_kwargs)


def _build_deterministic_fallback(
    response_schema: type[BaseModel], prompt: str = ""
) -> dict:
    """Return a clean, schema-valid demo-safe deterministic fallback payload."""
    if response_schema is ResumeAnalysisSchema:
        payload = {
            "strengths": [
                "Clear technical domain vocabulary and structured resume sections.",
                "Demonstrates relevant foundational skills aligned with technical screening criteria.",
                "Consistent formatting that supports automated ATS keyword extraction.",
            ],
            "weaknesses": [
                "Some experience bullets lack explicit quantitative performance outcomes.",
                "Technical tools listed in the skills section can be tied more tightly to project deliverables.",
                "Consider adding a concise 2-line summary framing your primary target role.",
            ],
            "missing_impact_metrics": [
                "Latency, throughput, or accuracy improvements achieved in core projects.",
                "Scale indicators such as dataset size, active users, or request volume.",
                "Delivery velocity or cost-reduction percentages from engineering workflows.",
            ],
            "rewritten_bullets": [
                {
                    "before": "Worked on building backend services and database queries for the application.",
                    "after": "Engineered RESTful backend services and optimized SQL queries, reducing average API latency by [25%] across [10,000+] requests.",
                    "rationale": "Replaces passive phrasing with an action verb and measurable performance impact.",
                },
                {
                    "before": "Developed a machine learning model for data analysis.",
                    "after": "Trained and evaluated a supervised machine learning pipeline in Python, improving prediction F1-score by [12%] over baseline.",
                    "rationale": "Specifies the methodology, stack, and evaluation improvement for ATS visibility.",
                },
                {
                    "before": "Collaborated with team members to deploy project features.",
                    "after": "Automated CI/CD container builds with Docker and Git, cutting release deployment time by [40%] across a [4]-member team.",
                    "rationale": "Highlights DevOps ownership, tooling keywords, and team delivery scale.",
                },
            ],
        }
    elif response_schema is SkillGapRoadmapSchema:
        payload = {
            "role_fit_summary": (
                "Your profile demonstrates solid foundational competencies, with targeted upskilling needed in production tooling and role-specific workflows. "
                "Focusing on the prioritized gaps below over the next four weeks will significantly improve interview readiness."
            ),
            "prioritized_missing_skills": [
                {
                    "skill": "System Design & Production APIs",
                    "priority": "High",
                    "prerequisites": ["Python", "SQL", "REST API"],
                    "reason": "Core requirement for shipping scalable, maintainable services in technical interviews.",
                },
                {
                    "skill": "Containerization & CI/CD",
                    "priority": "Medium",
                    "prerequisites": ["Git", "Linux"],
                    "reason": "Standardizes deployment and testing across modern engineering teams.",
                },
                {
                    "skill": "Automated Testing & Observability",
                    "priority": "Low",
                    "prerequisites": ["Unit Testing"],
                    "reason": "Demonstrates production reliability and engineering discipline.",
                },
            ],
            "four_week_roadmap": [
                {
                    "week": "Week 1",
                    "focus_topic": "Core Architecture & Data Modeling",
                    "action_items": [
                        "Review target role fundamentals and map gaps to existing project experience.",
                        "Design a clean relational schema and API contract for a practice service.",
                        "Implement baseline CRUD endpoints with input validation.",
                    ],
                    "recommended_resource_type": "Official Documentation & Architecture Guides",
                },
                {
                    "week": "Week 2",
                    "focus_topic": "Applied Implementation & Integration",
                    "action_items": [
                        "Build core business logic and integrate persistent storage.",
                        "Add structured logging and deterministic error handling.",
                        "Benchmark query and endpoint latency on sample workloads.",
                    ],
                    "recommended_resource_type": "Hands-on Coding Labs",
                },
                {
                    "week": "Week 3",
                    "focus_topic": "Testing, Containerization & Deployment",
                    "action_items": [
                        "Write automated pytest unit and integration tests.",
                        "Package the service in a reproducible Docker container.",
                        "Configure a GitHub Actions workflow to run tests on every push.",
                    ],
                    "recommended_resource_type": "DevOps Tutorials & CI Templates",
                },
                {
                    "week": "Week 4",
                    "focus_topic": "Capstone Polish & Interview Storytelling",
                    "action_items": [
                        "Document architecture trade-offs and benchmark metrics in README.",
                        "Update resume bullets with measured project outcomes.",
                        "Practice explaining system bottlenecks and failure modes.",
                    ],
                    "recommended_resource_type": "Mock Interviews & Portfolio Review",
                },
            ],
            "capstone_mini_project": {
                "title": "Production-Ready Analytics & API Service",
                "description": (
                    "Build and deploy a containerized service that ingests structured records, executes automated validation, "
                    "and exposes low-latency query endpoints with CI test coverage."
                ),
                "tech_stack": ["Python", "FastAPI", "SQL", "Docker", "Pytest"],
                "acceptance_criteria": [
                    "All core endpoints return validated JSON responses with under 150ms p95 latency locally.",
                    "Automated test suite achieves at least 80% coverage on business logic.",
                    "Repository includes a reproducible Dockerfile and architecture README.",
                ],
            },
        }
    elif response_schema is CareerRecommendationsSchema:
        payload = {
            "career_paths": [
                {
                    "role_title": "Software Engineer",
                    "match_percentage": 78,
                    "why_it_fits": "Aligns closely with programming, data structures, and backend implementation skills shown on your resume. Existing project work provides a strong foundation for production software delivery.",
                    "next_step": "Add automated unit tests and containerization to your flagship project within 14 days.",
                },
                {
                    "role_title": "Data & Analytics Engineer",
                    "match_percentage": 72,
                    "why_it_fits": "Leverages SQL, Python, and structured problem-solving competencies present in your background. Building end-to-end data pipelines will bridge remaining gaps.",
                    "next_step": "Publish one reproducible ETL or analytics notebook with clear throughput metrics.",
                },
                {
                    "role_title": "Applied AI Engineer",
                    "match_percentage": 68,
                    "why_it_fits": "Connects software engineering fundamentals with modern LLM and ML workflows. Structured APIs and evaluation harnesses will make your profile stand out.",
                    "next_step": "Build a small structured-output AI service with automated evaluation checks.",
                },
            ]
        }
    elif response_schema is SkillQuizSchema:
        payload = {
            "questions": [
                {
                    "question": "Which HTTP status code indicates a request succeeded and created a new resource on the server?",
                    "options": ["200 OK", "201 Created", "204 No Content", "400 Bad Request"],
                    "correct_answer": "201 Created",
                    "explanation": "201 Created signals that a request succeeded and resulted in one or more new resources being created.",
                },
                {
                    "question": "In SQL, which clause filters grouped aggregate results after a GROUP BY operation?",
                    "options": ["WHERE", "HAVING", "ORDER BY", "DISTINCT"],
                    "correct_answer": "HAVING",
                    "explanation": "WHERE filters individual rows before grouping, whereas HAVING filters groups created by GROUP BY.",
                },
                {
                    "question": "Why is an immutable base image and multi-stage build recommended in Docker?",
                    "options": [
                        "It eliminates the need for version control",
                        "It reduces final image size and attack surface",
                        "It bypasses container networking isolation",
                        "It disables layer caching during builds",
                    ],
                    "correct_answer": "It reduces final image size and attack surface",
                    "explanation": "Multi-stage builds copy only runtime artifacts into a minimal final image, shrinking size and reducing vulnerabilities.",
                },
            ]
        }
    elif response_schema is TailoredKeywordsSchema:
        payload = {
            "priority_keywords": [
                "Cross-functional collaboration",
                "RESTful APIs",
                "Automated testing",
                "Performance optimization",
                "Production deployment",
                "Data modeling",
            ],
            "tailoring_tips": [
                "Mirror exact tool and domain terminology from the job description where you have hands-on experience.",
                "Place your strongest role-relevant project bullets in the top half of page one.",
                "Quantify latency, accuracy, or scale outcomes on every matching experience bullet.",
            ],
        }
    elif response_schema is OrphanProofSchema:
        payload = {
            "suggestions": [
                {
                    "orphan_skill": "Listed Technical Skill",
                    "target_project_or_role": "Primary Technical Project",
                    "suggested_bullet": "Applied the listed technical skill within an end-to-end project workflow, improving execution reliability by [20%].",
                    "verification_tip": "Link a repository commit, test suite, or architecture diagram demonstrating hands-on usage.",
                }
            ]
        }
    elif response_schema is SkillROISchema:
        payload = {
            "items": [
                {
                    "skill": "Core Target Skill",
                    "estimated_hours": 15,
                    "impact_weight": 5,
                    "why_it_matters": "Baseline estimate: foundational competency for the target role.",
                }
            ]
        }
    elif response_schema is BrutalRecruiterSchema:
        payload = {
            "overall_verdict": "Borderline",
            "six_second_impression": (
                "The resume shows relevant technical potential, but several listed skills lack concrete project proof and measurable outcomes. "
                "A hiring manager would want sharper evidence of production impact before advancing to an onsite loop."
            ),
            "red_flags": [
                {
                    "category": "Missing Impact",
                    "issue": "Project and experience bullets describe responsibilities without quantifying scale or results.",
                    "exact_quote_or_gap": "Unquantified technical contribution bullets",
                    "fix": "Add concrete metrics such as latency reduction, test coverage, dataset size, or user count.",
                },
                {
                    "category": "Buzzword Inflation",
                    "issue": "Skills listed in the summary/skills block are not all referenced in work or project bullets.",
                    "exact_quote_or_gap": "Unverified skills lacking project context",
                    "fix": "Either substantiate each claimed skill inside a project bullet or trim peripheral tools.",
                },
                {
                    "category": "Role Alignment",
                    "issue": "Top-of-page positioning could state target engineering focus more explicitly.",
                    "exact_quote_or_gap": "Generic opening framing",
                    "fix": "Lead with your strongest role-aligned project and technical domain strengths.",
                },
            ],
            "trap_interview_questions": [
                {
                    "question": "Pick one skill from your skills section that is not in your project bullets—how have you used it in production or debugging?",
                    "what_interviewer_is_testing": "Whether your skills list reflects genuine applied proficiency or keyword padding.",
                    "how_to_defend": "Walk through a concrete implementation, bug fix, or benchmark you built using that tool.",
                },
                {
                    "question": "How did you measure whether your flagship project actually performed well or scaled reliably?",
                    "what_interviewer_is_testing": "Engineering rigor and whether you validate outputs beyond happy-path demos.",
                    "how_to_defend": "Share latency numbers, error cases handled, test coverage, and architectural bottlenecks.",
                },
                {
                    "question": "What trade-off did you make in your architecture, and what would you redesign with 10x traffic?",
                    "what_interviewer_is_testing": "System design depth versus tutorial-following.",
                    "how_to_defend": "Explain database indexing, caching, async processing, or failure isolation choices clearly.",
                },
            ],
        }
    elif response_schema is PivotBridgeSchema:
        payload = {
            "pivot_feasibility_summary": (
                "Your existing analytical and technical execution skills provide a credible bridge into the target role. "
                "Framing past projects around target-role outcomes and adding one domain-aligned deliverable will accelerate interviews."
            ),
            "transferable_bridges": [
                {
                    "existing_project_or_skill": "Technical Project Execution",
                    "target_role_equivalent": "Structured Problem Solving & Delivery",
                    "how_to_reframe_in_interview": "Emphasize how you scoped requirements, resolved ambiguities, and delivered measurable outcomes.",
                },
                {
                    "existing_project_or_skill": "Data & Tooling Proficiency",
                    "target_role_equivalent": "Analytical Decision Support",
                    "how_to_reframe_in_interview": "Highlight how you translated raw inputs into reliable, reproducible insights or workflows.",
                },
                {
                    "existing_project_or_skill": "Cross-Module Integration",
                    "target_role_equivalent": "Stakeholder & System Alignment",
                    "how_to_reframe_in_interview": "Frame collaboration and API/workflow handoffs as end-to-end ownership.",
                },
            ],
            "reframed_pitch": (
                "I bring hands-on experience building reliable technical solutions and turning complex requirements into structured deliverables. "
                "Across my projects, I have focused on measurable quality, clear data workflows, and fast iteration. "
                "I am now channeling that execution rigor into this target role to drive immediate impact on day one."
            ),
        }
    elif response_schema is ProofOfWorkCapstone:
        payload = fallback_proof_of_work_capstone("Target Role", ["Python", "SQL", "Docker"])
    else:
        raise RuntimeError(f"No deterministic fallback defined for schema {response_schema.__name__}.")

    return response_schema.model_validate(payload).model_dump()


def _generate_with_gemini_tracked(
    prompt: str,
    response_schema: type[BaseModel],
    api_key: Optional[str] = None,
) -> tuple[dict, str]:
    """Tier 1: Try FALLBACK_MODELS on Gemini with 12-second timeout and return (payload, model_name)."""
    client = _get_client(api_key)
    last_exc: Optional[Exception] = None

    for idx, model_name in enumerate(FALLBACK_MODELS):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=_build_generation_config(model_name, response_schema),
            )
            parsed = _parse_json_response(response.text)
            return response_schema.model_validate(parsed).model_dump(), model_name
        except GenAIConfigError:
            raise
        except Exception as exc:
            last_exc = exc
            if idx < len(FALLBACK_MODELS) - 1:
                if _is_retryable_status_error(exc):
                    time.sleep(RETRY_DELAY_SECONDS)
                continue

    raise RuntimeError(f"Gemini tier failed across all models: {last_exc}")


def _generate_with_gemini(
    prompt: str,
    response_schema: type[BaseModel],
    api_key: Optional[str] = None,
) -> dict:
    """Tier 1: Try FALLBACK_MODELS on Gemini with 12-second timeout."""
    result, _ = _generate_with_gemini_tracked(prompt, response_schema, api_key=api_key)
    return result


def _generate_with_groq(
    prompt: str,
    response_schema: type[BaseModel],
    groq_api_key: Optional[str] = None,
) -> dict:
    """Tier 2: Fail over to Groq llama-3.3-70b-versatile with JSON validation."""
    groq_client = _get_groq_client(groq_api_key)
    schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
    system_msg = (
        "You are a precise JSON API. Respond ONLY with a valid JSON object strictly conforming to this JSON Schema:\n"
        f"{schema_json}"
    )

    completion = groq_client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )
    raw_content = completion.choices[0].message.content or ""
    parsed = _parse_json_response(raw_content)
    return response_schema.model_validate(parsed).model_dump()


def _generate_with_fallback(
    prompt: str,
    response_schema: type[BaseModel],
    api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
) -> dict:
    """3-tier failover: Gemini -> Groq (llama-3.3-70b-versatile) -> Deterministic fallback."""
    t0 = time.perf_counter()
    schema_name = response_schema.__name__
    prompt_len = len(prompt or "")

    # Tier 1: Gemini
    try:
        result, model_used = _generate_with_gemini_tracked(
            prompt, response_schema, api_key=api_key
        )
        _record_llm_event(
            schema_name=schema_name,
            provider="gemini",
            model_name=model_used,
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt_chars=prompt_len,
            failover_triggered=(model_used != FALLBACK_MODELS[0]),
            offline_fallback=False,
            schema_valid=True,
        )
        return result
    except Exception:
        pass

    # Tier 2: Groq Automatic Failover
    try:
        result = _generate_with_groq(prompt, response_schema, groq_api_key=groq_api_key)
        _record_llm_event(
            schema_name=schema_name,
            provider="groq",
            model_name=GROQ_MODEL_NAME,
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt_chars=prompt_len,
            failover_triggered=True,
            offline_fallback=False,
            schema_valid=True,
        )
        return result
    except Exception:
        pass

    # Tier 3: Demo-Safe Deterministic Fallback
    result = _build_deterministic_fallback(response_schema, prompt=prompt)
    _record_llm_event(
        schema_name=schema_name,
        provider="deterministic_fallback",
        model_name="Tier-3 Deterministic Fallback",
        latency_ms=(time.perf_counter() - t0) * 1000,
        prompt_chars=prompt_len,
        failover_triggered=True,
        offline_fallback=True,
        schema_valid=True,
    )
    return result


def _generate_structured(prompt: str, schema: type[BaseModel], api_key: Optional[str] = None) -> dict:
    return _generate_with_fallback(prompt, schema, api_key=api_key)


def analyze_resume_with_ai(resume_text: str, api_key: Optional[str] = None) -> dict:
    """Critique resume quality and generate 3 Before/After ATS-optimized bullet rewrites."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required for AI analysis.")

    prompt = f"""You are an executive technical recruiter and ATS optimization specialist.
Analyze the following resume text carefully.

Return a JSON object with:
1. "strengths": 3-5 concrete strengths grounded in the resume content.
2. "weaknesses": 3-5 specific weaknesses or gaps in phrasing, clarity, or structure.
3. "missing_impact_metrics": 3-4 places where quantifiable metrics (%, $, scale, latency, throughput) are missing and should be added.
4. "rewritten_bullets": Exactly 3 objects, each with:
   - "before": an actual weak/passive bullet or sentence extracted or closely paraphrased from the resume
   - "after": an ATS-optimized, action-verb-led rewrite with realistic placeholder metrics where needed (e.g., [X%])
   - "rationale": a brief explanation of why the rewrite improves ATS ranking and recruiter readability.

Do not use emojis anywhere.

Resume:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    return _generate_with_fallback(prompt, ResumeAnalysisSchema, api_key=api_key)


def semantic_skill_gap_and_roadmap(
    resume_text: str,
    target_role: str,
    missing_skills: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> dict:
    """Analyze semantic skill gaps for any target role and produce a 4-week roadmap + capstone."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required for skill gap analysis.")
    if not target_role or not target_role.strip():
        raise ValueError("Target role is required.")

    missing_str = ", ".join(missing_skills) if missing_skills else "None pre-identified; infer from role vs. resume."

    prompt = f"""You are a senior career architect and technical mentor.
Compare the candidate's resume against the target role "{target_role.strip()}".
Pre-identified missing skills (if any): {missing_str}

Return a JSON object with:
1. "role_fit_summary": A concise 2-3 sentence assessment of current readiness for "{target_role.strip()}".
2. "prioritized_missing_skills": 4-6 missing or under-demonstrated skills for this role, each with:
   - "skill": skill name
   - "priority": "High", "Medium", or "Low"
   - "prerequisites": list of prerequisite concepts/skills
   - "reason": why it matters for this role
3. "four_week_roadmap": Exactly 4 objects covering "Week 1", "Week 2", "Week 3", and "Week 4", each with:
   - "week": e.g. "Week 1"
   - "focus_topic": primary learning theme
   - "action_items": 3-4 concrete deliverables/tasks for that week
   - "recommended_resource_type": e.g. "Official Documentation & Hands-on Lab", "Project Build & Code Review"
4. "capstone_mini_project": A concrete portfolio project bridging the skill gap, with:
   - "title": project name
   - "description": 2-3 sentence scope
   - "tech_stack": list of 4-6 technologies
   - "acceptance_criteria": exactly 3 measurable completion criteria.

Do not use emojis anywhere.

Resume:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    return _generate_with_fallback(prompt, SkillGapRoadmapSchema, api_key=api_key)


def recommend_careers_with_ai(
    resume_text: str,
    extracted_skills: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> list[dict]:
    """Recommend 3 personalized career paths grounded in resume experience and skills."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required for career recommendations.")

    skills_str = ", ".join(extracted_skills) if extracted_skills else "Extract directly from resume."

    prompt = f"""You are a career strategist specializing in technology and analytical roles.
Evaluate the candidate's resume and detected skills ({skills_str}).

Return a JSON object containing "career_paths" with exactly 3 personalized career paths.
Each career path must contain:
- "role_title": specific job title
- "match_percentage": integer between 0 and 100 reflecting realistic current fit
- "why_it_fits": 2 concise sentences tying the recommendation directly to evidence in the resume
- "next_step": 1 concrete action the candidate should take in the next 14 days to become competitive.

Do not use emojis anywhere.

Resume:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    data = _generate_with_fallback(prompt, CareerRecommendationsSchema, api_key=api_key)
    return data.get("career_paths", [])


def generate_skill_verification_quiz(
    claimed_skills: List[str],
    api_key: Optional[str] = None,
) -> list[dict]:
    """Generate 3 short technical MCQs to verify skills claimed on the candidate's resume."""
    skills = [s.strip() for s in (claimed_skills or []) if s and s.strip()]
    if not skills:
        raise ValueError("At least one claimed skill is required to generate a verification quiz.")

    selected_skills = ", ".join(skills[:10])

    prompt = f"""You are a technical interviewer designing a fast diagnostic screening quiz.
Based on these skills claimed on a candidate's resume: {selected_skills}

Generate a JSON object with "questions" containing exactly 3 practical, unambiguous technical multiple-choice questions.
Each question object must contain:
- "question": concise technical question testing real applied understanding (not trivia)
- "options": list of exactly 4 distinct answer choices (plain text without A/B/C/D prefixes)
- "correct_answer": exact string matching one of the 4 items in "options"
- "explanation": 1-2 sentence explanation of why the correct answer is right.

Do not use emojis anywhere.
"""
    data = _generate_with_fallback(prompt, SkillQuizSchema, api_key=api_key)
    return data.get("questions", [])


def generate_tailored_keywords(
    resume_text: str,
    job_description: str,
    missing_skills: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> dict:
    """Suggest AI-tailored ATS keywords and positioning tips for a specific job description."""
    if not resume_text or not job_description:
        raise ValueError("Both resume text and job description are required.")

    missing_str = ", ".join(missing_skills) if missing_skills else "None"

    prompt = f"""You are an ATS optimization specialist.
Compare the candidate's resume with the target job description.
Regex-missing technical skills: {missing_str}

Return a JSON object with:
- "priority_keywords": 6-10 exact domain phrases, tools, or action keywords from the job description that the candidate should truthfully weave into their resume if applicable.
- "tailoring_tips": 3-4 concise, actionable suggestions for tailoring the resume specifically to this job description without fabricating experience.

Do not use emojis anywhere.

Job Description:
\"\"\"{job_description[:MAX_RESUME_CHARS]}\"\"\"

Resume:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    return _generate_with_fallback(prompt, TailoredKeywordsSchema, api_key=api_key)


def generate_orphan_proof_bullets(
    resume_text: str,
    orphan_skills: List[str],
    api_key: Optional[str] = None,
) -> list[dict]:
    """Suggest truthful resume bullets to substantiate orphan skills in existing projects/experience."""
    skills = [s.strip() for s in (orphan_skills or []) if s and s.strip()]
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required.")
    if not skills:
        return []

    skills_str = ", ".join(skills[:12])
    prompt = f"""You are a technical resume coach.
The candidate lists these skills on their resume without mentioning them in any project or work experience bullet: {skills_str}

Review the candidate's existing projects, coursework, or experience in the resume below, and suggest concrete ways to demonstrate each orphan skill truthfully (or note what mini-deliverable to add to an existing project).

Return a JSON object with "suggestions", where each item contains:
- "orphan_skill": the skill name
- "target_project_or_role": which project, internship, or section in the resume to attach proof to (or "New Portfolio Extension" if none fits)
- "suggested_bullet": an ATS-friendly bullet starting with a strong action verb demonstrating that skill in context
- "verification_tip": 1 concise tip on what artifact or metric makes this claim credible to a hiring manager.

Do not use emojis anywhere.

Resume:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    data = _generate_with_fallback(prompt, OrphanProofSchema, api_key=api_key)
    return data.get("suggestions", [])


def fallback_skill_roi(missing_skills: List[str]) -> list[dict]:
    """Deterministic offline fallback ROI estimates when Gemini is skipped or unavailable."""
    skills = [s.strip() for s in (missing_skills or []) if s and s.strip()]
    return [
        {
            "skill": skill,
            "estimated_hours": 15,
            "impact_weight": 5,
            "why_it_matters": "Baseline estimate: foundational competency for the target role.",
        }
        for skill in skills
    ]


def estimate_skill_roi(
    missing_skills: List[str],
    target_role: str,
    api_key: Optional[str] = None,
) -> list[dict]:
    """Estimate learning hours and role impact weight (1-10) for each missing skill."""
    skills = [s.strip() for s in (missing_skills or []) if s and s.strip()]
    if not skills:
        return []

    role_label = (target_role or "Target Technical Role").strip()
    skills_str = ", ".join(skills[:15])

    prompt = f"""You are a technical learning strategist.
For a candidate targeting the role "{role_label}", estimate realistic job-ready learning effort and hiring impact for each missing skill:
{skills_str}

Return a JSON object with "items" containing one object per listed skill:
- "skill": exact skill name from the list above
- "estimated_hours": realistic integer hours (between 5 and 80) to reach interview/job-ready proficiency
- "impact_weight": integer from 1 (nice-to-have) to 10 (critical hiring requirement for "{role_label}")
- "why_it_matters": 1 concise sentence explaining its impact for "{role_label}".

Do not use emojis anywhere.
"""
    try:
        data = _generate_with_fallback(prompt, SkillROISchema, api_key=api_key)
        items = data.get("items", [])
        if not items:
            return fallback_skill_roi(skills)
        # If generic Tier-3 fallback returned placeholder item, preserve actual missing skill names
        if len(items) == 1 and items[0].get("skill") == "Core Target Skill" and skills[0] != "Core Target Skill":
            return fallback_skill_roi(skills)
        normalized = []
        for item in items:
            normalized.append(
                {
                    "skill": item.get("skill", ""),
                    "estimated_hours": max(1, int(item.get("estimated_hours", 15))),
                    "impact_weight": min(10, max(1, int(item.get("impact_weight", 5)))),
                    "why_it_matters": item.get("why_it_matters", ""),
                }
            )
        return normalized
    except Exception:
        return fallback_skill_roi(skills)


def run_brutal_recruiter_audit(
    resume_text: str,
    target_role: str = "",
    api_key: Optional[str] = None,
) -> dict:
    """Perform a skeptical hiring-manager audit surfacing red flags and 3 trap interview questions."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required for the recruiter audit.")

    role_clause = (
        f'Target Role: "{target_role.strip()}". Evaluate role alignment strictly against this target.'
        if target_role and target_role.strip()
        else "No target role specified; evaluate general industry engineering/analytical hiring bar."
    )

    prompt = f"""You are a skeptical staff hiring manager and senior technical recruiter conducting a strict 6-second resume screen.
{role_clause}

Hunt aggressively for:
- Buzzword inflation or skills listed with zero project/experience proof
- Unquantified, vague claims ("worked on", "helped with", "responsible for")
- Formatting, density, chronology, or structural red flags
- Role mismatch or shallow project depth

Return a JSON object with:
1. "overall_verdict": strictly one of "Strong Pass", "Borderline", or "High Rejection Risk".
2. "six_second_impression": blunt, realistic 2-sentence reaction after a 6-second skim.
3. "red_flags": 3-6 specific red flag objects, each with:
   - "category": e.g. "Buzzword Inflation", "Vague Claim", "Missing Impact", "Role Mismatch", "Density/Structure"
   - "issue": clear statement of the flaw
   - "exact_quote_or_gap": exact phrase from the resume or specific omission that triggered the flag
   - "fix": concrete, actionable remediation
4. "trap_interview_questions": exactly 3 tough grilling questions an interviewer would ask to expose weak spots on this exact resume, each with:
   - "question": direct, pointed interview question
   - "what_interviewer_is_testing": the hidden skepticism or claim being stress-tested
   - "how_to_defend": concrete strategy and evidence the candidate should prepare to answer convincingly.

Do not use emojis anywhere.

Resume:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    return _generate_with_fallback(prompt, BrutalRecruiterSchema, api_key=api_key)


def generate_pivot_bridge(
    resume_text: str,
    extracted_skills: Optional[List[str]],
    target_role: str,
    api_key: Optional[str] = None,
) -> dict:
    """Map existing skills and projects into transferable bridges for any target pivot role."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required to build a pivot bridge.")
    if not target_role or not target_role.strip():
        raise ValueError("Target pivot role is required.")

    skills_str = ", ".join(extracted_skills) if extracted_skills else "Infer directly from resume."

    prompt = f"""You are an executive career transition strategist.
The candidate wants to pivot into the target role: "{target_role.strip()}".
Detected skills on resume: {skills_str}

Analyze the candidate's existing projects, coursework, and skills and translate them into credible transferable competencies for "{target_role.strip()}".

Return a JSON object with:
1. "pivot_feasibility_summary": 2-3 sentence honest assessment of the pivot path, strengths to leverage, and main framing gap.
2. "transferable_bridges": 3 to 4 mapping objects, each with:
   - "existing_project_or_skill": specific project, domain experience, or skill from the resume
   - "target_role_equivalent": the corresponding competency or workflow expected in "{target_role.strip()}"
   - "how_to_reframe_in_interview": exact framing language showing how to present this experience in interviews
3. "reframed_pitch": a polished, natural 3-sentence "Tell me about yourself" pivot pitch tailored to "{target_role.strip()}".

Do not use emojis anywhere.

Resume:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    return _generate_with_fallback(prompt, PivotBridgeSchema, api_key=api_key)


def fallback_proof_of_work_capstone(
    target_role: str,
    target_skills: List[str],
) -> dict:
    """Return a clean, schema-valid Proof-of-Work capstone using the top 3 target skills."""
    role_label = (target_role or "Software & Data Engineer").strip()
    cleaned_skills = [s.strip() for s in (target_skills or []) if s and s.strip()]
    top_skills = cleaned_skills[:3] if cleaned_skills else ["Python", "SQL", "Docker"]
    skills_joined = ", ".join(top_skills)
    primary_skill = top_skills[0]

    payload = {
        "project_title": f"{role_label} Proof-of-Work Pipeline ({skills_joined})",
        "problem_statement": (
            f"Hiring teams for {role_label} roles need verifiable evidence that candidates can apply {skills_joined} in production workflows rather than listing them in isolation. "
            f"Build an automated, benchmarked repository demonstrating end-to-end execution, testing, and reproducible deployment centered on {skills_joined}."
        ),
        "skills_proven": top_skills,
        "tech_stack": list(dict.fromkeys(top_skills + ["Git", "Pytest", "REST API"])),
        "acceptance_criteria": [
            f"Implement a working end-to-end module using {primary_skill} with input validation and structured JSON output.",
            f"Add an automated test suite verifying core edge cases across {skills_joined} with 100% passing CI checks.",
            "Publish reproducible setup instructions and measured latency or accuracy benchmarks in the repository README.",
        ],
        "github_readme_outline": [
            "1. Problem Context & Architecture Diagram",
            "2. Quickstart Setup & Reproducible Environment Commands",
            "3. Verification Benchmarks & Test Coverage Results",
            "4. Engineering Trade-offs & Production Scaling Notes",
        ],
        "resume_proof_bullet": (
            f"Engineered a reproducible {role_label} proof-of-work service integrating {skills_joined}, "
            "achieving [<150ms] p95 execution latency and [95%+] automated test coverage."
        ),
        "interview_defense_tip": (
            f"Walk the interviewer directly through your benchmark methodology and failure-handling design in {primary_skill}, "
            "and explain one concrete trade-off you measured in the repository README."
        ),
    }
    return ProofOfWorkCapstone.model_validate(payload).model_dump()


def generate_proof_of_work_capstone(
    target_role: str,
    target_skills: List[str],
    resume_text: str,
    api_key: Optional[str] = None,
) -> dict:
    """Generate a verifiable Proof-of-Work capstone and resume proof bullet for missing/orphan skills."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required to generate a Proof-of-Work capstone.")

    role_label = (target_role or "Target Technical Role").strip()
    cleaned_skills = [s.strip() for s in (target_skills or []) if s and s.strip()]
    if not cleaned_skills:
        cleaned_skills = ["Python", "SQL", "Docker"]
    selected_skills = cleaned_skills[:5]
    skills_str = ", ".join(selected_skills)

    prompt = f"""You are a principal engineering mentor designing a verifiable Proof-of-Work portfolio project.
Target Role: "{role_label}"
Skills to Prove (currently missing or listed without project evidence): {skills_str}

Design a focused, weekend-to-1-week GitHub-ready Proof-of-Work Capstone tailored to the candidate's background below so they can convert these skills into verified proof.

Return a JSON object with:
- "project_title": concrete, portfolio-ready title
- "problem_statement": 2-sentence real-world industry scenario
- "skills_proven": exact subset of [{skills_str}] that this project validates
- "tech_stack": 4-6 specific tools/libraries to use
- "acceptance_criteria": exactly 3 measurable, binary pass/fail engineering milestones
- "github_readme_outline": exactly 4 concrete sections for the repo README so recruiters can verify the work in 30 seconds
- "resume_proof_bullet": a strong, action-verb-led, metric-ready resume bullet (using [X%] placeholders where needed) converting these skills into verified proof
- "interview_defense_tip": 1-2 sentences on how to defend this project if a recruiter asks a tough skepticism question.

Do not use emojis anywhere.

Resume Context:
\"\"\"{resume_text[:MAX_RESUME_CHARS]}\"\"\"
"""
    try:
        result = _generate_with_fallback(prompt, ProofOfWorkCapstone, api_key=api_key)
        # If Tier-3 generic fallback ran without role/skill context, specialize with target_role & target_skills
        if result.get("project_title", "").startswith("Target Role Proof-of-Work Pipeline"):
            return fallback_proof_of_work_capstone(role_label, selected_skills)
        return result
    except Exception:
        return fallback_proof_of_work_capstone(role_label, selected_skills)
