
import os
import json
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from resume_parser import parse_resume

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


class JobDescription(BaseModel):
    title: str
    education: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    min_experience: float | None = None
    responsibilities: list[str] = Field(default_factory=list)


class ProjectEvaluation(BaseModel):
    relevance: int = Field(ge=0, le=100)
    technical_depth: int = Field(ge=0, le=100)
    implementation: int = Field(ge=0, le=100)
    completion: int = Field(ge=0, le=100)
    explanation: str


def calculate_project_score(evaluation):
    score = (
        evaluation.relevance * 0.30 +
        evaluation.technical_depth * 0.25 +
        evaluation.implementation * 0.30 +
        evaluation.completion * 0.15
    )

    return score


jd_text = """
Do you want to solve real customer problems through innovative technology? Do you enjoy working on scalable services in a collaborative team environment? Do you want to see your code directly impact millions of customers worldwide?

At Amazon, we hire the best minds in technology to innovate and build on behalf of our customers. Customer obsession is part of our company DNA, which has made us one of the world's most beloved brands.

Our Software Development Engineers (SDEs) use modern technology to solve complex problems while seeing their work's impact first-hand. The challenges SDEs solve at Amazon are meaningful and influence millions of customers, sellers, and products globally. We seek individuals passionate about creating new products, features, and services while managing ambiguity in an environment where development cycles are measured in weeks, not years.

At Amazon, we believe in ownership at every level. As an SDE-I, you'll own the entire lifecycle of your code - from design through deployment and ongoing operations. This ownership mindset, combined with our commitment to operational excellence, ensures we deliver the highest quality solutions for our customers.

We're looking for curious minds who think big and want to define tomorrow's technology. At Amazon, you'll grow into the high-impact engineer you know you can be, supported by a culture of learning and mentorship. Every day brings exciting new challenges and opportunities for personal growth.
Key job responsibilities
• Collaborate and communicate effectively with experienced cross-disciplinary Amazonians to design, build, and operate innovative products and services that delight our customers, while participating in technical discussions to drive solutions forward.
• Design and develop scalable solutions using cloud-native architectures and microservices in a large distributed computing environment.
• Participate in code reviews and contribute to technical documentation.
• Build and maintain resilient distributed systems that are scalable, fault-tolerant, and cost-effective.
• Leverage and contribute to the development of GenAI and AI-powered tools to enhance development productivity while staying current with emerging technologies.
• Write clean, maintainable code following best practices and design patterns.
• Work in an agile environment practicing CI/CD principles while participating in operational responsibilities including on-call duties.
• Demonstrate operational excellence through monitoring, troubleshooting, and resolving production issues.
Basic Qualifications
- Experience with at least one general-purpose programming language such as Java, Python, C++, C#, Go, Rust, or TypeScript
- Experience with data structure implementation, basic algorithm development, and/or object-oriented design principles
- Currently has, or is in the process of obtaining a bachelor’s degree in Computer Science, Computer Engineering, Data Science, Information Systems, or related STEM fields
- Must be 18 years of age of older
Preferred Qualifications
- Experience from previous technical internship(s) or demonstrated project experience
- Experience with one or more of the following: AI tools for development productivity, Cloud platforms (preferably AWS), Database systems (SQL and NoSQL), Contributing to open-source projects, Version control systems, Debugging and troubleshooting complex systems
- Demonstrated ability to learn and adapt to new technologies quickly
- Basic understanding of software development lifecycle (SDLC)
- Strong problem-solving and analytical skills
- Excellent written and verbal communication skills
"""



system_prompt = """
You are an expert Job Description parser.

Extract job requirements accurately from the given job description.

Follow these rules:

1. Extract only information explicitly mentioned.
2. Do not invent or assume requirements.
3. Separate mandatory requirements from preferred qualifications.
4. Extract skills as short, individual, standardized terms.
5. Do not return long sentences or explanations as skills.
6. Separate individual technologies when multiple are mentioned.
7. Preserve alternative requirements. For example, if a job accepts
   Java OR Python OR C++, represent those as acceptable alternatives.
8. Extract educational qualifications as concise degree fields.
9. Extract key job responsibilities.
10. If minimum years of experience are not explicitly mentioned,
    return null.
11. If a category has no information, return an empty list.
12. Return only valid JSON matching the provided schema.
"""



def parse_jd(jd_text):

    message_system = {
        "role": "system",
        "content": system_prompt
    }

    user_prompt = f"""
Extract the job requirements from the following job description:
{jd_text}
"""

    message_user = {
        "role": "user",
        "content": user_prompt
    }

    messages = [message_system, message_user]

    schema = JobDescription.model_json_schema()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "job_description_schema",
                "schema": schema
            }
        }
    )

    result = response.choices[0].message.content
    data = json.loads(result)

    jd = JobDescription(**data)

    return jd


jd = parse_jd(jd_text)



def compare_skills(required_skills, candidate_skills):
    matched = []
    missing = []

    candidate_skills = [
        skill.lower().strip() for skill in candidate_skills
    ]

    for skill in required_skills:
        skill = skill.lower().strip()

        if any(
            skill == candidate or
            skill in candidate or
            candidate in skill
            for candidate in candidate_skills
        ):
            matched.append(skill)
        else:
            missing.append(skill)

    return matched, missing


def calculate_match_percentage(matched, required_skills):
    if not required_skills:
        return 0.0
    return (len(matched) / len(required_skills)) * 100


def match_required_skills(required_skills, candidate_skills):
    matched, missing = compare_skills(required_skills, candidate_skills)

    percentage = calculate_match_percentage(matched, required_skills)

    return {
        "matched": matched,
        "missing": missing,
        "percentage": percentage
    }


def match_preferred_skills(preferred_skills, candidate_skills):
    matched, missing = compare_skills(preferred_skills, candidate_skills)

    percentage = calculate_match_percentage(matched, preferred_skills)

    return {
        "matched": matched,
        "missing": missing,
        "percentage": percentage
    }



def match_education(jd_education, candidate_education):
    matched = []
    missing = []

    accepted_fields = [
        "computer science",
        "computer engineering",
        "data science",
        "information systems"
    ]

    for candidate in candidate_education:
        candidate = candidate.lower()

        if any(field in candidate for field in accepted_fields):
            matched.append(candidate)
            break

    if not matched:
        missing = jd_education

    percentage = 100.0 if matched else 0.0

    return {
        "matched": matched,
        "missing": missing,
        "percentage": percentage
    }

evaluation_system_prompt = """
You are an expert technical recruiter evaluating candidates for a software engineering role.

Your task is to evaluate the candidate's professional experience and projects against the given job requirements.

Evaluate using the following criteria:

1. Relevance (0-100):
   How relevant are the candidate's experience and projects to the job responsibilities and preferred skills?

2. Technical Depth (0-100):
   Evaluate the technical concepts, technologies, and complexity demonstrated.

3. Implementation (0-100):
   Evaluate what the candidate has actually built or implemented.

4. Completion (0-100):
   Evaluate how much of the project or work has been completed.

Follow these rules strictly:

1. Evaluate only information explicitly provided in the candidate's resume.
2. Never invent or assume skills, experience, or implemented features.
3. Do not penalize candidates simply for having no professional experience.
4. Relevant projects can demonstrate practical experience.
5. In-progress projects can receive credit based on their demonstrated implementation.
6. Do not assume planned features have already been implemented.
7. Evaluate project quality and relevance rather than simply counting projects.
8. If information is insufficient, do not assume positive or negative evidence.
9. Provide a clear explanation supporting your evaluation.
10. Return only valid JSON matching the provided schema.
11. Do not award credit for a skill or ability merely because it
    is commonly associated with the technologies used in a project.
    Only award credit when the resume explicitly demonstrates it.
12. Do not award points for debugging, communication, or other
    abilities unless the resume explicitly provides evidence.
"""


def evaluate_experience_and_projects(candidate, jd):

    candidate_projects = json.dumps(
        [project.model_dump() for project in candidate.projects],
        indent=2
    )

    candidate_experience = json.dumps(
        [experience.model_dump() for experience in candidate.experience],
        indent=2
    )

    jd_preferred_skills = json.dumps(
        jd.preferred_skills,
        indent=2
    )

    jd_responsibilities = json.dumps(
        jd.responsibilities,
        indent=2
    )

    user_prompt = f"""
Evaluate the candidate's experience and projects against the job requirements.

CANDIDATE EXPERIENCE:
{candidate_experience}

CANDIDATE PROJECTS:
{candidate_projects}

JOB PREFERRED SKILLS:
{jd_preferred_skills}

JOB RESPONSIBILITIES:
{jd_responsibilities}
"""

    message_system = {
        "role": "system",
        "content": evaluation_system_prompt
    }

    message_user = {
        "role": "user",
        "content": user_prompt
    }

    messages = [message_system, message_user]

    schema = ProjectEvaluation.model_json_schema()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "project_evaluation_schema",
                "schema": schema
            }
        }
    )

    result = response.choices[0].message.content
    data = json.loads(result)

    evaluation = ProjectEvaluation(**data)

    score = calculate_project_score(evaluation)

    return {
        "evaluation": evaluation,
        "project_score": score
    }



def calculate_final_score(required_score, preferred_score, education_score, project_score):
    final_score = (
        required_score * 0.5 +
        preferred_score * 0.15 +
        education_score * 0.10 +
        project_score * 0.25
    )

    return final_score


def extract_candidate_skills(candidate):
    skills = candidate.technical_skills

    candidate_skills = (
        skills.programming_languages +
        skills.computer_science_concepts +
        skills.databases +
        skills.tools
    )

    return candidate_skills


candidate = parse_resume("resumes/Arvindh_Shivakumar_Resume.pdf")

print("\nCANDIDATE:")
print(candidate.name)


candidate_skills = extract_candidate_skills(candidate)

print("\nCANDIDATE SKILLS:")
print(candidate_skills)


required_result = match_required_skills(
    jd.required_skills,
    candidate_skills
)

preferred_result = match_preferred_skills(
    jd.preferred_skills,
    candidate_skills
)


candidate_education = [
    education.degree for education in candidate.education
]

education_result = match_education(
    jd.education,
    candidate_education
)


project_result = evaluate_experience_and_projects(candidate, jd)


print("\nREQUIRED SKILLS:")
print(required_result)

print("\nPREFERRED SKILLS:")
print(preferred_result)

print("\nEDUCATION:")
print(education_result)

print("\nPROJECT EVALUATION:")
print(project_result["evaluation"])

print("\nPROJECT SCORE:")
print(project_result["project_score"])


final_score = calculate_final_score(
    required_result["percentage"],
    preferred_result["percentage"],
    education_result["percentage"],
    project_result["project_score"]
)

print("\nFINAL RESUME MATCH SCORE:")
print(round(final_score, 2), "%")
