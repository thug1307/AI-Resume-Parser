
import os
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from resume_reader import read_resume
import json

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


class Education(BaseModel):
    degree: str
    institution: str
    graduation_year: int
    cgpa: float | None = None


class Experience(BaseModel):
    company: str
    role: str
    duration: str
    description: str


class Project(BaseModel):
    name: str
    technology: str
    description: list[str]
    status: str


class TechnicalSkills(BaseModel):
    programming_languages: list[str]
    computer_science_concepts: list[str]
    databases: list[str]
    tools: list[str]


class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    education: list[Education] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    technical_skills: TechnicalSkills = Field(
        default_factory=lambda: TechnicalSkills(
            programming_languages=[],
            computer_science_concepts=[],
            databases=[],
            tools=[]
        )
    )
    projects: list[Project] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


system_prompt = """
You are an expert resume parser.

Your task is to extract information from resumes accurately.

Follow these rules:
1. Extract only information explicitly mentioned in the resume.
2. Do not invent or assume missing information.
3. If information is unavailable, return null for optional fields.
4. Extract all relevant skills, education, experience and projects.
5. Return only valid JSON.
6. Do not include Markdown code fences or any additional explanation.
"""


def parse_resume(file_path):

    resume_text = read_resume(file_path)

    user_prompt = f"""
Extract candidate information from the following resume:
{resume_text}
"""

    message_system = {
        "role": "system",
        "content": system_prompt
    }

    message_user = {
        "role": "user",
        "content": user_prompt
    }

    messages = [message_system, message_user]

    schema = Resume.model_json_schema()

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "resume_schema",
                "schema": schema
            }
        }
    )

    result = response.choices[0].message.content
    data = json.loads(result)

    resume = Resume(**data)

    return resume


candidate = parse_resume("resumes/Arvindh_Shivakumar_Resume.pdf")

print(candidate.name)
print(candidate.education)




