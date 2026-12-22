import os 
import streamlit as st
import json
from typing import Union
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

class ResumeSchema(BaseModel):
    name: str = Field(description="Full name of the candidate, or 'not_available' if missing.")
    email: str = Field(description="Email address of the candidate, or 'not_available' if missing.")
    phone: str = Field(description="Phone number of the candidate, or 'not_available' if missing.")
    skills: list[str] = Field(description="List of technical and professional skills explicitly mentioned. Empty list [] if none.")
    total_experience_years: Union[float, int, str] = Field(description="Total years of work experience as a number (e.g., 5 or 2.5), or 'not_available' if no experience is mentioned.")

SYSTEM_INSTRUCTION = """
You are a precise Resume Information Extractor.
Extract candidate details from the provided raw resume text into the required JSON structure.

STRICT RULES:
1. Extract ONLY information explicitly stated in the text. Do NOT infer, guess, or hallucinate missing details.
2. If 'name', 'email', or 'phone' is missing, return the exact string "not_available".
3. If no work experience or duration is mentioned, return the exact string "not_available" for 'total_experience_years'.
4. If experience is mentioned, extract the numeric total years (e.g., 5).
5. Extract 'skills' as an array of strings. If no skills are mentioned, return [].
"""

def extract_resume_info(raw_resume_text: str) -> dict:
    api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key.strip())
    response = client.models.generate_content(
        model="gemini-3.5-flash", 
        
        
 
        contents=f"Extract information from this resume:\n\n{raw_resume_text}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=ResumeSchema,
            temperature=0.0,
        ),
    )
    return json.loads(response.text)
    
