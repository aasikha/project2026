from google import genai
from google.genai import types
import os
import json
import time

# Using your provided key and logic
API_KEY = "AIzaSyBeWuI_kxCqj0CvEtT5ht_FrEpkN7WN0Ro" 
client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3-flash-preview"
OUTPUT_JSON = "digitized_answers.json"

def digitize_to_json(file_path):
    print(f"--- Starting Smart Digitizer (Gemini) for: {file_path} ---")
    
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return None

    with open(file_path, "rb") as f:
        pdf_bytes = f.read()

    instructions = """
    You are an AI Data Extraction Assistant. 
    Analyze the handwriting in this exam answer booklet.
    
    STRICT LABEL AUTHORITY:
    1. The handwritten number in the margin/header is the PRIMARY TRUTH.
    2. Support all "Styles": "7) a", "7.a", "(7) (i)", "Q7 a", "7 a(i)". 
       - Always extract the Main Number (e.g., "7") into 'question_label'.
       - Always extract the Part (e.g., "a" or "i") into 'sub_question'.
    3. DO NOT change the number if the student writes the wrong one. If they label an RPC answer as "6", you MUST store it as "6". (A manual teacher would follow the student's label).
    4. TOPIC CHECK: Use technical topics ONLY to confirm ambiguous handwriting or to assign a label if the student completely forgot to write one.
    
    Rules:
    - Verbatim transcription. Never summarize.
    - If an answer continues, use the exact same label on every page.
    - Ignore section headers like "Part-A/B/C" unless a specific number is missing near them.
    
    Output Format (Strict JSON Array):
    [
      {
        "page_number": 1,
        "answers": [
          { "question_label": "7", "sub_question": "a (i)", "answer_text": "verbatim text..." }
        ]
      }
    ]
    """

    max_retries = 3
    for attempt in range(max_retries):
        try:
            print(f"Gemini is analyzing (Attempt {attempt+1}/{max_retries})...")
            
            response = client.models.generate_content(
                model=MODEL_NAME, 
                contents=[
                    types.Part.from_bytes(data=pdf_bytes, mime_type='application/pdf'),
                    instructions
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )
            # This returns the raw JSON string
            return response.text

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                wait_time = 60
                print(f"Quota Exceeded (429). Cooling down for {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                print(f"API Error: {error_msg}")
                return None
    
    return None

if __name__ == "__main__":
    # Test stub
    res = digitize_to_json("student_answer_script.pdf")
    if res:
        with open(OUTPUT_JSON, "w") as f:
            f.write(res)
