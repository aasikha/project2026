import psycopg2
import os
import json
import time
import random
import google.generativeai as genai

# Configuration
API_KEY_GEMINI = "AIzaSyBeWuI_kxCqj0CvEtT5ht_FrEpkN7WN0Ro" 
MODEL_NAME = "gemini-3-flash-preview" 
INPUT_PDF = "Question paper - new.pdf"

from app_db_config import DB_CONFIG

# Configure Gemini
genai.configure(api_key=API_KEY_GEMINI)

def get_or_create_course(cursor, conn, c_name, c_code):
    if not c_code:
        c_code = "UNKNOWN"
    if not c_name:
        c_name = "General"
    
    cursor.execute("SELECT c_id FROM course WHERE c_id = %s", (c_code,))
    res = cursor.fetchone()
    if res:
        return res[0]
    else:
        cursor.execute("INSERT INTO course (c_id, course_name) VALUES (%s, %s) RETURNING c_id", (c_code, c_name))
        conn.commit()
        return cursor.fetchone()[0]

def get_or_create_exam(cursor, conn, e_type, c_id, file_path=None, total_marks=None):
    if not e_type: 
        e_type = "Assessment"
    
    cursor.execute("SELECT exam_id FROM exam WHERE exam_type = %s AND c_id = %s", (e_type, c_id))
    res = cursor.fetchone()
    if res:
        exam_id = res[0]
        update_query = "UPDATE exam SET "
        updates = []
        params = []
        if file_path:
            updates.append("file_path = %s")
            params.append(file_path)
        if total_marks:
            updates.append("total_marks = %s")
            params.append(total_marks)
        if updates:
            update_query += ", ".join(updates) + " WHERE exam_id = %s"
            params.append(exam_id)
            cursor.execute(update_query, tuple(params))
        conn.commit()
        return exam_id
    
    cursor.execute(
        "INSERT INTO exam (exam_type, c_id, file_path, total_marks) VALUES (%s, %s, %s, %s) RETURNING exam_id",
        (e_type, c_id, file_path, total_marks)
    )
    conn.commit()
    return cursor.fetchone()[0]

def parse_and_store(pdf_path=INPUT_PDF, target_c_id=None, target_exam_type=None, target_total_marks=None):
    print(f"--- Smart Question Paper Parser (Gemini Version) ---", flush=True)
    
    if not os.path.exists(pdf_path):
        print(f"File '{pdf_path}' not found.")
        return False

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    
    instructions = """
    You are an Exam Question Extractor.
    Analyze the provided question paper PDF directly.
    EXTRACT ALL QUESTIONS from the paper.
    
    Output Format (Strict JSON Object):
    {
      "course_name": "Name",
      "course_code": "CS101",
      "exam_type": "Mid-Term",
      "questions": [
        {
          "question_label": "1",
          "question_text": "The extracted text of the question...",
          "max_marks": 5,
          "q_type": "Concept"
        }
      ]
    }
    
    STRICT RULES:
    1. QUESTION LABELS: Use ONLY the number or alphanumerical label (e.g., "1", "7a", "2b").
    2. NO SECTION HEADERS: DO NOT include "Part A", "Part B", "Section I", "Unit 1" etc. in the 'question_label'.
    3. TYPE: q_type can be: "Concept", "Math", "Visual_Data", "Theory"
    4. ACCURACY: Extract ALL questions. If sub-parts (a, b) have individual marks, treat them as separate entries.
    5. TEXT: Capture exact text, preserving technical notation.
    """
    
    model = genai.GenerativeModel(MODEL_NAME)
    parsed_data = None
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            print(f"Gemini is analyzing (Attempt {attempt+1}/{max_retries})...")
            
            response = model.generate_content(
                [
                    {"mime_type": "application/pdf", "data": pdf_bytes},
                    instructions
                ],
                generation_config={"response_mime_type": "application/json"}
            )
            
            if response.text:
                parsed_data = json.loads(response.text)
                break
            else:
                print("Empty response from model. Retrying...", flush=True)

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                wait_time = 60 + random.uniform(5, 10)
                print(f"Quota Exceeded. Cooling down for {int(wait_time)}s...", flush=True)
                time.sleep(wait_time)
            else:
                print(f"Gemini API Error: {e}")
                time.sleep(5)
                continue

    if not parsed_data:
        print("Failed after multiple attempts. Check Gemini API status.")
        return False
        
    extracted_course = parsed_data.get("course_name", "Unknown Course")
    extracted_code = parsed_data.get("course_code", "GEN000")
    exam_type_to_use = target_exam_type if target_exam_type else parsed_data.get("exam_type", "Unknown Exam")
    questions_list = parsed_data.get("questions", [])

    print(f"Extracted {len(questions_list)} questions.")

    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        c_id = target_c_id if target_c_id else get_or_create_course(cursor, conn, extracted_course, extracted_code) 
        exam_id = get_or_create_exam(cursor, conn, exam_type_to_use, c_id, file_path=pdf_path, total_marks=target_total_marks)

        print(f"Clearing old questions for exam {exam_id}...", flush=True)
        cursor.execute("DELETE FROM questions WHERE exam_id = %s AND c_id = %s;", (exam_id, c_id))
        conn.commit()

        sql = """
        INSERT INTO questions (c_id, exam_id, q_no, max_marks, question, q_type) 
        VALUES (%s, %s, %s, %s, %s, %s)
        """
        
        for q in questions_list:
            cursor.execute(sql, (
                c_id,
                exam_id,
                q.get('question_label', '0'),
                q.get('max_marks', 0),
                q.get('question_text', ''),
                q.get('q_type', 'Concept')
            ))
            
        conn.commit()
        print(f"Successfully stored {len(questions_list)} questions with classification into PostgreSQL!", flush=True)
        return exam_id

    except Exception as e:
        print(f"Database Error: {e}")
        return False
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    parse_and_store()