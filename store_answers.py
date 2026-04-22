import sys
import os
import json
import psycopg2
import re
from app_db_config import DB_CONFIG

INPUT_FILE = "digitized_answers.json"

def normalize_label(label):
    if not label: return ""
    # Remove Section/Part headers which are common noise
    label = re.sub(r'(?i)part[-\s][abc]', '', str(label))
    label = re.sub(r'(?i)section[-\s][abc]', '', str(label))
    # Remove all non-alphanumeric characters for clean comparison
    return re.sub(r'[^a-zA-Z0-9]', '', str(label).lower())

def extract_primary_number(label):
    """Extract first digit-sequence from a label (e.g. 'Part-A 4' -> '4')"""
    match = re.search(r'\d+', str(label))
    return match.group(0) if match else ""

def automate_storage(digitized_json_path=INPUT_FILE, target_rrn=None, target_exam_id=None, target_c_id=None):
    if not os.path.exists(digitized_json_path):
        print(f"Error: {digitized_json_path} not found.")
        return False

    with open(digitized_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    conn = psycopg2.connect(**DB_CONFIG)
    cursor = conn.cursor()

    if not target_c_id:
        cursor.execute("SELECT c_id FROM course LIMIT 1;")
        c_id = cursor.fetchone()[0]
    else:
        c_id = target_c_id

    if not target_exam_id:
        cursor.execute("SELECT exam_id FROM exam LIMIT 1;")
        exam_id = cursor.fetchone()[0]
    else:
        exam_id = target_exam_id

    rrn = target_rrn if target_rrn else (sys.argv[1] if len(sys.argv) > 1 else "2026CS001")

    print(f"Ingesting into Course: {c_id}, Exam: {exam_id}, Student: {rrn}")

    # Clear previous answers
    cursor.execute("DELETE FROM answers WHERE rrn = %s AND exam_id = %s;", (rrn, exam_id))

    # Fetch DB Question Labels
    cursor.execute("SELECT q_no FROM questions WHERE exam_id = %s", (exam_id,))
    db_labels = [r[0] for r in cursor.fetchall()]
    norm_db_map = {normalize_label(l): l for l in db_labels}

    print(f"Valid DB Questions: {db_labels}")

    stored_count = 0
    # The JSON data can be a list of page objects or just a dict
    pages = data if isinstance(data, list) else [data]

    for page in pages:
        for ans in page.get('answers', []):
            q_label = str(ans.get('question_label', '')).strip()
            sub_q = str(ans.get('sub_question', '') or '').strip()
            text = ans.get('answer_text', '').strip()
            
            if not text: continue
            
            raw_full = f"{q_label} {sub_q}".strip()
            norm_full = normalize_label(raw_full)
            match = None
            
            # --- Tiered Matching Strategy ---
            
            # 1. Exact or Prefix Match (e.g. "6.a(i)" matches "6.a (i)")
            if norm_full in norm_db_map:
                match = norm_db_map[norm_full]
            
            # 2. Number + Sub-Part Strategy (e.g. "6" and "ii" matches "6.a (ii)")
            if not match:
                for db_l in db_labels:
                    norm_db = normalize_label(db_l)
                    # Does the student's normalized label exist within the DB label?
                    if norm_db in norm_full or (norm_full and norm_full in norm_db):
                        match = db_l
                        break
            
            # 3. Numeric Extraction Fallback (e.g. "Part-A 1" -> "1")
            if not match:
                num_only = extract_primary_number(raw_full)
                # If we extract "6", check if "6" is in DB labels
                if num_only in db_labels:
                    match = num_only
                # If not "6", but maybe "6.a" exists
                elif num_only:
                    for db_l in db_labels:
                        if db_l.startswith(num_only):
                            match = db_l
                            break

            if match:
                print(f"   [OK] Matched: '{raw_full}' => DB Q{match}")
                try:
                    cursor.execute("SELECT id, answer FROM answers WHERE rrn = %s AND q_no = %s AND exam_id = %s", (rrn, match, exam_id))
                    existing = cursor.fetchone()
                    if existing:
                        # Append to existing answer (for multi-page answers)
                        new_text = existing[1] + " " + text
                        cursor.execute("UPDATE answers SET answer = %s WHERE id = %s", (new_text, existing[0]))
                        print(f"     (Appended to existing Q{match})")
                    else:
                        # First time for this question
                        cursor.execute("""
                            INSERT INTO answers (c_id, exam_id, rrn, q_no, answer) 
                            VALUES (%s, %s, %s, %s, %s)
                        """, (c_id, exam_id, rrn, match, text))
                        stored_count += 1
                except Exception as e:
                    print(f"   -> DB Error: {e}")
                    conn.rollback()
            else:
                print(f"   [FAIL] No match found for '{raw_full}'")

    conn.commit()
    
    # Final count check for the user
    cursor.execute("SELECT COUNT(*) FROM answers WHERE rrn = %s AND exam_id = %s", (rrn, exam_id))
    final_count = cursor.fetchone()[0]
    
    conn.close()
    print(f"\n--- Ingestion Complete ---")
    print(f"Unique Questions Stored: {final_count} / {len(db_labels)}")
    print(f"Total Segments Handled: {stored_count}")
    return True

if __name__ == "__main__":
    automate_storage()
