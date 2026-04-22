import os
import json
import psycopg2
import psycopg2.extras
import fitz  # PyMuPDF
import requests
import time
from groq import Groq
from app_db_config import DB_CONFIG

from dotenv import load_dotenv

load_dotenv()

# Configuration (HYBRID MODE: Groq for speed, Ollama for backup)
USE_GROQ = True # Set to False if you want strictly offline
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "phi3" 
OLLAMA_TIMEOUT = 300 


def get_db_connection():
    return psycopg2.connect(**DB_CONFIG)


def extract_text_from_pdf(pdf_path):
    """Extracts all text from the PDF to serve as context for 'visual' questions."""
    text = ""
    if not os.path.exists(pdf_path):
        return ""
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF context: {e}")
    return text


# ──────────────────────────────────────────────────────────────────────────────
# DETERMINISTIC KEYWORD RETRIEVAL FROM KNOWLEDGE BASE
# ──────────────────────────────────────────────────────────────────────────────
# WHY deterministic retrieval instead of LLM-generated keywords?
#   1. Reproducibility — Same question always yields the same keywords
#   2. Explainability — Every keyword traces back to a named concept in knowledge.json
#   3. Fairness — All students evaluated against the exact same keyword set
#   4. Viva-safety — You can explain: "keyword X came from concept Y in knowledge base"
# ──────────────────────────────────────────────────────────────────────────────

def retrieve_keywords_from_knowledge(question_text, knowledge_base):
    """
    More flexible keyword retrieval: Lower threshold and better noise filtering.
    """
    if not knowledge_base:
        return []

    # 1. CLEAN the question: Remove generic noise
    noise_phrases = [
        "in distributed system", "of distributed system", "distributed systems",
        "distributed system", "explain the", "discuss the", "what is the", "role of",
        "diagrammatically", "show", "neat", "diagram", "with neat", "implementation",
        "mechanism", "centralized" # Centralized is often a concept, but let's see
    ]
    query = question_text.lower()
    for phrase in noise_phrases:
        query = query.replace(phrase, " ")
    
    # 2. Extract keywords from the cleaned query
    stoplist = {'explain', 'discuss', 'describe', 'summarize', 'differentiate', 'what', 'why', 'how', 'various', 'show', 'neat'}
    query_words = set(w for w in ''.join(c for c in query if c.isalnum() or c==' ').split() 
                     if len(w) > 2 and w not in stoplist)

    # 3. Score concepts
    scored_concepts = []
    for name, data in knowledge_base.items():
        score = 0
        norm_name = name.lower()
        
        # Avoid the "General Distributed System" trap
        if (norm_name == "distributed system" or norm_name == "system") and len(query_words) > 0:
            continue 

        # Strongest match: Specific term exists in question OR vice-versa
        if norm_name in question_text.lower() or question_text.lower() in norm_name:
            score += 25 
        
        # Word overlap
        name_words = set(norm_name.split())
        overlap = query_words & name_words
        score += len(overlap) * 5
        
        # Keyword context overlap
        kb_keywords = set(kw.lower() for kw in data.get("keywords", []))
        score += len(query_words & kb_keywords) * 2

        # LOWER THRESHOLD: 4 instead of 6
        if score >= 4: 
            scored_concepts.append((name, score, data.get("keywords", [])))

    # 4. Sort and merge
    scored_concepts.sort(key=lambda x: x[1], reverse=True)
    top_concepts = scored_concepts[:3]

    merged_keywords = []
    seen = set()
    for name, score, keywords in top_concepts:
        # Take up to 10 best keywords per top concept for better coverage
        for kw in keywords[:10]:
            if kw.lower() not in seen:
                merged_keywords.append(kw)
                seen.add(kw.lower())

    return merged_keywords[:15] # Final cap to 15 strongest keywords


def get_relevant_concepts_context(question_text, knowledge_base, top_n=10):
    """
    Returns a smaller subset of the knowledge base containing only the most
    relevant concepts for the current question. 
    Reduces context size from 50k+ tokens to ~2k tokens.
    """
    if not knowledge_base:
        return {}
    
    # Simple scoring (same logic as keyword retrieval)
    question_words = set(''.join(c for c in w if c.isalnum()).lower() 
                        for w in question_text.split() if len(w) > 2)
    
    scored = []
    for name, data in knowledge_base.items():
        score = 0
        name_words = set(name.lower().split())
        score += len(question_words & name_words) * 5 # High weight for name match
        
        kb_keywords = set(kw.lower() for kw in data.get("keywords", []))
        score += len(question_words & kb_keywords) * 2
        
        if score > 0:
            scored.append((name, score))
    
    # Sort and take top N
    scored.sort(key=lambda x: x[1], reverse=True)
    relevant_names = [x[0] for x in scored[:top_n]]
    
    return {name: knowledge_base[name] for name in relevant_names}


def generate_answer_with_groq(question_text, context_str):
    """
    Uses Groq for lightning-fast answer generation.
    """
    print(f"  Generating answer via Groq: {question_text[:50]}...")
    client = Groq(api_key=GROQ_API_KEY)
    
    prompt = f"""You are a computer science professor. Answer based on the context.
    
    Context: {context_str}
    Question: {question_text}
    
    Output Format (JSON ONLY):
    {{
      "explanation": "Brief logic.",
      "final_answer": "Complete academic answer text."
    }}"""

    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"    Groq Error: {e}")
        return None


def generate_answer_with_ollama(question_text, question_type, context_data):
    """
    Uses local Ollama LLM as a BACKUP or OFFLINE option.
    """
    print(f"  Generating answer via Ollama ({question_type}): {question_text[:50]}...")

    # Prepare context
    if isinstance(context_data, dict) or isinstance(context_data, list):
        context_str = f"Reference Knowledge:\n{json.dumps(context_data)[:8000]}"
    else:
        context_str = f"Exam Paper Content:\n{str(context_data)[:8000]}"

    prompt = f"""You are a professor. Provide a concise, academic answer based on the context.
    
    Context: {context_str}
    Question: {question_text}
    
    Output Format (JSON ONLY):
    {{
      "explanation": "Brief logic of the answer.",
      "final_answer": "The detailed academic answer text."
    }}"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_ctx": 8192}
    }

    try:
        response = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=OLLAMA_TIMEOUT)
        if response.status_code == 200:
            return response.json().get("response")
        else:
            print(f"    Ollama Error: {response.status_code}. Is the model '{OLLAMA_MODEL}' pulled?")
            return None
    except Exception as e:
        print(f"    Connection Error: {e}. Is Ollama running (check system tray)?")
        return None


def generate_anskey_for_exam(exam_id=None, paper_path=None):
    """
    Core logic to generate answer keys and keywords for a specific exam or all pending ones.
    If exam_id is provided, only processes that exam.
    If paper_path is provided, uses that specific PDF for context (Visual/Math).
    """
    print("=" * 60)
    print(f"  Answer Key Generator (Exams: {exam_id if exam_id else 'ALL'})")
    print("=" * 60)

    conn = get_db_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor if hasattr(psycopg2.extras, 'RealDictCursor') else None)

    # ──── Load Knowledge Base ────
    knowledge_base = {}
    if os.path.exists("knowledge.json"):
        with open("knowledge.json", "r", encoding="utf-8") as f:
            knowledge_base = json.load(f)
        print(f"OK: Loaded knowledge.json -> {len(knowledge_base)} concepts")
    else:
        print("WARN: knowledge.json not found!")

    # ──── Load Paper Context ────
    paper_text = ""
    if paper_path and os.path.exists(paper_path):
        paper_text = extract_text_from_pdf(paper_path)
        print(f"OK: Loaded paper context ({len(paper_text)} chars)")

    try:
        # Fetch questions
        if exam_id:
            cur.execute("SELECT id, question, q_type, exam_id FROM questions WHERE exam_id = %s", (exam_id,))
        else:
            cur.execute("SELECT id, question, q_type, exam_id FROM questions WHERE ideal_answer IS NULL OR ideal_answer = ''")
        
        questions = cur.fetchall()
        
        # Handle tuple vs dict cursor
        if questions and not isinstance(questions[0], dict):
            # Re-fetch with standard cursor if needed or convert
            processed_qs = []
            for q in questions:
                processed_qs.append({'id': q[0], 'question': q[1], 'q_type': q[2], 'exam_id': q[3]})
            questions = processed_qs

        print(f"\nProcessing {len(questions)} questions...\n")

        for q in questions:
            q_id = q['id']
            q_text = q['question']
            q_type = q['q_type']
            e_id = q['exam_id']

            # 1. Get Context
            if q_type in ['Visual_Data', 'Math']:
                # If we don't have paper_path, try to find it from exam table
                if not paper_text:
                    cur.execute("SELECT file_path FROM exam WHERE exam_id = %s", (e_id,))
                    row = cur.fetchone()
                    # tuple check
                    f_path = row[0] if isinstance(row, tuple) else (row['file_path'] if row else None)
                    if f_path:
                        # try to find file in static/ or root
                        full_p = os.path.join("static", f_path) if not os.path.exists(f_path) else f_path
                        context_str = extract_text_from_pdf(full_p)[:8000]
                    else:
                        context_str = "No paper context available."
                else:
                    context_str = paper_text[:8000]
            else:
                relevant_kb = get_relevant_concepts_context(q_text, knowledge_base, top_n=10)
                context_str = json.dumps(relevant_kb)[:8000]

            # 2. Generate Answer
            raw_response = None
            if USE_GROQ:
                raw_response = generate_answer_with_groq(q_text, context_str)
            if not raw_response:
                raw_response = generate_answer_with_ollama(q_text, q_type, context_str)

            ideal_answer = ""
            if raw_response:
                try:
                    res_json = json.loads(raw_response)
                    ideal_answer = res_json.get("final_answer", raw_response)
                except:
                    ideal_answer = raw_response
            
            # 3. Keywords
            keywords_list = retrieve_keywords_from_knowledge(q_text, knowledge_base)
            keywords_json = json.dumps(keywords_list)

            # 4. Save
            cur.execute(
                "UPDATE questions SET keywords = %s, ideal_answer = %s WHERE id = %s",
                (keywords_json, ideal_answer, q_id)
            )
            conn.commit()
            print(f"  [OK] Q{q_id} updated.")

        return True

    except Exception as e:
        print(f"Error in gen_anskey: {e}")
        return False
    finally:
        conn.close()

def main():
    generate_anskey_for_exam()

if __name__ == "__main__":
    main()
