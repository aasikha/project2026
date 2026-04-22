import psycopg2
from psycopg2 import sql
from app_db_config import DB_CONFIG

def setup_database():
    print("--- Initializing Database Schema ---")
    
    try:
        # Connect to the default 'postgres' database first to ensure the target DB exists
        conn = psycopg2.connect(
            dbname="postgres",
            user=DB_CONFIG["user"],
            password=DB_CONFIG["password"],
            host=DB_CONFIG["host"],
            port=DB_CONFIG["port"]
        )
        conn.autocommit = True
        cursor = conn.cursor()
        
        target_db = DB_CONFIG["dbname"]
        
        # Check if database exists
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,))
        exists = cursor.fetchone()
        
        if not exists:
            print(f"Database '{target_db}' does not exist. Creating it...")
            cursor.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db)))
            print(f"Database '{target_db}' created successfully.")
        else:
            print(f"Database '{target_db}' already exists.")
            
        cursor.close()
        conn.close()
        
        # Now connect to the specific database to create tables
        print(f"Connecting to '{target_db}' to apply schema...")
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        # Read schema.sql
        with open("schema.sql", "r") as f:
            schema_sql = f.read()
            
        cursor.execute(schema_sql)
        conn.commit()
        
        print("Schema applied successfully!")
        
        # Verify tables
        cursor.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public'
        """)
        tables = cursor.fetchall()
        print("Verified Tables:", [t[0] for t in tables])
        
    except Exception as e:
        print(f"Error setting up database: {e}")
    finally:
        if 'conn' in locals() and conn:
            conn.close()

if __name__ == "__main__":
    setup_database()
