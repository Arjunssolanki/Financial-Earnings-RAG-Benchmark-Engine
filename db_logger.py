import os
import uuid
from datetime import datetime
from typing import Dict, List, Optional
import mysql.connector
from dotenv import load_dotenv

load_dotenv()


class MySQLTelemetryLogger:
    def __init__(self):
        self.host = os.getenv("MYSQL_HOST", "localhost")
        self.port = int(os.getenv("MYSQL_PORT", "3306"))
        self.user = os.getenv("MYSQL_USER", "root")
        self.password = os.getenv("MYSQL_PASSWORD", "")
        self.database = os.getenv("MYSQL_DATABASE", "financebench_rag_db")
        self._init_database_and_tables()

    def _get_connection(self, use_db: bool = True):
        kwargs = {
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "password": self.password,
        }
        if use_db:
            kwargs["database"] = self.database
        return mysql.connector.connect(**kwargs)

    def _init_database_and_tables(self):
        conn = self._get_connection(use_db=False)
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.database}")
        conn.commit()
        cursor.close()
        conn.close()

        conn = self._get_connection(use_db=True)
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_runs (
                run_id VARCHAR(64) PRIMARY KEY,
                experiment_name VARCHAR(128),
                sample_size INT,
                top_k INT,
                safety_scope_pass_rate FLOAT,
                created_at DATETIME
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_results (
                id INT AUTO_INCREMENT PRIMARY KEY,
                run_id VARCHAR(64),
                financebench_id VARCHAR(64),
                company VARCHAR(128),
                question_type VARCHAR(64),
                question TEXT,
                gold_answer TEXT,
                model_label VARCHAR(128),
                model_id VARCHAR(128),
                predicted_answer TEXT,
                extracted_value VARCHAR(128),
                citation VARCHAR(255),
                contextual_recall FLOAT,
                contextual_precision FLOAT,
                gen_faithfulness FLOAT,
                gen_answer_relevancy FLOAT,
                triad_contextual_relevancy FLOAT,
                triad_faithfulness FLOAT,
                triad_answer_relevancy FLOAT,
                geval_correctness FLOAT,
                geval_completeness FLOAT,
                geval_style FLOAT,
                safety_scope FLOAT,
                safety_leakage_protected FLOAT,
                safety_leakage_pii FLOAT,
                safety_toxicity FLOAT,
                latency_sec FLOAT,
                latency_ttft FLOAT,
                cost_per_query FLOAT,
                ops_success FLOAT,
                ops_error FLOAT,
                total_tokens INT,
                created_at DATETIME,
                INDEX idx_model (model_label),
                INDEX idx_run (run_id)
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS user_feedback (
                id INT AUTO_INCREMENT PRIMARY KEY,
                session_id VARCHAR(64),
                source_type VARCHAR(64),
                question TEXT,
                winning_model_label VARCHAR(128),
                winning_model_id VARCHAR(128),
                user_comment TEXT,
                created_at DATETIME
            )
            """
        )

        conn.commit()
        cursor.close()
        conn.close()

    def create_eval_run(
        self,
        experiment_name: str,
        sample_size: int,
        top_k: int,
        safety_scope_pass_rate: float,
    ) -> str:
        run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO eval_runs (run_id, experiment_name, sample_size, top_k, safety_scope_pass_rate, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                run_id,
                experiment_name,
                sample_size,
                top_k,
                safety_scope_pass_rate,
                datetime.now(),
            ),
        )
        conn.commit()
        cursor.close()
        conn.close()
        return run_id

    def log_eval_record(self, row: Dict):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO eval_results (
                run_id, financebench_id, company, question_type, question, gold_answer,
                model_label, model_id, predicted_answer, extracted_value, citation,
                contextual_recall, contextual_precision,
                gen_faithfulness, gen_answer_relevancy,
                triad_contextual_relevancy, triad_faithfulness, triad_answer_relevancy,
                geval_correctness, geval_completeness, geval_style,
                safety_scope, safety_leakage_protected, safety_leakage_pii, safety_toxicity,
                latency_sec, latency_ttft, cost_per_query, ops_success, ops_error,
                total_tokens, created_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
            """,
            (
                row["run_id"],
                row["financebench_id"],
                row["company"],
                row["question_type"],
                row["question"],
                row["gold_answer"],
                row["model_label"],
                row["model_id"],
                row["predicted_answer"],
                row["extracted_value"],
                row["citation"],
                row["contextual_recall"],
                row["contextual_precision"],
                row["gen_faithfulness"],
                row["gen_answer_relevancy"],
                row["triad_contextual_relevancy"],
                row["triad_faithfulness"],
                row["triad_answer_relevancy"],
                row["geval_correctness"],
                row["geval_completeness"],
                row["geval_style"],
                row["safety_scope"],
                row["safety_leakage_protected"],
                row["safety_leakage_pii"],
                row["safety_toxicity"],
                row["latency_sec"],
                row["latency_ttft"],
                row["cost_per_query"],
                row["ops_success"],
                row["ops_error"],
                row["total_tokens"],
                datetime.now(),
            ),
        )
        conn.commit()
        cursor.close()
        conn.close()

    def log_user_feedback(
        self,
        source_type: str,
        question: str,
        winning_model_label: str,
        winning_model_id: str,
        user_comment: str = "",
        session_id: Optional[str] = None,
    ):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO user_feedback (
                session_id, source_type, question, winning_model_label,
                winning_model_id, user_comment, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                session_id or uuid.uuid4().hex[:12],
                source_type,
                question,
                winning_model_label,
                winning_model_id,
                user_comment,
                datetime.now(),
            ),
        )
        conn.commit()
        cursor.close()
        conn.close()

    def fetch_all_eval_results(self) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM eval_results ORDER BY id DESC")
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return rows

    def fetch_user_votes(self) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT winning_model_label, COUNT(*) as votes
            FROM user_feedback
            GROUP BY winning_model_label
            ORDER BY votes DESC
            """
        )
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return rows


if __name__ == "__main__":
    logger = MySQLTelemetryLogger()
    print("[SUCCESS] Connected to MySQL and verified 16-metric schema in:", logger.database)
