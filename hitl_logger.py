import os
import uuid
from datetime import datetime
from typing import Dict, List
import mysql.connector
from dotenv import load_dotenv

load_dotenv()


class HitlAuditLogger:
    def __init__(self):
        self.host = os.getenv("MYSQL_HOST", "localhost")
        self.port = int(os.getenv("MYSQL_PORT", "3306"))
        self.user = os.getenv("MYSQL_USER", "root")
        self.password = os.getenv("MYSQL_PASSWORD", "")
        self.database = os.getenv("MYSQL_DATABASE", "financebench_rag_db")
        self._init_table()

    def _get_connection(self):
        return mysql.connector.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            database=self.database,
        )

    def _init_table(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_escalations (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    escalation_id VARCHAR(64),
                    source_type VARCHAR(64),
                    question TEXT,
                    escalation_reason TEXT,
                    approved_value VARCHAR(255),
                    approved_model VARCHAR(128),
                    reviewer_notes TEXT,
                    status VARCHAR(32),
                    created_at DATETIME
                )
                """
            )
            conn.commit()
        finally:
            cursor.close()
            conn.close()

    def log_escalation(
        self,
        source_type: str,
        question: str,
        escalation_reason: str,
        approved_value: str,
        approved_model: str,
        reviewer_notes: str = "",
        status: str = "APPROVED",
    ) -> str:
        esc_id = f"esc_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO audit_escalations (
                    escalation_id, source_type, question, escalation_reason,
                    approved_value, approved_model, reviewer_notes, status, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    esc_id,
                    source_type,
                    question,
                    escalation_reason,
                    approved_value,
                    approved_model,
                    reviewer_notes,
                    status,
                    datetime.now(),
                ),
            )
            conn.commit()
        finally:
            cursor.close()
            conn.close()
        return esc_id

    def fetch_escalations(self) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute("SELECT * FROM audit_escalations ORDER BY id DESC")
            return cursor.fetchall()
        finally:
            cursor.close()
            conn.close()
