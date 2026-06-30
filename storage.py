"""
Хранилище лидов. Сознательно простое: SQLite-файл рядом с ботом.

Почему так, а не сразу Postgres/Google Sheets:
- для тестовой фазы с десятком юристов этого достаточно;
- файл лежит физически там же, где работает бот — то есть на том сервере,
  который вы сами выберете для деплоя. Если это сервер в РФ (а для
  первичного сбора персональных данных граждан РФ это требование 242-ФЗ,
  не пожелание) — соответствие закрыто автоматически, без отдельной
  интеграции со сторонним облаком.
- миграция на нормальную БД позже — это замена storage.py, остальной код
  трогать не придётся (см. интерфейс ниже).

Что НЕ хранится: исходные файлы документов и полный текст переписки.
Сохраняется только то, что нужно для лида и для передачи в работу
специалисту ОЭКСПРО — это и есть принцип минимизации данных, который
явно требует обновлённая редакция 152-ФЗ.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "leads.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    telegram_user_id INTEGER NOT NULL,
    telegram_username TEXT,
    contact_name TEXT NOT NULL,
    contact_phone TEXT,
    expertise_type TEXT NOT NULL,
    case_summary TEXT NOT NULL,
    gaps TEXT,
    questions TEXT NOT NULL,
    document_filenames TEXT
);
"""


@dataclass
class Lead:
    telegram_user_id: int
    telegram_username: str | None
    contact_name: str
    contact_phone: str | None
    expertise_type: str
    case_summary: str
    gaps: str
    questions: list[str]
    document_filenames: list[str]


def init_db(db_path: Path = DB_PATH) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(_SCHEMA)
        conn.commit()


def save_lead(lead: Lead, db_path: Path = DB_PATH) -> int:
    with closing(sqlite3.connect(db_path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO leads (
                created_at, telegram_user_id, telegram_username, contact_name,
                contact_phone, expertise_type, case_summary, gaps, questions,
                document_filenames
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                lead.telegram_user_id,
                lead.telegram_username,
                lead.contact_name,
                lead.contact_phone,
                lead.expertise_type,
                lead.case_summary,
                lead.gaps,
                "\n".join(lead.questions),
                ", ".join(lead.document_filenames),
            ),
        )
        conn.commit()
        return cur.lastrowid


def list_leads(db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    """Для быстрой проверки на этапе теста — выгрузка всех лидов."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute("SELECT * FROM leads ORDER BY id DESC").fetchall()
