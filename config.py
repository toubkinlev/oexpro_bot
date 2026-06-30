"""Конфигурация из переменных окружения. См. .env.example."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Ссылка на политику обработки персональных данных ОЭКСПРО для ЭТОГО сервиса.
# Это ОБЯЗАТЕЛЬНО должна быть отдельная страница/документ под конкретно эту
# цель обработки (сбор заявок через бота), а не общая политика сайта —
# см. требования 152-ФЗ, обновлённые с 1 сентября 2025 года.
PRIVACY_POLICY_URL = os.getenv("PRIVACY_POLICY_URL", "https://oexpro.example/privacy-bot")

# Контакт менеджера ОЭКСПРО, который получает уведомление о новом лиде
# (отдельно от записи в БД — см. notify.py, если решите подключать).
MANAGER_CHAT_ID = os.getenv("MANAGER_CHAT_ID", "")

# Сколько раз агент может уходить в [CLARIFY], прежде чем бот принудительно
# попросит его завершить черновик по тому, что есть (см. system_prompt.py —
# модель и сама должна на это ориентироваться, это страховка на уровне кода).
MAX_CLARIFY_ROUNDS = int(os.getenv("MAX_CLARIFY_ROUNDS", "2"))

MAX_DOCUMENTS_PER_CASE = int(os.getenv("MAX_DOCUMENTS_PER_CASE", "6"))


def validate() -> None:
    missing = [
        name
        for name, value in [("BOT_TOKEN", BOT_TOKEN), ("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)]
        if not value
    ]
    if missing:
        sys.exit(
            "Не заданы переменные окружения: "
            + ", ".join(missing)
            + ". Скопируйте .env.example в .env и заполните значения."
        )
