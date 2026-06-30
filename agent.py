"""
ИИ-агент: обёртка над Claude API.

Хранит историю диалога как обычный messages-список Anthropic Messages API,
поэтому каждый новый шаг — это просто добавленное сообщение, а не пересборка
истории с нуля; это и проще, и лучше работает с prompt caching (см. ниже).

Системный промпт помечен cache_control — он одинаков для всех пользователей
и всех сообщений в диалоге, поэтому при правильной частоте обращений
большая часть его токенов не пересчитывается и не тарифицируется по полной
ставке (см. https://docs.claude.com/en/docs/build-with-claude/prompt-caching).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from anthropic import APIError, AsyncAnthropic

from system_prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 2048

Message = dict  # {"role": "user"|"assistant", "content": str}


@dataclass
class ClarifyResult:
    questions: list[str]


@dataclass
class ReadyResult:
    expertise_type: str
    summary: str
    gaps: str
    questions: list[str]


@dataclass
class ParseFailure:
    raw_text: str


AgentResult = ClarifyResult | ReadyResult | ParseFailure


@dataclass
class AgentClient:
    api_key: str
    _client: AsyncAnthropic = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._client = AsyncAnthropic(api_key=self.api_key)

    @staticmethod
    def build_initial_messages(documents_text: str) -> list[Message]:
        return [
            {
                "role": "user",
                "content": (
                    "Документы по делу, загруженные юристом (текст извлечён "
                    "автоматически, возможны artefacts OCR):\n\n" + documents_text
                ),
            }
        ]

    @staticmethod
    def add_user_turn(messages: list[Message], text: str) -> list[Message]:
        return [*messages, {"role": "user", "content": text}]

    async def step(self, messages: list[Message]) -> tuple[AgentResult, list[Message]]:
        """Делает один шаг диалога с агентом: отправляет текущую историю,
        получает ответ, парсит его и возвращает (результат, обновлённая история)."""
        try:
            response = await self._client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=messages,
            )
        except APIError:
            logger.exception("Ошибка вызова Claude API")
            raise

        raw_text = "".join(block.text for block in response.content if block.type == "text").strip()
        new_messages = [*messages, {"role": "assistant", "content": raw_text}]
        return parse_response(raw_text), new_messages


_NUMBERED_LINE = re.compile(r"^\s*\d+[.)]\s*(.+)$")


def _extract_numbered(block: str) -> list[str]:
    items = []
    for line in block.splitlines():
        m = _NUMBERED_LINE.match(line)
        if m:
            items.append(m.group(1).strip())
    return items


def _extract_field(text: str, label: str, stop_labels: list[str]) -> str:
    """Достаёт значение однострочного/многострочного поля вида 'МЕТКА: значение'
    до следующей известной метки."""
    pattern = rf"{label}\s*:\s*(.*?)(?=\n(?:{'|'.join(stop_labels)})\s*:|\Z)"
    m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def parse_response(raw_text: str) -> AgentResult:
    stripped = raw_text.strip()

    if stripped.startswith("[CLARIFY]"):
        body = stripped[len("[CLARIFY]"):]
        questions = _extract_numbered(body)
        if questions:
            return ClarifyResult(questions=questions)
        logger.warning("Маркер [CLARIFY] без распознанных вопросов: %r", stripped[:300])
        return ParseFailure(raw_text=stripped)

    if stripped.startswith("[READY]"):
        body = stripped[len("[READY]"):]
        labels = ["ВИД ЭКСПЕРТИЗЫ", "РЕЗЮМЕ", "ПРОБЕЛЫ", "ВОПРОСЫ"]
        expertise_type = _extract_field(body, "ВИД ЭКСПЕРТИЗЫ", labels)
        summary = _extract_field(body, "РЕЗЮМЕ", labels)
        gaps = _extract_field(body, "ПРОБЕЛЫ", labels)
        questions_block = _extract_field(body, "ВОПРОСЫ", labels) or body
        questions = _extract_numbered(questions_block)

        if expertise_type and questions:
            return ReadyResult(
                expertise_type=expertise_type,
                summary=summary,
                gaps=gaps,
                questions=questions,
            )
        logger.warning("Маркер [READY], но не удалось распарсить поля: %r", stripped[:500])
        return ParseFailure(raw_text=stripped)

    logger.warning("Ответ модели без ожидаемого маркера [CLARIFY]/[READY]: %r", stripped[:300])
    return ParseFailure(raw_text=stripped)
