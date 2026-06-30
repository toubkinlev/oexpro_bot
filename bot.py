"""
Telegram-бот ОЭКСПРО: юрист загружает документы дела → ИИ-агент анализирует
и уточняет → черновик вопросов на экспертизу выдаётся в обмен на контакт.

Запуск: python bot.py  (long polling — для теста хватит с головой;
вебхук имеет смысл только при реальной нагрузке, см. README).
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    ReplyKeyboardRemove,
)

import config
import storage
from agent import AgentClient, ClarifyResult, ParseFailure, ReadyResult
from documents import combine_documents, extract_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("oexpro_bot")

router = Router()
agent_client: AgentClient | None = None  # инициализируется в main()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc"}
TMP_DIR = Path(tempfile.gettempdir()) / "oexpro_bot"


class CaseStates(StatesGroup):
    waiting_consent = State()
    collecting_documents = State()
    clarifying = State()
    waiting_name = State()
    waiting_phone = State()
    done = State()


def consent_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="✅ Согласен(на), продолжить", callback_data="consent_yes")],
            [InlineKeyboardButton(text="Отказаться", callback_data="consent_no")],
        ]
    )


def analyze_keyboard(doc_count: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=f"▶️ Анализировать ({doc_count} файл.)", callback_data="analyze_now")],
        ]
    )


def phone_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text="📞 Отправить номер телефона", request_contact=True)]],
        resize_keyboard=True,
        one_time_keyboard=True,
    )


WELCOME_TEXT = (
    "Здравствуйте. Это бесплатный инструмент ОЭКСПРО — помогаю арбитражным "
    "юристам определить вид судебной экспертизы и сформулировать черновик "
    "вопросов эксперту по документам дела.\n\n"
    "<b>Как это работает:</b> вы загружаете иск, возражения и приложения "
    "(до {max_docs} файлов, PDF или DOCX) — я анализирую их, при необходимости "
    "задаю пару уточняющих вопросов, и формирую черновик. Чтобы получить "
    "готовый документ, в конце нужно будет оставить контакт — его получит "
    "специалист ОЭКСПРО для бесплатной проверки формулировок.\n\n"
    "<b>Важно:</b> я работаю только с тем, что вы загрузите в этом диалоге, "
    "без доступа к картотеке арбитражных дел и без поиска по реальным делам. "
    "Фамилии участников спора указывать не обязательно.\n\n"
    "Полные условия обработки данных: {privacy_url}\n\n"
    "Продолжая, вы соглашаетесь на обработку персональных данных, которые "
    "сообщите в этом диалоге (контакт, фабула дела), для связи специалиста "
    "ОЭКСПРО по вашей заявке."
).format(max_docs=config.MAX_DOCUMENTS_PER_CASE, privacy_url=config.PRIVACY_POLICY_URL)


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer(WELCOME_TEXT, reply_markup=consent_keyboard())
    await state.set_state(CaseStates.waiting_consent)


@router.message(Command("cancel"))
async def cmd_cancel(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer("Текущая заявка отменена. /start — начать заново.", reply_markup=ReplyKeyboardRemove())


@router.callback_query(F.data == "consent_no", CaseStates.waiting_consent)
async def on_consent_no(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.message.edit_text("Хорошо, без обработки данных продолжить не получится. /start — если передумаете.")
    await state.clear()
    await callback.answer()


@router.callback_query(F.data == "consent_yes", CaseStates.waiting_consent)
async def on_consent_yes(callback: CallbackQuery, state: FSMContext) -> None:
    await callback.message.edit_text("Согласие получено. Жду документы 👇")
    await state.update_data(doc_filenames=[], doc_texts=[])
    await callback.message.answer(
        f"Загрузите файлы дела (иск, возражения, приложения — до {config.MAX_DOCUMENTS_PER_CASE}, "
        "формат PDF или DOCX). Когда всё загрузите — нажмите «Анализировать»."
    )
    await state.set_state(CaseStates.collecting_documents)
    await callback.answer()


@router.message(CaseStates.collecting_documents, F.document)
async def on_document(message: Message, state: FSMContext, bot: Bot) -> None:
    doc = message.document
    suffix = Path(doc.file_name or "").suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        await message.answer(f"Формат «{suffix or '?'}» не поддерживается. Нужен PDF или DOCX.")
        return

    data = await state.get_data()
    filenames: list[str] = data.get("doc_filenames", [])
    texts: list[str] = data.get("doc_texts", [])

    if len(filenames) >= config.MAX_DOCUMENTS_PER_CASE:
        await message.answer(
            f"Уже загружено максимум файлов ({config.MAX_DOCUMENTS_PER_CASE}). "
            "Нажмите «Анализировать», чтобы продолжить с тем, что есть."
        )
        return

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    local_path = TMP_DIR / f"{message.from_user.id}_{doc.file_unique_id}{suffix}"

    status_msg = await message.answer(f"Обрабатываю «{doc.file_name}»…")
    try:
        await bot.download(doc, destination=local_path)
        extracted = extract_text(local_path, doc.file_name or "документ")
    finally:
        local_path.unlink(missing_ok=True)  # не храним исходники дольше, чем нужно для извлечения текста

    if extracted.warning and not extracted.text.strip():
        await status_msg.edit_text(f"⚠️ «{doc.file_name}»: {extracted.warning}")
        return

    filenames.append(extracted.filename)
    texts.append(
        f"=== Документ {len(filenames)}: {extracted.filename} "
        f"({extracted.pages} стр.{', OCR' if extracted.used_ocr else ''}) ===\n{extracted.text}"
    )
    await state.update_data(doc_filenames=filenames, doc_texts=texts)

    note = f" ({extracted.warning})" if extracted.warning else ""
    await status_msg.edit_text(f"✅ «{doc.file_name}» обработан{note}. Загружено файлов: {len(filenames)}.")
    await message.answer(
        "Ещё документ — или нажмите «Анализировать».",
        reply_markup=analyze_keyboard(len(filenames)),
    )


@router.callback_query(F.data == "analyze_now", CaseStates.collecting_documents)
async def on_analyze(callback: CallbackQuery, state: FSMContext) -> None:
    data = await state.get_data()
    texts: list[str] = data.get("doc_texts", [])

    if not texts:
        await callback.answer("Сначала загрузите хотя бы один документ.", show_alert=True)
        return

    await callback.message.edit_reply_markup(reply_markup=None)
    thinking_msg = await callback.message.answer("Анализирую документы…")

    documents_text = "\n\n".join(texts)
    messages = AgentClient.build_initial_messages(documents_text)
    await _run_agent_step(thinking_msg, state, messages, clarify_rounds=0)
    await callback.answer()


@router.message(CaseStates.clarifying, F.text)
async def on_clarify_answer(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    messages = data.get("agent_messages", [])
    clarify_rounds = data.get("clarify_rounds", 0)

    answer_text = message.text
    if clarify_rounds >= config.MAX_CLARIFY_ROUNDS:
        answer_text += (
            "\n\n[далее уточнения недоступны — сформулируй черновик по уже "
            "известной информации, явно отметив пробелы в поле ПРОБЕЛЫ]"
        )

    messages = AgentClient.add_user_turn(messages, answer_text)
    thinking_msg = await message.answer("Принял, обрабатываю ответ…")
    await _run_agent_step(thinking_msg, state, messages, clarify_rounds=clarify_rounds)


async def _run_agent_step(
    status_message: Message, state: FSMContext, messages: list[dict], clarify_rounds: int
) -> None:
    assert agent_client is not None, "agent_client не инициализирован"
    try:
        result, new_messages = await agent_client.step(messages)
    except Exception:
        logger.exception("Сбой вызова ИИ-агента")
        await status_message.edit_text(
            "Не получилось обработать запрос (сбой на стороне ИИ-сервиса). "
            "Попробуйте ещё раз через минуту или /cancel и начните заново."
        )
        return

    if isinstance(result, ClarifyResult):
        questions_text = "\n".join(f"{i}. {q}" for i, q in enumerate(result.questions, 1))
        await status_message.edit_text(
            "Чтобы точнее сформулировать вопросы, уточните:\n\n" + questions_text
        )
        await state.update_data(agent_messages=new_messages, clarify_rounds=clarify_rounds + 1)
        await state.set_state(CaseStates.clarifying)
        return

    if isinstance(result, ReadyResult):
        await state.update_data(
            expertise_type=result.expertise_type,
            case_summary=result.summary,
            gaps=result.gaps,
            questions=result.questions,
        )
        teaser = (
            "Черновик готов.\n\n"
            f"<b>Вид экспертизы:</b> {result.expertise_type}\n"
            f"<b>Сформулировано вопросов:</b> {len(result.questions)}\n\n"
            "Это рабочий черновик для ходатайства. Чтобы получить его и "
            "бесплатную проверку формулировок специалистом ОЭКСПРО под "
            "конкретику вашего дела — как к вам обращаться?"
        )
        await status_message.edit_text(teaser)
        await state.set_state(CaseStates.waiting_name)
        return

    # ParseFailure — модель не выдержала протокол. Не показываем сырой ответ
    # пользователю как есть (это для разработчика), просим повторить попытку.
    assert isinstance(result, ParseFailure)
    logger.error("ParseFailure, сырой ответ модели: %s", result.raw_text[:1000])
    await status_message.edit_text(
        "Не получилось корректно обработать ответ ИИ-агента. Попробуйте "
        "написать следующее сообщение ещё раз — или /cancel и начните заново."
    )
    # Откатываем историю на шаг назад (не сохраняем сломанный ответ ассистента),
    # чтобы повторная попытка не тащила за собой мусор.
    await state.update_data(agent_messages=messages, clarify_rounds=clarify_rounds)
    await state.set_state(CaseStates.clarifying if clarify_rounds > 0 else CaseStates.collecting_documents)


@router.message(CaseStates.waiting_name, F.text)
async def on_name(message: Message, state: FSMContext) -> None:
    await state.update_data(contact_name=message.text.strip())
    await message.answer(
        "Спасибо. Теперь номер телефона для связи — можно кнопкой ниже или просто написать.",
        reply_markup=phone_keyboard(),
    )
    await state.set_state(CaseStates.waiting_phone)


@router.message(CaseStates.waiting_phone, F.contact)
async def on_phone_contact(message: Message, state: FSMContext) -> None:
    await _finalize(message, state, phone=message.contact.phone_number)


@router.message(CaseStates.waiting_phone, F.text)
async def on_phone_text(message: Message, state: FSMContext) -> None:
    await _finalize(message, state, phone=message.text.strip())


async def _finalize(message: Message, state: FSMContext, phone: str) -> None:
    data = await state.get_data()

    lead = storage.Lead(
        telegram_user_id=message.from_user.id,
        telegram_username=message.from_user.username,
        contact_name=data.get("contact_name", ""),
        contact_phone=phone,
        expertise_type=data.get("expertise_type", ""),
        case_summary=data.get("case_summary", ""),
        gaps=data.get("gaps", ""),
        questions=data.get("questions", []),
        document_filenames=data.get("doc_filenames", []),
    )
    storage.save_lead(lead)
    logger.info("Новый лид сохранён: user_id=%s, вид=%s", lead.telegram_user_id, lead.expertise_type)

    questions_text = "\n".join(f"{i}. {q}" for i, q in enumerate(lead.questions, 1))
    gaps_line = f"\n\n<b>На что обратить внимание:</b> {lead.gaps}" if lead.gaps and lead.gaps.lower() != "нет" else ""

    final_text = (
        f"<b>Вид экспертизы:</b> {lead.expertise_type}\n"
        f"<b>Фабула:</b> {lead.case_summary}{gaps_line}\n\n"
        f"<b>Черновик вопросов эксперту:</b>\n{questions_text}\n\n"
        "Это рабочая версия для доработки под вашу позицию перед подачей "
        "ходатайства. Специалист ОЭКСПРО свяжется с вами по указанному "
        "номеру для бесплатной проверки формулировок."
    )
    await message.answer(final_text, reply_markup=ReplyKeyboardRemove())
    await message.answer("Спасибо! Если будет ещё одно дело — /start.")
    await state.set_state(CaseStates.done)


@router.message()
async def fallback(message: Message, state: FSMContext) -> None:
    current = await state.get_state()
    if current is None:
        await message.answer("Чтобы начать — отправьте /start.")
    else:
        await message.answer("Не совсем понял. Если что-то пошло не так — /cancel и начните заново через /start.")


async def main() -> None:
    global agent_client
    config.validate()
    agent_client = AgentClient(api_key=config.ANTHROPIC_API_KEY)
    storage.init_db()

    bot = Bot(token=config.BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(router)

    logger.info("Бот запускается (long polling)…")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
