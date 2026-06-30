"""
Извлечение текста из документов, загружаемых юристом в бот (иск, возражения,
приложения). Поддерживает PDF и DOCX. Для PDF без текстового слоя (сканы —
частый случай для документов из арбитражного дела) автоматически
подключается OCR через tesseract (русский язык).

Зависимости (system-level, помимо pip):
    apt-get install tesseract-ocr tesseract-ocr-rus poppler-utils
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import docx
import pdfplumber
import pytesseract
from pdf2image import convert_from_path

logger = logging.getLogger(__name__)

# Если текстовый слой PDF короче этого порога (символов на страницу в среднем) —
# считаем, что это скан без текста, и пробуем OCR.
MIN_CHARS_PER_PAGE_THRESHOLD = 20

# Не гоняем OCR бесконечно на огромных файлах — это медленно и дорого по CPU.
MAX_OCR_PAGES = 30


@dataclass
class ExtractedDocument:
    filename: str
    text: str
    pages: int
    used_ocr: bool
    warning: str | None = None  # например, "не удалось извлечь текст"


def extract_text(file_path: str | Path, filename: str) -> ExtractedDocument:
    """Главная точка входа: определяет тип файла по расширению и извлекает текст."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(path, filename)
    elif suffix in (".docx",):
        return _extract_docx(path, filename)
    elif suffix in (".doc",):
        # Старый бинарный .doc python-docx не читает. Явно говорим об этом,
        # а не пытаемся угадать — лучше честная ошибка, чем "каша" на входе у модели.
        return ExtractedDocument(
            filename=filename,
            text="",
            pages=0,
            used_ocr=False,
            warning=(
                "Формат .doc (старый Word) не поддерживается напрямую. "
                "Пересохраните файл в .docx или .pdf и загрузите заново."
            ),
        )
    else:
        return ExtractedDocument(
            filename=filename,
            text="",
            pages=0,
            used_ocr=False,
            warning=f"Формат файла «{suffix}» не поддерживается. Поддерживаются PDF и DOCX.",
        )


def _extract_docx(path: Path, filename: str) -> ExtractedDocument:
    try:
        document = docx.Document(str(path))
    except Exception as exc:  # noqa: BLE001 — на входе файлы от внешних пользователей
        logger.exception("Не удалось открыть DOCX %s", filename)
        return ExtractedDocument(
            filename=filename, text="", pages=0, used_ocr=False,
            warning=f"Не удалось открыть файл как DOCX: {exc}",
        )

    parts = [p.text for p in document.paragraphs if p.text.strip()]
    # Таблицы в процессуальных документах (например, расчёт убытков) тоже важны.
    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    text = "\n".join(parts)
    warning = None
    if len(text.strip()) < MIN_CHARS_PER_PAGE_THRESHOLD:
        warning = "Текст в документе почти не найден — проверьте, не пустой ли файл."

    return ExtractedDocument(filename=filename, text=text, pages=1, used_ocr=False, warning=warning)


def _extract_pdf(path: Path, filename: str) -> ExtractedDocument:
    try:
        with pdfplumber.open(str(path)) as pdf:
            page_texts = [(page.extract_text() or "") for page in pdf.pages]
            n_pages = len(pdf.pages)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Не удалось открыть PDF %s", filename)
        return ExtractedDocument(
            filename=filename, text="", pages=0, used_ocr=False,
            warning=f"Не удалось открыть файл как PDF: {exc}",
        )

    text = "\n".join(page_texts).strip()
    avg_chars = len(text) / max(n_pages, 1)

    if avg_chars >= MIN_CHARS_PER_PAGE_THRESHOLD:
        return ExtractedDocument(filename=filename, text=text, pages=n_pages, used_ocr=False)

    # Похоже на скан без текстового слоя — пробуем OCR.
    logger.info("PDF %s похож на скан (avg %.1f симв/стр), включаю OCR", filename, avg_chars)
    if n_pages > MAX_OCR_PAGES:
        return ExtractedDocument(
            filename=filename, text=text, pages=n_pages, used_ocr=False,
            warning=(
                f"Файл похож на скан и слишком большой для автоматического OCR "
                f"({n_pages} стр., лимit {MAX_OCR_PAGES}). Распознайте текст заранее "
                f"(например, через Adobe Acrobat) и загрузите PDF с текстовым слоем."
            ),
        )

    try:
        images = convert_from_path(str(path), dpi=300)
        ocr_pages = [pytesseract.image_to_string(img, lang="rus+eng") for img in images]
        ocr_text = "\n".join(ocr_pages).strip()
    except Exception as exc:  # noqa: BLE001
        logger.exception("OCR не удался для %s", filename)
        return ExtractedDocument(
            filename=filename, text=text, pages=n_pages, used_ocr=False,
            warning=f"Файл похож на скан, а автоматическое распознавание (OCR) не удалось: {exc}",
        )

    if len(ocr_text.strip()) < MIN_CHARS_PER_PAGE_THRESHOLD:
        return ExtractedDocument(
            filename=filename, text="", pages=n_pages, used_ocr=True,
            warning=(
                "Не удалось распознать текст даже через OCR — файл может быть "
                "низкого качества (плохое сканирование, рукописный текст). "
                "Попробуйте более чёткий скан."
            ),
        )

    return ExtractedDocument(filename=filename, text=ocr_text, pages=n_pages, used_ocr=True)


def combine_documents(docs: list[ExtractedDocument]) -> str:
    """Склеивает несколько документов в один текстовый блок для передачи модели,
    с явной разметкой границ файлов — это помогает модели не путать,
    откуда какой факт."""
    blocks = []
    for i, d in enumerate(docs, start=1):
        header = f"=== Документ {i}: {d.filename} ({d.pages} стр.{', OCR' if d.used_ocr else ''}) ==="
        body = d.text.strip() if d.text.strip() else "[текст не извлечён]"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)
