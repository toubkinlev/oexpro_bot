"""
Быстрый smoke-тест агента БЕЗ Telegram — только проверка, что связка
system_prompt.py + agent.py реально работает с вашим ключом Claude API.

Запуск:
    ANTHROPIC_API_KEY=sk-ant-... python3 test_agent_live.py

Что делает: прогоняет вымышленный кейс (строительный спор) через
AgentClient.step() и печатает, что вернула модель — включая то, уйдёт ли
она в [CLARIFY] или сразу выдаст [READY]. Реальных данных не отправляет
никуда, кроме Anthropic API.
"""

from __future__ import annotations

import asyncio
import os
import sys

from agent import AgentClient, ClarifyResult, ParseFailure, ReadyResult

SAMPLE_DOCUMENTS = """
=== Документ 1: иск.pdf (1 стр.) ===
Арбитражный суд Удмуртской Республики
Дело № А71-12345/2025
ИСКОВОЕ ЗАЯВЛЕНИЕ
Истец: ООО «Заказчик»
Ответчик: ООО «СтройГрад»
Между истцом и ответчиком заключен договор строительного подряда № 14 от
10.01.2022 на выполнение работ по устройству фундамента и несущих стен
жилого дома. В процессе эксплуатации в несущих стенах здания образовались
трещины шириной раскрытия до 4 мм, что, по мнению истца, свидетельствует о
нарушении технологии производства работ. Стоимость устранения дефектов
согласно локальной смете составляет 2 450 000 руб. Истец просит взыскать с
ответчика 2 450 000 рублей.

=== Документ 2: возражения.docx (1 стр.) ===
Возражения на исковое заявление
Ответчик ООО «СтройГрад» возражает против исковых требований. Работы по
устройству фундамента и несущих стен были выполнены в полном соответствии
с проектной документацией и СП 70.13330.2012. Трещинообразование возникло
по истечении гарантийного срока и вызвано естественной усадкой здания.
Акт приёмки выполненных работ от 14.03.2023 подписан истцом без замечаний.
""".strip()


def _print_result(result) -> None:
    if isinstance(result, ClarifyResult):
        print("→ Модель запросила уточнения:")
        for i, q in enumerate(result.questions, 1):
            print(f"   {i}. {q}")
    elif isinstance(result, ReadyResult):
        print("→ Модель выдала готовый черновик:")
        print(f"   Вид экспертизы: {result.expertise_type}")
        print(f"   Резюме: {result.summary}")
        print(f"   Пробелы: {result.gaps}")
        print("   Вопросы:")
        for i, q in enumerate(result.questions, 1):
            print(f"   {i}. {q}")
    elif isinstance(result, ParseFailure):
        print("→ ⚠️ Модель не выдержала протокол [CLARIFY]/[READY]. Сырой ответ:")
        print(result.raw_text)
    else:
        print("→ Неизвестный тип результата:", result)


async def main() -> None:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("Задайте ANTHROPIC_API_KEY перед запуском.")

    client = AgentClient(api_key=api_key)
    messages = AgentClient.build_initial_messages(SAMPLE_DOCUMENTS)

    print("Шаг 1: отправляю документы агенту…\n")
    result, messages = await client.step(messages)
    _print_result(result)

    if isinstance(result, ClarifyResult):
        # Имитируем ответ юриста на первый уточняющий вопрос — просто чтобы
        # проверить, что второй шаг диалога тоже работает.
        print("\nШаг 2: отвечаю на уточнения тестовой фразой…\n")
        messages = AgentClient.add_user_turn(
            messages,
            "Фундамент ленточный, акт скрытых работ по армированию не сохранился, "
            "трещины появились примерно через год после сдачи объекта.",
        )
        result, messages = await client.step(messages)
        _print_result(result)


if __name__ == "__main__":
    asyncio.run(main())
