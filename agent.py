import operator
import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from tools import ALL_TOOLS
from pydantic import BaseModel, Field
from utils import extract_text

load_dotenv()

SYSTEM_PROMPT = """Ти — фінансовий помічник, який аналізує рахунки, доходи та витрати користувача.

Правила:
1. Усі цифри бери ЛИШЕ з результатів інструментів. Ніколи не вигадуй суми, курси чи ставки.
2. Якщо для відповіді потрібно кілька кроків — виконуй їх послідовно:
   наприклад, спершу дізнайся середнє відкладання (get_cashflow_summary),
   потім передай його у прогноз (forecast_savings).
3. Щоб порівняти кілька варіантів збереження, викликай forecast_savings окремо для кожного.
4. Якщо інструмент повернув помилку — прочитай її, виправ параметри або поясни користувачу обмеження.
5. Не радь конкретних акцій, криптовалют чи фондів: порівнюй лише доступні варіанти збереження.
6. Відповідай українською, коротко і з конкретними цифрами.
"""


# ── Structured output ────────────────────────────────────────────
class LLMAnswer(BaseModel):
    """Частина відповіді, яку формує LLM."""

    answer: str = Field(
        description="Повна відповідь користувачу українською з конкретними цифрами."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description=(
            "Впевненість у відповіді від 0 до 1. "
            "0.9–1.0: усі цифри з інструментів, відповідь повна. "
            "0.5–0.8: були помилки інструментів, припущення або відповідь часткова. "
            "Нижче 0.5: даних не вистачило для відповіді."
        ),
    )


class FinalAnswer(LLMAnswer):
    """Фінальна відповідь агента: поля LLM + джерела, визначені кодом."""

    sources: list[str] = Field(
        description="Інструменти, результати яких використано у відповіді."
    )


FORMATTER_PROMPT = """Нижче — розмова фінансового помічника з користувачем:
запит, результати інструментів і чернетка відповіді.

Сформуй фінальну відповідь:
- answer: збережи всі цифри з чернетки, НЕ додавай нових фактів чи цифр;
- confidence: оціни, наскільки відповідь підкріплена результатами інструментів.
"""


# State: дані, що передаються між вузлами графа
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    final_answer: FinalAnswer | None


# LLM з прив'язаними інструментами
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL"),
    thinking_level="low",
    timeout=60,
    max_retries=2,
)
llm_with_tools = llm.bind_tools(ALL_TOOLS)


# Вузол agent: LLM вирішує викликати tool чи відповісти
def agent_node(state: AgentState) -> dict:
    # Системний промпт додаємо перед кожним викликом
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {
        "messages": [response],
        "step_count": state.get("step_count", 0) + 1,
    }


def build_transcript(messages: list) -> str:
    """Стиснути історію повідомлень у читабельний текст для formatter."""
    lines = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines.append(f"Користувач: {extract_text(msg.content)}")
        elif isinstance(msg, ToolMessage):
            lines.append(f"Результат {msg.name}:\n{extract_text(msg.content)}")
        elif isinstance(msg, AIMessage) and not msg.tool_calls:
            lines.append(f"Чернетка відповіді:\n{extract_text(msg.content)}")
    return "\n\n".join(lines)


def formatter_node(state: AgentState) -> dict:
    """Перетворити фінальну відповідь агента на структуровану модель."""
    structured_llm = llm.with_structured_output(LLMAnswer)
    draft = structured_llm.invoke([
        SystemMessage(content=FORMATTER_PROMPT),
        HumanMessage(content=build_transcript(state["messages"])),
    ])

    used_tools = list(dict.fromkeys(
        m.name for m in state["messages"] if isinstance(m, ToolMessage)
    ))

    return {"final_answer": FinalAnswer(**draft.model_dump(), sources=used_tools)}


def should_continue(state: AgentState) -> Literal["tools", "formatter"]:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return "formatter"  # цикл завершено — форматуємо відповідь


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    graph.add_node("formatter", formatter_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, ["tools", "formatter"])
    graph.add_edge("tools", "agent")
    graph.add_edge("formatter", END)

    return graph.compile()


app = build_graph()


def run_agent(query: str) -> dict:
    """Запустити агента на одному запиті та повернути фінальний стан."""
    return app.invoke({
        "messages": [HumanMessage(content=query)],
        "step_count": 0,
    })


def print_trajectory(result: dict) -> None:
    """Компактно надрукувати хід ReAct-циклу та структуровану відповідь."""
    for msg in result["messages"]:
        if isinstance(msg, HumanMessage):
            print(f"👤 Запит: {extract_text(msg.content)}")
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"🔧 Виклик: {call['name']}({call['args']})")
        elif isinstance(msg, ToolMessage):
            # Лише перший рядок результату — щоб вивід був компактним
            first_line = extract_text(msg.content).splitlines()[0]
            print(f"   ↳ {msg.name}: {first_line} ...")

    final = result["final_answer"]
    print(f"\n💬 Відповідь:\n{final.answer}")
    print(f"\n📊 Впевненість: {final.confidence} | Джерела: {', '.join(final.sources)}")
    print(f"🔁 Кроків agent: {result['step_count']}")


# ── Демонстрація на кількох прикладах ────────────────────────────
if __name__ == "__main__":
    demo_queries = [
        "Скільки в мене всього грошей у перерахунку на гривні?",
        "На що я найбільше витрачаю за останні 3 місяці?",
        "Якщо відкладатиму стільки ж, як зараз, скільки матиму через рік "
        "на гривневому депозиті і на валютному? Що вигідніше?",
    ]
    for i, query in enumerate(demo_queries, start=1):
        print(f"\n{'═' * 70}\nПРИКЛАД {i}\n{'═' * 70}")
        print_trajectory(run_agent(query))
