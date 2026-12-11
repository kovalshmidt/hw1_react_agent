"""Інструменти (tools) фінансового помічника з Pydantic-схемами."""
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from data import ACCOUNT_TYPES, ACCOUNTS, SUPPORTED_CURRENCIES


# ══ Tool 1: get_balances ═════════════════════════════════════════

class BalancesInput(BaseModel):
    """Параметри для отримання залишків на рахунках."""

    currency: str | None = Field(
        default=None,
        description=(
            "Код валюти для фільтрації: UAH, USD або EUR. "
            "Не вказуйте, щоб отримати рахунки в усіх валютах."
        ),
    )
    account_type: str | None = Field(
        default=None,
        description=(
            "Тип рахунку: 'card' (банківська картка), "
            "'savings' (накопичувальний рахунок) або 'cash' (готівка). "
            "Не вказуйте, щоб отримати рахунки всіх типів."
        ),
    )

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str | None) -> str | None:
        # None означає «без фільтра» — це допустимо
        if v is None:
            return None
        # Нормалізуємо: " usd " → "USD"
        v = v.strip().upper()
        if v not in SUPPORTED_CURRENCIES:
            raise ValueError(
                f"Непідтримувана валюта '{v}'. "
                f"Доступні: {', '.join(SUPPORTED_CURRENCIES)}"
            )
        return v

    @field_validator("account_type")
    @classmethod
    def validate_account_type(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().lower()
        if v not in ACCOUNT_TYPES:
            raise ValueError(
                f"Невідомий тип рахунку '{v}'. "
                f"Доступні: {', '.join(sorted(ACCOUNT_TYPES))}"
            )
        return v


@tool(args_schema=BalancesInput)
def get_balances(currency: str | None = None,
                 account_type: str | None = None) -> str:
    """Отримати залишки на рахунках користувача.

    Використовуйте, коли користувач питає, скільки в нього грошей:
    загалом, у певній валюті, на картках, на накопичувальних рахунках
    або готівкою. Можна поєднувати обидва фільтри.

    Інструмент НЕ перераховує валюти: суми повертаються у валюті
    рахунку. Щоб отримати загальну суму в одній валюті, використайте
    результат разом з інструментом convert_currency.

    Args:
        currency: Код валюти (UAH, USD, EUR) або None — усі валюти.
        account_type: Тип рахунку (card, savings, cash) або None — усі типи.

    Returns:
        Список рахунків із залишками та підсумки за кожною валютою.
    """
    # Відбираємо рахунки, що відповідають обом фільтрам
    accounts = [
        acc for acc in ACCOUNTS
        if (currency is None or acc["currency"] == currency)
        and (account_type is None or acc["type"] == account_type)
    ]

    if not accounts:
        return "За вказаними фільтрами рахунків не знайдено."

    lines = ["Рахунки:"]
    totals: dict[str, float] = {}  # сума за кожною валютою окремо
    for acc in accounts:
        lines.append(
            f"- {acc['name']} ({acc['type']}): {acc['balance']:,} {acc['currency']}"
        )
        totals[acc["currency"]] = totals.get(acc["currency"], 0) + acc["balance"]

    lines.append(
        "Разом за валютами: "
        + ", ".join(f"{amount:,} {cur}" for cur, amount in totals.items())
    )
    return "\n".join(lines)


# ── Швидка ручна перевірка ───────────────────────────────────────
if __name__ == "__main__":
    print(get_balances.invoke({}))                         # усе
    print(get_balances.invoke({"currency": "usd"}))        # мала літера → нормалізується
    print(get_balances.invoke({"account_type": "cash"}))   # лише готівка
    try:
        get_balances.invoke({"currency": "GBP"})           # має впасти
    except Exception as e:
        print(f"Очікувана помилка валідації: {e}")