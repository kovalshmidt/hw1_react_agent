"""Інструменти (tools) фінансового помічника з Pydantic-схемами."""
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator

from data import (ACCOUNT_TYPES, ACCOUNTS, SUPPORTED_CURRENCIES, 
                  EXCHANGE_RATES)


# ══ Tool 1: get_balances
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
        v = _normalize_currency(v)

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


# ══ Tool 2: convert_currency
class ConvertInput(BaseModel):
    """Параметри для конвертації валюти."""

    amount: float = Field(
        description="Сума для конвертації у валюті from_currency. Має бути більше 0.",
    )
    from_currency: str = Field(
        description="Код валюти, З якої конвертуємо: UAH, USD або EUR.",
    )
    to_currency: str = Field(
        description="Код валюти, В яку конвертуємо: UAH, USD або EUR.",
    )

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Сума має бути більше 0, отримано: {v}")
        return v

    @field_validator("from_currency", "to_currency")
    @classmethod
    def validate_currencies(cls, v: str) -> str:
        return _normalize_currency(v)

    @model_validator(mode="after")
    def currencies_differ(self):
        # Порівнюємо вже нормалізовані значення ("usd" і "USD" вважаються однаковими)
        if self.from_currency == self.to_currency:
            raise ValueError(
                f"Валюти однакові ({self.from_currency} → {self.to_currency}): "
                "конвертація не потрібна, сума вже в потрібній валюті."
            )
        return self


def _normalize_currency(v: str) -> str:
    """Привести код валюти до стандартного вигляду та перевірити його."""
    v = v.strip().upper()
    if v not in SUPPORTED_CURRENCIES:
        raise ValueError(
            f"Непідтримувана валюта '{v}'. "
            f"Доступні: {', '.join(SUPPORTED_CURRENCIES)}"
        )
    return v


@tool(args_schema=ConvertInput)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертувати суму з однієї валюти в іншу за поточним курсом.

    Використовуйте, коли потрібно перерахувати суму в іншу валюту,
    наприклад, щоб отримати загальну суму коштів в одній валюті
    після виклику get_balances. Валюти мають відрізнятися.

    Args:
        amount: Сума (> 0) у валюті from_currency.
        from_currency: Код валюти, З якої конвертуємо (UAH, USD, EUR).
        to_currency: Код валюти, В яку конвертуємо (UAH, USD, EUR).

    Returns:
        Рядок з результатом конвертації та використаним курсом.
    """
    # Курси задані відносно гривні, тому конвертуємо через UAH
    amount_in_uah = amount * EXCHANGE_RATES[from_currency]
    result = amount_in_uah / EXCHANGE_RATES[to_currency]

    rate = EXCHANGE_RATES[from_currency] / EXCHANGE_RATES[to_currency]

    return (
        f"{amount:,.2f} {from_currency} = {result:,.2f} {to_currency} "
        f"(курс: 1 {from_currency} = {rate:.4f} {to_currency})"
    )
