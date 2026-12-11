"""Unit-тести для інструментів фінансового помічника."""
import pytest
from pydantic import ValidationError

from tools import BalancesInput, ConvertInput,  get_balances, convert_currency


# get_balances: успішні виклики

def test_balances_all_accounts():
    """Без фільтрів — підсумки за всіма валютами."""
    result = get_balances.invoke({})
    assert "196,800 UAH" in result
    assert "4,700 USD" in result
    assert "2,250 EUR" in result


def test_balances_currency_is_normalized():
    """' usd ' з пробілами й малими літерами має сприйматися як USD."""
    result = get_balances.invoke({"currency": " usd "})
    assert "4,700 USD" in result
    assert "UAH" not in result  # інші валюти не потрапили у результат


def test_balances_combined_filters():
    """Обидва фільтри разом: лише готівка в євро."""
    result = get_balances.invoke({"currency": "EUR", "account_type": "cash"})
    assert "Готівка EUR" in result
    assert "Накопичувальний EUR" not in result


def test_balances_no_matches():
    """Валідні фільтри, але таких рахунків немає (карток у доларах немає)."""
    result = get_balances.invoke({"currency": "USD", "account_type": "card"})
    assert "не знайдено" in result


# get_balances: валідація (неуспішні виклики)

def test_balances_invalid_currency():
    """Непідтримувана валюта — помилка з підказкою."""
    with pytest.raises(ValidationError, match="Непідтримувана валюта"):
        BalancesInput(currency="GBP")


def test_balances_invalid_account_type():
    """Невідомий тип рахунку — помилка."""
    with pytest.raises(ValidationError, match="Невідомий тип рахунку"):
        BalancesInput(account_type="deposit")


# ══ convert_currency: успішні виклики

def test_convert_usd_to_eur():
    """150 USD → EUR з нормалізацією (пробіли й малі літери)."""
    result = convert_currency.invoke(
        {"amount": 150, "from_currency": " usd ", "to_currency": " eur "}
    )
    assert "138.09 EUR" in result


def test_convert_usd_to_uah():
    """100 USD → UAH: множення на курс."""
    result = convert_currency.invoke(
        {"amount": 100, "from_currency": "USD", "to_currency": "UAH"}
    )
    assert "4,520.00 UAH" in result


def test_convert_uah_to_usd():
    """Зворотний напрямок: 4520 UAH → USD має дати рівно 100."""
    result = convert_currency.invoke(
        {"amount": 4520, "from_currency": "UAH", "to_currency": "USD"}
    )
    assert "100.00 USD" in result


def test_convert_result_contains_rate():
    """У результаті має бути курс — агент використовує його як джерело."""
    result = convert_currency.invoke(
        {"amount": 1, "from_currency": "EUR", "to_currency": "UAH"}
    )
    assert "курс" in result


# ══ convert_currency: валідація (неуспішні виклики)

@pytest.mark.parametrize("bad_amount", [0, -50, -0.01])
def test_convert_invalid_amount(bad_amount):
    """Нуль і від'ємні суми — помилка."""
    with pytest.raises(ValidationError, match="Сума має бути більше 0"):
        ConvertInput(amount=bad_amount, from_currency="USD", to_currency="UAH")


def test_convert_same_currencies():
    """Однакові валюти після нормалізації ('USD' і ' usd ') — помилка."""
    with pytest.raises(ValidationError, match="Валюти однакові"):
        ConvertInput(amount=100, from_currency="USD", to_currency=" usd ")


def test_convert_unsupported_currency():
    """Непідтримувана валюта — помилка."""
    with pytest.raises(ValidationError, match="Непідтримувана валюта"):
        ConvertInput(amount=100, from_currency="GBP", to_currency="UAH")


def test_convert_missing_field():
    """LLM «забула» передати обов'язкове поле — помилка."""
    with pytest.raises(ValidationError):
        ConvertInput(amount=100, from_currency="USD")  # немає to_currency
