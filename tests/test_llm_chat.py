from service.llm_chat import price_filter


def test_price_filter():
    """Проверяем извлечение максимальной цены."""

    question = "Найди квартиру до 6 миллионов рублей"

    result = price_filter(question)

    assert result["field"] == "meta.price"
    assert result["operator"] == "<="
    assert result["value"] == 6000000


def test_price_filter_without_price():
    """Проверяем вопрос без ограничения стоимости."""

    question = "Найди квартиру рядом с парком"

    result = price_filter(question)

    assert result is None
