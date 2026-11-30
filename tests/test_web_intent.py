import pytest

from localrag.web.intent import as_place_reply, detect, find_place


@pytest.mark.parametrize("message, reason", [
    ("What's the weather in Paris?", "weather"),
    ("Is there a forecast for Berlin this week?", "forecast"),
    ("What is the temperature in Oslo right now?", "temperature"),
    ("Will it rain in London tomorrow?", "rain"),
    ("Any news about the Mars mission?", "news"),
    ("What is the latest iPhone?", "latest"),
    ("What happened today in tech?", "today"),
    ("Who is the current prime minister of Japan?", "current"),
    ("What is the price of gold?", "price"),
    ("How is AAPL stock doing?", "stock"),
    ("What is the USD to EUR exchange rate?", "exchange rate"),
    ("What was the score of the cup final?", "score"),
    ("Who won the election?", "who won"),
    ("Any breaking stories?", "breaking"),
])
def test_live_questions_trigger(message, reason):
    found = detect(message)
    assert found is not None and found.reason == reason


@pytest.mark.parametrize("message", [
    "What is our refund policy?",
    "Summarise chapter 3.",
    "How long does shipping take?",
    "Explain the architecture of this project.",
    "",
])
def test_ordinary_questions_do_not_trigger(message):
    assert detect(message) is None


@pytest.mark.parametrize("message", [
    "What is the latest version in my files?",
    "What does my documents folder say about the weather station?",
    "What is the current price in the document?",
    "According to the report, who won the contract?",
    "Summarise the latest news in the attached file.",
    "What do the sources say about today's forecast?",
    "What price is listed in this PDF?",
])
def test_references_to_own_material_never_trigger(message):
    assert detect(message) is None


@pytest.mark.parametrize("message, place", [
    ("What's the weather in Paris tomorrow?", "Paris"),
    ("weather for today in New York City", "New York City"),
    ("Will it rain in the Hague?", "the Hague"),
    ("How is the London weather", "London"),
    ("weather in paris", "paris"),
])
def test_weather_place_found(message, place):
    found = detect(message)
    assert found.weather and found.place == place


@pytest.mark.parametrize("message", [
    "What's the weather like?",
    "Will it rain tomorrow?",
    "What's the weather in my area?",
    "Weather for today?",
    "Is it going to snow this weekend?",
])
def test_weather_without_place(message):
    found = detect(message)
    assert found is not None and found.weather and found.place is None


def test_forecast_without_time_word_is_not_weather():
    found = detect("What is the sales forecast for Q3?")
    assert found is not None and not found.weather  # still a live trigger, so the user is asked first


def test_time_words_are_not_places():
    assert find_place("rain in the morning") is None
    assert find_place("forecast for tomorrow") is None
    assert find_place("weather for today in Rome") == "Rome"


@pytest.mark.parametrize("reply, place", [
    ("Paris", "Paris"), ("in New York", "New York"), ("Berlin, Germany.", "Berlin, Germany"),
    ("What about tomorrow?", None), ("my files", None), ("latest news", None),
    ("please summarise the whole report for me now", None), ("12345", None),
])
def test_city_reply(reply, place):
    assert as_place_reply(reply) == place
