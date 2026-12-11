from chatbot import RuleBasedChatbot


def test_greeting():
    reply = RuleBasedChatbot().respond("hello there")
    assert any(w in reply for w in ("Hello", "Hi", "Hey"))


def test_remember_name():
    bot = RuleBasedChatbot()
    assert "Harini" in bot.respond("my name is harini")
    assert "Harini" in bot.respond("what is my name?")


def test_math():
    bot = RuleBasedChatbot()
    assert "15" in bot.respond("what is 5 * 3")
    assert "2.5" in bot.respond("5 / 2")
    assert "zero" in bot.respond("4 / 0")


def test_fallback():
    bot = RuleBasedChatbot()
    assert bot.respond("asdfgh qwerty") in bot.fallbacks


def test_feeling_not_taken_as_name():
    bot = RuleBasedChatbot()
    bot.respond("I am fine")
    assert bot.user_name is None


def test_exit():
    assert RuleBasedChatbot.is_exit("bye")
    assert not RuleBasedChatbot.is_exit("hello")
