"""
Task 1 - Rule-Based Chatbot
===========================
A simple chatbot that answers using predefined rules.
Each rule is a regular-expression pattern plus a list of possible replies.
The first rule whose pattern matches the user's message wins.

Run:  python chatbot.py
"""

import random
import re
from datetime import datetime


class RuleBasedChatbot:
    def __init__(self, name="RuleBot"):
        self.name = name
        self.user_name = None
        # Each rule: (compiled regex, list of replies OR a function(match) -> str)
        self.rules = [
            (r"\b(hi|hello|hey|hola|good (morning|afternoon|evening))\b",
             ["Hello{name}! How can I help you today?",
              "Hi{name}! What would you like to talk about?",
              "Hey{name}! Nice to see you."]),
            (r"\bhow are you\b",
             ["I'm just a bunch of if-else rules, but I'm doing great! How about you?",
              "Running smoothly, thanks for asking!"]),
            (r"\b(i'?m|i am) (fine|good|great|ok|okay|well)\b",
             ["Glad to hear that!", "Awesome! What can I do for you?"]),
            (r"\b(sad|unhappy|depressed|bad day|upset)\b",
             ["I'm sorry you feel that way. Talking to a friend can really help.",
              "That sounds tough. Want to tell me more about it?"]),
            (r"\bmy name is (\w+)|\bi am (\w+)$|\bi'm (\w+)$", self._remember_name),
            (r"\bwhat('?s| is) my name\b", self._tell_name),
            (r"\bwhat('?s| is) your name\b|\bwho are you\b",
             [f"I'm {name}, a rule-based chatbot built with pattern matching."]),
            (r"\b(what can you do|help|features)\b",
             ["I can greet you, remember your name, tell the time/date, do simple math "
              "(e.g. 'what is 5 * 3'), tell jokes and answer basic questions about AI."]),
            (r"\bwhat('?s| is) the time\b|\btime now\b|\bcurrent time\b",
             lambda m: f"It's {datetime.now().strftime('%I:%M %p')}."),
            (r"\b(what('?s| is) the date|today'?s date|what day is it)\b",
             lambda m: f"Today is {datetime.now().strftime('%A, %d %B %Y')}."),
            (r"(-?\d+(?:\.\d+)?)\s*([+\-*/x])\s*(-?\d+(?:\.\d+)?)", self._calculate),
            (r"\b(joke|funny)\b",
             ["Why do programmers prefer dark mode? Because light attracts bugs!",
              "Why did the neural network break up? It lost its connection.",
              "There are 10 kinds of people: those who understand binary and those who don't."]),
            (r"\bwhat is (ai|artificial intelligence)\b",
             ["Artificial Intelligence is the field of building machines that can perform "
              "tasks that normally need human intelligence, like understanding language or recognising images."]),
            (r"\bwhat is (ml|machine learning)\b",
             ["Machine Learning is a branch of AI where systems learn patterns from data "
              "instead of being explicitly programmed."]),
            (r"\bwhat is (nlp|natural language processing)\b",
             ["NLP lets computers understand and generate human language - like me, in a very simple way!"]),
            (r"\bweather\b",
             ["I can't check live weather, but I hope it's sunny where you are!"]),
            (r"\b(thank you|thanks|thx)\b",
             ["You're welcome!", "Happy to help!", "Anytime!"]),
            (r"\b(bye|goodbye|see you|exit|quit)\b",
             ["Goodbye{name}! Have a great day."]),
        ]
        self.rules = [(re.compile(p, re.IGNORECASE), r) for p, r in self.rules]
        self.fallbacks = [
            "Sorry, I didn't understand that. Try typing 'help'.",
            "Hmm, I'm not sure how to respond. Can you rephrase?",
            "Interesting! Tell me more, or type 'help' to see what I can do.",
        ]

    # ---- rule handlers -------------------------------------------------
    def _remember_name(self, match):
        name = next(g for g in match.groups() if g)
        self.user_name = name.capitalize()
        return f"Nice to meet you, {self.user_name}!"

    def _tell_name(self, match):
        if self.user_name:
            return f"Your name is {self.user_name}."
        return "You haven't told me your name yet. Say 'My name is ...'."

    @staticmethod
    def _calculate(match):
        a, op, b = float(match.group(1)), match.group(2), float(match.group(3))
        if op in "*x":
            result = a * b
        elif op == "+":
            result = a + b
        elif op == "-":
            result = a - b
        else:
            if b == 0:
                return "I can't divide by zero!"
            result = a / b
        result = int(result) if result == int(result) else round(result, 4)
        return f"The answer is {result}."

    # ---- main API --------------------------------------------------------
    def respond(self, message: str) -> str:
        message = message.strip()
        if not message:
            return "Please type something."
        for pattern, reply in self.rules:
            match = pattern.search(message)
            if match:
                if callable(reply):
                    return reply(match)
                text = random.choice(reply)
                return text.format(name=f" {self.user_name}" if self.user_name else "")
        return random.choice(self.fallbacks)

    @staticmethod
    def is_exit(message: str) -> bool:
        return re.search(r"\b(bye|goodbye|exit|quit)\b", message, re.IGNORECASE) is not None


def main():
    bot = RuleBasedChatbot()
    print(f"{bot.name}: Hi! I'm {bot.name}. Type 'help' to see what I can do, 'bye' to exit.")
    while True:
        try:
            user = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print(f"\n{bot.name}: Goodbye!")
            break
        print(f"{bot.name}: {bot.respond(user)}")
        if bot.is_exit(user):
            break


if __name__ == "__main__":
    main()
