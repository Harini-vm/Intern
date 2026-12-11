# Task 1 – Rule-Based Chatbot

A chatbot that replies using **predefined rules** (regular-expression pattern matching).
Each rule = a regex pattern + replies. The first matching rule answers; otherwise a fallback reply is used.

## Features
- Greetings, small talk, feelings
- Remembers your name (`my name is Harini` → `what is my name?`)
- Time and date
- Simple math (`what is 12 * 4`, `10 / 4`)
- Jokes, basic AI/ML/NLP definitions
- Exit with `bye`

## Run
```
python chatbot.py
```

## Test
```
python -m pytest -q
```

## How it works
1. User text is matched against a list of compiled regex rules in order.
2. A rule's reply is either a random choice from a list or a function (for dynamic answers like time, math, names).
3. Conversation state (the user's name) is stored in the bot object, which shows basic conversation flow.

## Practical
<img width="1397" height="435" alt="image" src="https://github.com/user-attachments/assets/0a7f8aa0-c130-4368-b2e6-9e7367151349" />
