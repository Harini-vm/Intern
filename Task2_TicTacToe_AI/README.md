# Task 2 – Tic-Tac-Toe AI (Minimax + Alpha-Beta Pruning)

Play Tic-Tac-Toe against an **unbeatable** AI in the terminal.

## Run
```
python tictactoe.py
```
Pick X (goes first) or O, then enter positions 1–9.

## Test
```
python -m pytest -q
```
The tests play **every possible human strategy** against the AI (as first and second player) and verify the human never wins.

## How it works
- **Minimax** explores the full game tree. The AI is the *maximizer*, the human the *minimizer*.
- Scores: AI win = `10 - depth`, human win = `depth - 10`, draw = `0`. Using depth makes the AI win as fast as possible and lose (never happens) as slowly as possible.
- **Alpha-Beta Pruning** skips branches that cannot change the final decision (`beta <= alpha`), cutting the search from ~550,000 nodes to a few thousand on the first move. The AI prints how many positions it searched each turn.
