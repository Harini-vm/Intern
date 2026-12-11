"""
Task 2 - Tic-Tac-Toe AI (Minimax + Alpha-Beta Pruning)
======================================================
Play Tic-Tac-Toe against an unbeatable AI in the terminal.

Board positions are numbered 1-9:
     1 | 2 | 3
    ---+---+---
     4 | 5 | 6
    ---+---+---
     7 | 8 | 9

Run:  python tictactoe.py
"""

import math

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
    (0, 4, 8), (2, 4, 6),             # diagonals
]


def winner(board):
    """Return 'X' or 'O' if someone has won, 'draw' if full, else None."""
    for a, b, c in WIN_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    if " " not in board:
        return "draw"
    return None


def available_moves(board):
    return [i for i, cell in enumerate(board) if cell == " "]


def minimax(board, depth, alpha, beta, maximizing, ai, human, stats):
    """Minimax with alpha-beta pruning.

    Score: +10 - depth for an AI win (prefer faster wins),
           -10 + depth for a human win (prefer slower losses), 0 for draw.
    """
    stats["nodes"] += 1
    result = winner(board)
    if result == ai:
        return 10 - depth
    if result == human:
        return depth - 10
    if result == "draw":
        return 0

    if maximizing:
        best = -math.inf
        for move in available_moves(board):
            board[move] = ai
            best = max(best, minimax(board, depth + 1, alpha, beta, False, ai, human, stats))
            board[move] = " "
            alpha = max(alpha, best)
            if beta <= alpha:  # prune
                break
        return best
    else:
        best = math.inf
        for move in available_moves(board):
            board[move] = human
            best = min(best, minimax(board, depth + 1, alpha, beta, True, ai, human, stats))
            board[move] = " "
            beta = min(beta, best)
            if beta <= alpha:  # prune
                break
        return best


def best_move(board, ai="O", human="X"):
    """Return (index, nodes_searched) of the optimal move for the AI."""
    stats = {"nodes": 0}
    best_score, move = -math.inf, None
    for m in available_moves(board):
        board[m] = ai
        score = minimax(board, 0, -math.inf, math.inf, False, ai, human, stats)
        board[m] = " "
        if score > best_score:
            best_score, move = score, m
    return move, stats["nodes"]


def print_board(board):
    cells = [board[i] if board[i] != " " else str(i + 1) for i in range(9)]
    print()
    for r in range(3):
        print("  " + " | ".join(cells[r * 3:r * 3 + 3]))
        if r < 2:
            print(" ---+---+---")
    print()


def ask_human_move(board):
    while True:
        choice = input("Your move (1-9): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= 9 and board[int(choice) - 1] == " ":
            return int(choice) - 1
        print("Invalid move, try again.")


def play():
    print("=== Tic-Tac-Toe vs Unbeatable AI ===")
    human = input("Choose X or O (X goes first) [X]: ").strip().upper() or "X"
    if human not in ("X", "O"):
        human = "X"
    ai = "O" if human == "X" else "X"
    board = [" "] * 9
    turn = "X"

    while winner(board) is None:
        print_board(board)
        if turn == human:
            board[ask_human_move(board)] = human
        else:
            move, nodes = best_move(board, ai, human)
            board[move] = ai
            print(f"AI plays {move + 1}  (searched {nodes} positions)")
        turn = "O" if turn == "X" else "X"

    print_board(board)
    result = winner(board)
    if result == "draw":
        print("It's a draw!")
    elif result == human:
        print("You win! (this should never happen...)")
    else:
        print("AI wins!")


if __name__ == "__main__":
    while True:
        play()
        if input("Play again? (y/n): ").strip().lower() != "y":
            break
