from tictactoe import best_move, winner, available_moves


def test_takes_winning_move():
    board = ["O", "O", " ",
             "X", "X", " ",
             " ", " ", " "]
    assert best_move(board, "O", "X")[0] == 2


def test_blocks_opponent():
    board = ["X", "X", " ",
             " ", "O", " ",
             " ", " ", " "]
    assert best_move(board, "O", "X")[0] == 2


def _human_cannot_win(board, ai, human, turn):
    """Exhaustively try every human strategy; AI always replies optimally."""
    w = winner(board)
    if w is not None:
        return w != human
    if turn == ai:
        m, _ = best_move(board, ai, human)
        board[m] = ai
        ok = _human_cannot_win(board, ai, human, human)
        board[m] = " "
        return ok
    for m in available_moves(board):
        board[m] = human
        ok = _human_cannot_win(board, ai, human, ai)
        board[m] = " "
        if not ok:
            return False
    return True


def test_ai_unbeatable_as_second_player():
    assert _human_cannot_win([" "] * 9, "O", "X", "X")


def test_ai_unbeatable_as_first_player():
    assert _human_cannot_win([" "] * 9, "X", "O", "X")
