# AI Projects – Tasks 1 to 5

| # | Project | Folder | Key techniques |
|---|---|---|---|
| 1 | Rule-Based Chatbot | `Task1_RuleBased_Chatbot` | Regex pattern matching, if-else rules, conversation state |
| 2 | Tic-Tac-Toe AI | `Task2_TicTacToe_AI` | Minimax, Alpha-Beta pruning (unbeatable) |
| 3 | Image Captioning | `Task3_Image_Captioning` | Pre-trained ResNet-50 encoder + LSTM decoder, beam search |
| 4 | Recommendation System | `Task4_Recommendation_System` | Content-based (TF-IDF), item-item collaborative filtering, hybrid |
| 5 | Face Detection & Recognition | `Task5_Face_Detection_Recognition` | Haar cascade, YuNet CNN detector, SFace (ArcFace-style) embeddings |

## Quick start
```
pip install -r requirements.txt

cd Task1_RuleBased_Chatbot && python chatbot.py
cd Task2_TicTacToe_AI && python tictactoe.py
cd Task4_Recommendation_System && python recommender.py
cd Task5_Face_Detection_Recognition && python download_models.py && python face_app.py detect --image your_photo.jpg
cd Task3_Image_Captioning && python train.py   # needs the Flickr8k dataset, see its README
```

Each folder has its own README with details. Tasks 1, 2 and 4 include pytest tests (`python -m pytest -q` inside the folder).

Requires Python 3.9+.
