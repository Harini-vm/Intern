# Task 3 – Image Captioning (ResNet-50 + LSTM)

Combines **computer vision** and **NLP**:
- **Encoder:** pre-trained **ResNet-50** (ImageNet) with the classifier removed → 2048-d image feature.
- **Decoder:** an **LSTM** language model. The image feature is fed as the first input, then the words.
- **Inference:** beam search (beam = 3) generates the caption word by word.

## Files
| File | Purpose |
|---|---|
| `model.py` | Vocabulary, EncoderCNN (ResNet-50), DecoderRNN (LSTM + beam search) |
| `train.py` | Extracts & caches image features, trains the decoder, saves `caption_model.pt` |
| `caption.py` | Captions your own images with the trained model |

## Setup
```
pip install -r requirements.txt
```

## Dataset (Flickr8k)
Download Flickr8k from Kaggle (https://www.kaggle.com/datasets/adityajn105/flickr8k) and arrange:
```
data/Flickr8k/Images/*.jpg
data/Flickr8k/captions.txt
```

## Train
```
python train.py --images data/Flickr8k/Images --captions data/Flickr8k/captions.txt --epochs 10
```
The first run downloads ResNet-50 weights and extracts features for all 8,091 images (cached in `captions.txt.features.pt`, ~10–20 min on CPU). Decoder training is then fast. The best model (lowest validation loss) is saved to `caption_model.pt`, and a few validation captions are printed.

## Caption your own images
```
python caption.py my_photo.jpg another.jpg --model caption_model.pt
```

## How it works
1. Image → resize 224×224 → normalise → ResNet-50 → 2048-d feature (encoder frozen).
2. Training uses *teacher forcing*: the LSTM sees `[image, <start>, w1, w2, ...]` and learns to predict `[<start>, w1, w2, ..., <end>]` with cross-entropy loss.
3. At inference the LSTM gets the image and `<start>`, then repeatedly picks the most probable next words (beam search) until `<end>`.

`--no-pretrained` is only for quick smoke tests without downloading weights; don't use it for real training.
