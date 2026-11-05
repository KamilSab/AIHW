"""ДЗ 2. Предсказание следующего слова в «Сказке о царе Салтане».

Python 3.12 и PyTorch 2.x. Исходный saltan.txt в Windows-1251 лежит рядом.
Запуск из папки работы, без сети:
    python3 words.py
    python3 words.py --prompt "Три девицы под окном" --words 20

Сравнивать результаты при одинаковых версии PyTorch, CPU и параметрах.
На одной сказке сеть может запоминать и воспроизводить целые строфы.
"""

import argparse
from difflib import get_close_matches
from pathlib import Path
import re
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F


SEED = 42
STEPS = 16  # слов в одном фрагменте
BATCH_SIZE = 16
EPOCHS = 16
UNKNOWN = 0  # нулевой вектор для незнакомого слова и дополнения в конце


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    # «батюшки-царя» — одно слово; тире между словами не входит в токен.
    return re.findall(r"[а-яё]+(?:-[а-яё]+)*", text)


def read_poem() -> list[str]:
    text = Path(__file__).with_name("saltan.txt").read_text(encoding="cp1251")
    # Убираем сведения об издании, заголовок и приписку сайта после сказки.
    start = text.index("Три девицы под окном")
    end = text.index("\n1831", start)
    return tokenize(text[start:end])


class WordRNN(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 48, padding_idx=UNKNOWN)
        self.rnn = nn.RNN(input_size=48, hidden_size=96, batch_first=True)
        self.output = nn.Linear(96, vocab_size)

    def forward(self, ids, hidden=None):
        states, hidden = self.rnn(self.embedding(ids), hidden)
        return self.output(states), hidden


def fragments(ids: torch.Tensor) -> torch.Tensor:
    # В каждом окне 16 входов и ещё одно слово для последней цели.
    # Соседние окна имеют одно общее слово, поэтому не теряются переходы.
    padding = (1 - len(ids)) % STEPS
    return F.pad(ids, (0, padding), value=UNKNOWN).unfold(0, STEPS + 1, STEPS)


def next_word_loss(model, batch):
    # «три девицы под» -> «девицы под окном»: прогноз на каждом шаге.
    logits, _ = model(batch[:, :-1])
    targets = batch[:, 1:]
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=UNKNOWN)


def train(model, train_ids, valid_ids):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    training = fragments(train_ids)
    validation = fragments(valid_ids)
    known = (valid_ids[1:] != UNKNOWN).sum().item()
    print(f"На проверке loss считается по {known} из {len(valid_ids) - 1} целей: "
          "неизвестные слова пропускаются как цели.")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(training)).split(BATCH_SIZE):
            batch = training[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = next_word_loss(model, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = (batch[:, 1:] != UNKNOWN).sum().item()
            total_loss += loss.item() * count

        model.eval()
        with torch.no_grad():
            valid_loss = next_word_loss(model, validation).item()
        print(f"Эпоха {epoch:2d}/{EPOCHS}: train loss = {total_loss / (len(train_ids) - 1):.3f}, "
              f"validation loss = {valid_loss:.3f}")


@torch.inference_mode()
def generate(model, prompt_ids, vocabulary, count):
    model.eval()
    generator = torch.Generator().manual_seed(SEED)
    ids = torch.tensor([prompt_ids])
    result = [vocabulary[i] for i in prompt_ids]
    hidden = None
    for _ in range(count):
        # Сначала читаем всю затравку, дальше — по слову с сохранением памяти.
        logits, hidden = model(ids, hidden)
        scores, indices = logits[0, -1, 1:].topk(5)  # без служебного индекса 0
        probabilities = torch.softmax(scores / 0.75, dim=0)
        choice = torch.multinomial(probabilities, 1, generator=generator)
        ids = (indices[choice] + 1).view(1, 1)
        result.append(vocabulary[ids.item()])
    return " ".join(result).capitalize()


def main():
    parser = argparse.ArgumentParser(description="Обучить RNN и продолжить фразу словами из сказки")
    parser.add_argument("--prompt", default="Ветер по морю гуляет", help="начальные слова в кавычках")
    parser.add_argument("--words", type=int, default=30, help="число новых слов (по умолчанию 30)")
    args = parser.parse_args()
    if args.words < 1:
        parser.error("--words должно быть положительным числом")

    words = read_poem()
    split = int(len(words) * 0.9)
    train_words, valid_words = words[:split], words[split:]
    vocabulary = ["<unk>"] + sorted(set(train_words))
    word_id = {word: i for i, word in enumerate(vocabulary)}

    prompt = tokenize(args.prompt)
    if not prompt:
        parser.error("Введите начальные слова по-русски, например --prompt 'Князь Гвидон'")
    for word in prompt:
        if word not in word_id:
            similar = get_close_matches(word, word_id, n=3)
            hint = f" Похожие слова: {', '.join(similar)}." if similar else ""
            parser.error(f"Слова «{word}» нет в обучающей части сказки.{hint} "
                         "Замените его в --prompt или запустите без аргументов.")

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    print(f"PyTorch {torch.__version__}, CPU, seed = {SEED}")
    print(f"Обучение: {len(train_words)} слов, проверка: {len(valid_words)}, "
          f"словарь: {len(vocabulary) - 1} разных слов.")
    train_ids = torch.tensor([word_id[word] for word in train_words])
    valid_ids = torch.tensor([word_id.get(word, UNKNOWN) for word in valid_words])
    model = WordRNN(len(vocabulary))
    train(model, train_ids, valid_ids)
    print(f"\nЗатравка: {' '.join(prompt)}. Новых слов: {args.words}.")
    print(generate(model, [word_id[word] for word in prompt], vocabulary, args.words))


if __name__ == "__main__":
    main()