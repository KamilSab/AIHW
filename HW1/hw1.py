"""ДЗ 1. Распознавание рукописных цифр из набора sklearn digits."""

from pathlib import Path

import matplotlib
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

matplotlib.use("Agg")  # Можно сохранять графики без графического интерфейса.
import matplotlib.pyplot as plt


SEED = 42
EPOCHS = 40
BATCH_SIZE = 64
OUTPUT_DIR = Path(__file__).resolve().parent


def load_data():
    pixels, labels = load_digits(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        pixels, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    # По описанию digits яркость пикселя лежит в [0, 16]. Статистика
    # отложенной выборки для приведения к диапазону [0, 1] не нужна.
    return (
        torch.tensor(x_train, dtype=torch.float32) / 16,
        torch.tensor(x_test, dtype=torch.float32) / 16,
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(y_test, dtype=torch.long),
    )


@torch.no_grad()
def evaluate(model, criterion, x, y):
    model.eval()
    logits = model(x)
    loss = criterion(logits, y).item()
    accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, accuracy


def plot_metrics(train_history, test_history):
    epochs = range(1, len(train_history) + 1)
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for history, label, style in (
        (train_history, "Обучающая", "-"),
        (test_history, "Отложенная", "--"),
    ):
        losses, accuracies = zip(*history)
        loss_ax.plot(epochs, losses, style, label=label, linewidth=2)
        acc_ax.plot(epochs, [100 * a for a in accuracies], style, label=label, linewidth=2)

    loss_ax.set(title="Потери (loss)", ylabel="Средняя кросс-энтропия", ylim=(0, None))
    acc_ax.set(title="Точность (accuracy)", ylabel="Верные ответы, %", ylim=(None, 101))
    for ax in (loss_ax, acc_ax):
        ax.set_xlabel("Эпоха")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(OUTPUT_DIR / "metrics.png", dpi=160)
    plt.close(fig)


@torch.no_grad()
def show_predictions(model, x, y):
    model.eval()
    probabilities = torch.softmax(model(x), dim=1)
    confidence, predicted = probabilities.max(dim=1)

    print("\nПримеры из отложенной выборки:")
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5), layout="constrained")
    fig.suptitle("Рукописные цифры: прогноз и вероятность выбранного класса", fontsize=14)
    for i, ax in enumerate(axes.flat):
        actual = y[i].item()
        digit = predicted[i].item()
        probability = confidence[i].item()
        print(f"{i + 1}. Ответ: {actual}, прогноз: {digit}, вероятность: {probability:.2%}")
        ax.imshow(x[i].reshape(8, 8).numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(
            f"Ответ: {actual}\nПрогноз: {digit} ({probability:.2%})",
            color="black" if actual == digit else "firebrick",
            fontsize=11,
        )
        ax.axis("off")
    fig.savefig(OUTPUT_DIR / "predictions.png", dpi=160)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x_train, x_test, y_train, y_test = load_data()
    print(f"Обучающая выборка: {len(y_train)}, отложенная: {len(y_test)}")

    # Вход: 8 × 8 пикселей. Выход: по одному логиту для каждой цифры 0–9.
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    # CrossEntropyLoss сама применяет log-softmax к логитам.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    train_history, test_history = [], []

    print("Эпоха | Обучающая: loss / accuracy | Отложенная: loss / accuracy")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for indices in torch.randperm(len(y_train)).split(BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(x_train[indices])
            loss = criterion(logits, y_train[indices])
            loss.backward()
            optimizer.step()

        # Обе выборки оцениваем с одними и теми же весами в конце эпохи.
        train_loss, train_acc = evaluate(model, criterion, x_train, y_train)
        test_loss, test_acc = evaluate(model, criterion, x_test, y_test)
        train_history.append((train_loss, train_acc))
        test_history.append((test_loss, test_acc))
        print(f"{epoch:5} | {train_loss:12.4f} / {train_acc:7.2%}     | {test_loss:12.4f} / {test_acc:7.2%}")

    plot_metrics(train_history, test_history)
    show_predictions(model, x_test[:8], y_test[:8])
    print(f"\nГрафики и примеры сохранены в {OUTPUT_DIR}: metrics.png, predictions.png")


if __name__ == "__main__":
    main()