"""
Распознавание дорожных знаков с использованием многозадачной CNN
Классификация: тип знака (20 классов) + освещенность (4 класса)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import time


def load_data():
    """Загрузка данных из .npy файлов"""
    X = np.load('X.npy')
    y_symbol = np.load('y_symbol.npy')
    y_lighting = np.load('y_lighting.npy')

    class_names = [f"Класс_{i}" for i in range(1, 21)]
    lighting_names = ['утро', 'день', 'вечер', 'ночь']

    print(f"Загружено {len(X)} изображений")
    print(f"Размер: {X.shape[1]}x{X.shape[2]}x{X.shape[3]}")

    return X, y_symbol, y_lighting, class_names, lighting_names


def split_data(X, y_symbol, y_lighting):
    idx = np.random.permutation(len(X))
    cut = int(len(X) * 0.8)
    tr, te = idx[:cut], idx[cut:]

    return (X[tr], X[te],
            y_symbol[tr], y_symbol[te],
            y_lighting[tr], y_lighting[te])


class TrafficSignCNN(nn.Module):
    def __init__(self, num_symbols=20, num_lighting=4):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU()
        )

        self.symbol_branch = nn.Linear(128, num_symbols)
        self.lighting_branch = nn.Linear(128, num_lighting)

    def forward(self, x):
        x = self.features(x)
        x = self.fc(x)
        return self.symbol_branch(x), self.lighting_branch(x)

    def save(self, path="model.pt"):
        torch.save(self.state_dict(), path)

    def load(self, path="model.pt", device="cpu"):
        self.load_state_dict(torch.load(path, map_location=device))


def train_epoch(model, loader, optimizer, loss_fn, device, epoch, log_every=50):
    model.train()

    for i, (xb, ys, yl) in enumerate(loader):
        xb, ys, yl = xb.to(device), ys.to(device), yl.to(device)

        sym, light = model(xb)
        loss = loss_fn(sym, ys) + loss_fn(light, yl)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % log_every == 0:
            print(f"Батч {i:04d} | Ошибка={loss.item():.4f}")


def evaluate(model, loader, device):
    model.eval()
    correct_sym, correct_light, total = 0, 0, 0

    with torch.no_grad():
        for xb, ys, yl in loader:
            xb, ys, yl = xb.to(device), ys.to(device), yl.to(device)

            sym, light = model(xb)
            sym_pred = F.softmax(sym, dim=1).argmax(1)
            light_pred = F.softmax(light, dim=1).argmax(1)

            correct_sym += (sym_pred == ys).sum().item()
            correct_light += (light_pred == yl).sum().item()
            total += xb.size(0)

    return correct_sym / total, correct_light / total


def visualize(model, X, y_sym, y_light, class_names, lighting_names, device):
    model.eval()
    idx = np.random.choice(len(X), 10, False)
    Xs = torch.tensor(X[idx]).to(device)

    with torch.no_grad():
        sym, light = model(Xs)
        sym_pred = F.softmax(sym, dim=1).argmax(1).cpu().numpy()
        light_pred = F.softmax(light, dim=1).argmax(1).cpu().numpy()

    plt.figure(figsize=(15, 6))
    for i, j in enumerate(idx):
        plt.subplot(2, 5, i + 1)
        img = X[j].transpose(1, 2, 0)
        img = np.clip(img, 0, 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(
            f"Предсказанное:{class_names[sym_pred[i]]}/{lighting_names[light_pred[i]]}\n"
            f"Истинное:{class_names[y_sym[j]]}/{lighting_names[y_light[j]]}",
            fontsize=8,
            color="green" if sym_pred[i] == y_sym[j]
                and light_pred[i] == y_light[j] else "red"
        )
    plt.tight_layout()
    plt.show()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Используется: {device}")

    # Загрузка данных
    X, y_symbol, y_lighting, class_names, lighting_names = load_data()

    # Разделение данных
    Xtr, Xte, ystr, yste, yltr, ylte = split_data(X, y_symbol, y_lighting)

    # Создание DataLoader
    train_loader = DataLoader(
        TensorDataset(torch.tensor(Xtr), torch.tensor(ystr), torch.tensor(yltr)),
        batch_size=64, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(Xte), torch.tensor(yste), torch.tensor(ylte)),
        batch_size=64
    )

    # Модель
    model = TrafficSignCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Выбор режима
    print("\n0 - Обучить модель")
    print("1 - Загрузить модель")
    choice = input("> ")

    if choice == "1":
        model.load("model.pt", device)
        visualize(model, Xte, yste, ylte, class_names, lighting_names, device)
        return

    elif choice == "0":
        epochs = 10
        for ep in range(epochs):
            start = time.time()
            print(f"\n======== ЭПОХА {ep + 1} ========")

            train_epoch(model, train_loader, optimizer, loss_fn, device, ep)
            sym_acc, light_acc = evaluate(model, test_loader, device)

            print(f"\n--- РЕЗУЛЬТАТ ЭПОХИ ---")
            print(f"Знаки: {sym_acc * 100:.3f}%")
            print(f"Освещенность: {light_acc * 100:.3f}%")
            print(f"Время: {time.time() - start:.1f} сек")

        model.save("model.pt")

        # Финальная оценка
        sym_acc, light_acc = evaluate(model, test_loader, device)
        print("\n" + "=" * 40)
        print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
        print("=" * 40)
        print(f"Знаки (20 классов): {sym_acc * 100:.3f}%")
        print(f"Освещенность (4 класса): {light_acc * 100:.3f}%")

        visualize(model, Xte, yste, ylte, class_names, lighting_names, device)

    else:
        print("Неверный выбор")


if __name__ == "__main__":
    main()