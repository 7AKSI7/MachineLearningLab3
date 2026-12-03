import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import inverse_y


class SingleLayerPerceptron(nn.Module):
    def __init__(self, in_features: int, out_features: int, activation_name: str = "tanh"):
        super().__init__()
        activations = {
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
            "leaky_relu": nn.LeakyReLU(0.1),
            "none": nn.Identity(),
        }
        self.act = activations.get(activation_name, nn.Tanh())
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(self.act(x))


class MLPRegressorNet(nn.Module):
    def __init__(self, in_features: int, out_features: int, hidden_dims=(64, 32), dropout: float = 0.05):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepResidualNet(nn.Module):
    """Глубокая архитектура с остаточными связями и LayerNorm для прогнозирования рядов."""

    def __init__(self, in_features: int, out_features: int, width: int = 64, dropout: float = 0.05):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.block2 = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.LayerNorm(width // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width // 2, width // 2),
            nn.LayerNorm(width // 2),
        )
        self.skip_proj = nn.Linear(width, width // 2)
        self.act = nn.SiLU()
        self.head = nn.Linear(width // 2, out_features)

    def forward(self, x):
        h = self.input_proj(x)
        h = self.act(h + self.block1(h))
        h = self.act(self.skip_proj(h) + self.block2(h))
        return self.head(h)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _train_and_eval_net(
    model: nn.Module,
    scaled_splits: dict,
    raw_splits: dict,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cpu",
    shuffle_train: bool = True,
):
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_tr = torch.tensor(scaled_splits["X_train"], dtype=torch.float32)
    Y_tr = torch.tensor(scaled_splits["Y_train"], dtype=torch.float32)
    X_va = torch.tensor(scaled_splits["X_val"], dtype=torch.float32, device=device)
    Y_va = torch.tensor(scaled_splits["Y_val"], dtype=torch.float32, device=device)
    X_te = torch.tensor(scaled_splits["X_test"], dtype=torch.float32, device=device)

    loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=shuffle_train)

    history = {"train_loss": [], "val_loss": [], "val_mae": []}
    best_state = None
    best_val_loss = np.inf

    for _ in range(epochs):
        model.train()
        batch_losses = []
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_out = model(X_va)
            v_loss = criterion(val_out, Y_va).item()
            v_mae = torch.mean(torch.abs(val_out - Y_va)).item()

        history["train_loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(float(v_loss))
        history["val_mae"].append(float(v_mae))

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    scaler_Y = scaled_splits["scaler_Y"]
    with torch.no_grad():
        pred_tr = inverse_y(
            model(torch.tensor(scaled_splits["X_train"], dtype=torch.float32, device=device)).cpu().numpy(),
            scaler_Y,
        )
        pred_va = inverse_y(model(X_va).cpu().numpy(), scaler_Y)
        pred_te = inverse_y(model(X_te).cpu().numpy(), scaler_Y)

    return {
        "train": pred_tr,
        "val": pred_va,
        "test": pred_te,
        "raw_y": {
            "train": raw_splits["Y_train"],
            "val": raw_splits["Y_val"],
            "test": raw_splits["Y_test"],
        },
        "history": history,
        "params": count_parameters(model),
        "best_val_loss": float(best_val_loss),
    }


def plot_training_curves(history: dict, title: str, out_path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss (MSE)")
    ax1.plot(epochs, history["val_loss"], label="Val Loss (MSE)")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Эпоха")
    ax1.set_ylabel("MSE")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(epochs, history["val_mae"], label="Val MAE (scaled)", color="tab:green")
    ax2.set_title(f"{title} — Val MAE")
    ax2.set_xlabel("Эпоха")
    ax2.set_ylabel("MAE")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_neural_horizon(
    scaled_splits: dict,
    raw_splits: dict,
    horizon: int,
    epochs: int,
    batch_size: int,
    out_dir,
    seed: int = 42,
):
    """Обучает однослойный персептрон, MLP и глубокую сеть для заданного горизонта (1 или 7 шагов)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    in_features = scaled_splits["X_train"].shape[1]

    # 1. Однослойный персептрон с подбором функции активации по валидации
    best_slp_res, best_slp_loss = None, np.inf
    best_act = "tanh"
    for act in ["tanh", "relu", "gelu", "leaky_relu"]:
        net = SingleLayerPerceptron(in_features, horizon, activation_name=act)
        res = _train_and_eval_net(
            net, scaled_splits, raw_splits, epochs=epochs, batch_size=batch_size, lr=1e-3, device=device
        )
        if res["best_val_loss"] < best_slp_loss:
            best_slp_loss, best_slp_res, best_act = res["best_val_loss"], res, act
    best_slp_res["detail"] = f"act={best_act}"

    # 2. Многослойный персептрон (MLP) с подбором числа скрытых слоёв
    best_mlp_res, best_mlp_loss = None, np.inf
    best_arch = (64, 32)
    for arch in [(64,), (64, 32), (128, 64, 32)]:
        net = MLPRegressorNet(in_features, horizon, hidden_dims=arch, dropout=0.05)
        res = _train_and_eval_net(
            net, scaled_splits, raw_splits, epochs=epochs, batch_size=batch_size, lr=1e-3, device=device
        )
        if res["best_val_loss"] < best_mlp_loss:
            best_mlp_loss, best_mlp_res, best_arch = res["best_val_loss"], res, arch
    best_mlp_res["detail"] = f"arch={best_arch}"

    # 3. Глубокая нейронная сеть произвольной архитектуры (DeepResidualNet)
    deep_net = DeepResidualNet(in_features, horizon, width=64, dropout=0.05)
    deep_res = _train_and_eval_net(
        deep_net,
        scaled_splits,
        raw_splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=1e-3,
        device=device,
    )
    deep_res["detail"] = "ResNet-64"

    tag = f"h{horizon}"
    plot_training_curves(best_slp_res["history"], f"SLP ({best_act}, {tag})", out_dir / f"curves_slp_{tag}.png")
    plot_training_curves(best_mlp_res["history"], f"MLP ({best_arch}, {tag})", out_dir / f"curves_mlp_{tag}.png")
    plot_training_curves(deep_res["history"], f"DeepNet ({tag})", out_dir / f"curves_deep_{tag}.png")

    return {
        f"SLP [{tag}]": best_slp_res,
        f"MLP [{tag}]": best_mlp_res,
        f"Deep Residual Net [{tag}]": deep_res,
    }