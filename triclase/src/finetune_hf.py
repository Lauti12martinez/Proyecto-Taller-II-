import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

RANDOM_STATE = 42
CLASS_NAMES = {
    "triclase": ["Negativo (0)", "Neutral (1)", "Positivo (2)"],
    "biclase": ["Negativo (0)", "Positivo (1)"],
}
ID2LABEL = {
    "triclase": {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"},
    "biclase": {0: "NEGATIVE", 1: "POSITIVE"},
}
LABEL2ID = {
    "triclase": {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2},
    "biclase": {"NEGATIVE": 0, "POSITIVE": 1},
}


class ReviewDataset(Dataset):
    # Dataset liviano de resenas crudas y etiquetas enteras para DataLoader.
    def __init__(self, texts, labels):
        self.texts = list(texts)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.texts[idx], int(self.labels[idx])


def load_split_texts(approach):
    # Carga textos crudos y etiquetas respetando el orden exacto de train_test_split.csv.
    df = pd.read_csv(f"{approach}/data/processed/amazon_reviews_clean.csv", usecols=["id", "text", "sentiment"])
    df["text"] = df["text"].fillna("").astype(str)
    split_df = pd.read_csv(f"{approach}/data/processed/train_test_split.csv")

    train_df = split_df[split_df["split"] == "train"][["id"]].merge(df, on="id", how="left", sort=False)
    test_df = split_df[split_df["split"] == "test"][["id"]].merge(df, on="id", how="left", sort=False)
    if train_df["sentiment"].isna().any() or test_df["sentiment"].isna().any():
        raise ValueError("Se encontraron ids sin coincidencia en amazon_reviews_clean.csv.")

    y_train = train_df["sentiment"].to_numpy()
    y_test = test_df["sentiment"].to_numpy()
    y_test_path = Path(f"{approach}/data/vectorized/y_test.npy")
    if y_test_path.exists() and not np.array_equal(y_test, np.load(y_test_path)):
        raise ValueError("Las etiquetas del split test no coinciden con y_test.npy.")

    return train_df["text"].tolist(), y_train, test_df["text"].tolist(), y_test


def make_collate_fn(tokenizer, max_length):
    # Tokeniza dinamicamente por lote con padding al maximo del batch para acelerar GPU.
    def collate(batch):
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded

    return collate


def evaluate_model(model, loader, device, use_amp, amp_dtype):
    # Evalua predicciones sin gradientes sobre validacion, test o banco adversarial.
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(**inputs).logits
            preds.append(logits.argmax(dim=-1).cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(preds), np.concatenate(targets)


def main():
    parser = argparse.ArgumentParser(description="Fine-tuning de Transformer en GPU sin tocar test hasta el cierre.")
    parser.add_argument("--enfoque", dest="approach", choices=["triclase", "biclase"], default="triclase")
    parser.add_argument("--model", default="microsoft/deberta-v3-small")
    parser.add_argument("--train-size", type=int, default=30000, help="Submuestra estratificada de train (0 = todo).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    approach = args.approach
    class_names = CLASS_NAMES[approach]
    output_dir = Path(args.output_dir or f"{approach}/models/hf_finetuned")
    reports_dir = Path(f"{approach}/reports")
    vectorized_dir = Path(f"{approach}/data/vectorized")
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    vectorized_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    use_amp = is_cuda and "deberta" not in args.model.lower()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f">> FINE-TUNING {args.model} ({approach.upper()}) | Dispositivo: {device} | AMP: {amp_dtype if use_amp else 'fp32+tf32'}")

    x_train, y_train, x_test, y_test = load_split_texts(approach)
    if 0 < args.train_size < len(y_train):
        x_train, _, y_train, _ = train_test_split(
            x_train, y_train, train_size=args.train_size, stratify=y_train, random_state=RANDOM_STATE
        )

    # Split interno 90/10 dentro de train para seleccionar la mejor epoca sin peeking en test.
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=0.1, stratify=y_train, random_state=RANDOM_STATE
    )
    print(f"Muestras -> Train interno: {len(y_tr):,} | Validacion interna: {len(y_val):,} | Test: {len(y_test):,}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(class_names),
        id2label=ID2LABEL[approach],
        label2id=LABEL2ID[approach],
        dtype=torch.float32 if not use_amp else "auto",
    ).to(device)

    collate_fn = make_collate_fn(tokenizer, args.max_length)
    train_loader = DataLoader(ReviewDataset(x_tr, y_tr), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=is_cuda)
    val_loader = DataLoader(ReviewDataset(x_val, y_val), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn, pin_memory=is_cuda)
    test_loader = DataLoader(ReviewDataset(x_test, y_test), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn, pin_memory=is_cuda)

    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_tr)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_val_f1 = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(**inputs).logits
                loss = criterion(logits.float(), labels)

            loss_val = float(loss.item())
            if not np.isfinite(loss_val):
                raise RuntimeError("Loss NaN detectado durante el entrenamiento.")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss_val

        val_pred, val_true = evaluate_model(model, val_loader, device, use_amp, amp_dtype)
        val_f1 = f1_score(val_true, val_pred, average="macro")
        print(f"Epoca {epoch}/{args.epochs} | Loss: {total_loss / len(train_loader):.4f} | Val F1-Macro: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    print(f"Entrenamiento completado en {time.perf_counter() - t0:.1f}s. Mejor Val F1: {best_val_f1:.4f}")

    # Evaluacion final sobre el split test reservado cargando el mejor checkpoint guardado.
    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device)
    y_pred_test, _ = evaluate_model(best_model, test_loader, device, use_amp, amp_dtype)
    np.save(vectorized_dir / "y_pred_hf_finetuned.npy", y_pred_test)

    report = classification_report(y_test, y_pred_test, target_names=class_names, output_dict=True, zero_division=0)
    macro = report["macro avg"]
    metrics_df = pd.DataFrame([{
        "model": args.model,
        "representation": "hf_finetuned",
        "accuracy": report["accuracy"],
        "precision_macro": macro["precision"],
        "recall_macro": macro["recall"],
        "f1_macro": macro["f1-score"],
        "cv_f1_mean": np.nan,
        "cv_f1_std": np.nan,
    }]).round(6)
    metrics_df.to_csv(reports_dir / "metrics_hf_finetuned.csv", index=False)

    print("\n>> RESULTADOS EN TEST RESERVADO:")
    print(classification_report(y_test, y_pred_test, target_names=class_names, digits=4, zero_division=0))

    adv_path = Path("data/external/adversarial_test.csv")
    if adv_path.exists():
        adv_df = pd.read_csv(adv_path)
        if approach == "biclase":
            adv_df = adv_df[adv_df["sentiment"] != 1].copy()
            adv_df["sentiment"] = adv_df["sentiment"].replace({2: 1})
        adv_texts = adv_df["text"].fillna("").astype(str).tolist()
        adv_loader = DataLoader(ReviewDataset(adv_texts, adv_df["sentiment"].to_numpy()), batch_size=32, shuffle=False, collate_fn=collate_fn)
        adv_pred, adv_true = evaluate_model(best_model, adv_loader, device, use_amp, amp_dtype)
        print(f"Adversarial F1-Macro ({len(adv_true)} oraciones): {f1_score(adv_true, adv_pred, average='macro'):.4f}")


if __name__ == "__main__":
    main()
