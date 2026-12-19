import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer

from src.text import clean_text, preprocess, tfidf_manual, TicketMLP

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
os.makedirs("models", exist_ok=True)

def main():
    df = pd.read_csv("data/raw/tickets.csv")
    df["clean"] = df["ticket_text"].apply(clean_text)
    df["processed"] = df["ticket_text"].apply(preprocess)

    # 1. Verify manual TF-IDF vs sklearn TfidfVectorizer
    sample_corpus = df["processed"].head(50).tolist()
    sample_term = "late" if "late" in sample_corpus[0].split() else sample_corpus[0].split()[0]
    manual_val = tfidf_manual(sample_corpus, 0, sample_term)
    vec_check = TfidfVectorizer(norm=None, smooth_idf=False)
    mat_check = vec_check.fit_transform(sample_corpus).toarray()
    sklearn_val = mat_check[0, vec_check.vocabulary_[sample_term]]
    print(f"Manual TF-IDF ('{sample_term}'): {manual_val:.6f} | Sklearn unnormalized TF-IDF: {sklearn_val:.6f}")

    # 2. Stratified 80/20 Split
    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df["category"], random_state=SEED
    )

    # ------------------------------------------------------------------
    # MODEL 1: TF-IDF (1,2)-grams + Logistic Regression
    # ------------------------------------------------------------------
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    tfidf_pipe.fit(train_df["processed"], train_df["category"])
    joblib.dump(tfidf_pipe, "models/ticket_tfidf_v1.pkl")

    y_pred_tfidf = tfidf_pipe.predict(test_df["processed"])
    acc_tfidf = accuracy_score(test_df["category"], y_pred_tfidf)
    f1_tfidf = f1_score(test_df["category"], y_pred_tfidf, average="macro")

    print("\n=== MODEL 1: TF-IDF + LOGISTIC REGRESSION ===")
    print(f"Test Accuracy: {acc_tfidf:.4f} | Macro F1: {f1_tfidf:.4f}")
    print("\nClassification Report:\n", classification_report(test_df["category"], y_pred_tfidf))
    labels = sorted(df["category"].unique())
    cm_tfidf = pd.DataFrame(confusion_matrix(test_df["category"], y_pred_tfidf, labels=labels), index=labels, columns=labels)
    print("Confusion Matrix:\n", cm_tfidf.to_markdown())

    # ------------------------------------------------------------------
    # MODEL 2: all-MiniLM-L6-v2 Embeddings + 2-Layer PyTorch MLP
    # ------------------------------------------------------------------
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    X_train_emb = embedder.encode(train_df["clean"].tolist(), show_progress_bar=False)
    X_test_emb = embedder.encode(test_df["clean"].tolist(), show_progress_bar=False)

    label_to_idx = {c: i for i, c in enumerate(labels)}
    idx_to_label = {i: c for i, c in enumerate(labels)}
    y_train_idx = np.array([label_to_idx[c] for c in train_df["category"]])
    y_test_idx = np.array([label_to_idx[c] for c in test_df["category"]])

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_emb, dtype=torch.float32), torch.tensor(y_train_idx, dtype=torch.long)),
        batch_size=32,
        shuffle=True,
    )

    mlp = TicketMLP(input_dim=384, hidden_dim=128, num_classes=len(labels))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3)

    print("\n=== MODEL 2: EMBEDDINGS + PYTORCH MLP (10 EPOCHS) ===")
    print("| Epoch | Train Loss | Test Loss | Test Accuracy |")
    print("| :--- | :--- | :--- | :--- |")
    X_test_t = torch.tensor(X_test_emb, dtype=torch.float32)
    y_test_t = torch.tensor(y_test_idx, dtype=torch.long)

    for epoch in range(1, 11):
        mlp.train()
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = mlp(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        train_loss = total_loss / len(train_df)

        mlp.eval()
        with torch.no_grad():
            test_out = mlp(X_test_t)
            test_loss = criterion(test_out, y_test_t).item()
            preds = test_out.argmax(dim=1).numpy()
            ep_acc = accuracy_score(y_test_idx, preds)
        print(f"| {epoch} | {train_loss:.4f} | {test_loss:.4f} | {ep_acc:.4f} |")

    torch.save({"model_state_dict": mlp.state_dict(), "labels": labels}, "models/ticket_mlp_v1.pt")

    mlp.eval()
    with torch.no_grad():
        y_pred_mlp_idx = mlp(X_test_t).argmax(dim=1).numpy()
    y_pred_mlp = [idx_to_label[i] for i in y_pred_mlp_idx]
    acc_mlp = accuracy_score(test_df["category"], y_pred_mlp)
    f1_mlp = f1_score(test_df["category"], y_pred_mlp, average="macro")

    print(f"\nMLP Final Test Accuracy: {acc_mlp:.4f} | Macro F1: {f1_mlp:.4f}")
    cm_mlp = pd.DataFrame(confusion_matrix(test_df["category"], y_pred_mlp, labels=labels), index=labels, columns=labels)
    print("MLP Confusion Matrix:\n", cm_mlp.to_markdown())

    # ------------------------------------------------------------------
    # ERROR ANALYSIS (Misclassified Test Tickets)
    # ------------------------------------------------------------------
    test_eval = test_df.copy()
    test_eval["tfidf_pred"] = y_pred_tfidf
    test_eval["mlp_pred"] = y_pred_mlp
    errors = test_eval[test_eval["category"] != test_eval["tfidf_pred"]]
    print(f"\n=== SAMPLE MISCLASSIFIED TICKETS ({len(errors)} total TF-IDF errors) ===")
    for _, row in errors.head(6).iterrows():
        print(f"- [{row['ticket_id']}] True: {row['category']} | TF-IDF: {row['tfidf_pred']} | MLP: {row['mlp_pred']}")
        print(f"  Text: \"{row['ticket_text']}\"")

if __name__ == "__main__":
    main()
