import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
import re
import html
import json
from pathlib import Path

# 文本规范化函数
def normalize_review(text):
    text = html.unescape(str(text))
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

# 提取电影组信息
def extract_movie_group(review_id):
    return str(review_id).split("_", maxsplit=1)[0]

# 加载数据集
def load_dataset(path, has_target):
    try:
        df = pd.read_csv(path, sep="\t", escapechar="\\")
    except Exception:
        df = pd.read_csv(path, sep="\t", escapechar="\\", engine="python", on_bad_lines="skip")
    df["review"] = df["review"].apply(normalize_review)
    if has_target:
        df["sentiment"] = df["sentiment"].astype(int)
        df["movie_group"] = df["id"].apply(extract_movie_group)
    return df

# 主函数
def main():
    # 加载数据集
    train_df = load_dataset("labeledTrainData.tsv", has_target=True)
    test_df = load_dataset("testData.tsv", has_target=False)
    
    print(f"训练数据加载完成，共 {len(train_df)} 条记录")
    print(f"测试数据加载完成，共 {len(test_df)} 条记录")
    
    # 特征提取
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
        max_features=120000
    )
    
    print("开始特征提取...")
    X_train = vectorizer.fit_transform(train_df["review"])
    y_train = train_df["sentiment"]
    X_test = vectorizer.transform(test_df["review"])
    
    print("特征提取完成，开始训练模型...")
    
    # 训练模型
    model = LogisticRegression(
        C=4.0,
        solver="liblinear",
        max_iter=1000,
        random_state=42
    )
    
    # 交叉验证
    groups = train_df["movie_group"]
    kf = GroupKFold(n_splits=5)
    
    cv_accuracies = []
    cv_aucs = []
    
    for fold, (train_idx, valid_idx) in enumerate(kf.split(X_train, y_train, groups), 1):
        model.fit(X_train[train_idx], y_train.iloc[train_idx])
        valid_pred = model.predict(X_train[valid_idx])
        valid_prob = model.predict_proba(X_train[valid_idx])[:, 1]
        
        acc = accuracy_score(y_train.iloc[valid_idx], valid_pred)
        auc = roc_auc_score(y_train.iloc[valid_idx], valid_prob)
        
        cv_accuracies.append(acc)
        cv_aucs.append(auc)
        
        print(f"折 {fold}: 准确率 = {acc:.4f}, AUC = {auc:.4f}")
    
    mean_acc = np.mean(cv_accuracies)
    mean_auc = np.mean(cv_aucs)
    
    print(f"\n交叉验证结果:")
    print(f"平均准确率: {mean_acc:.4f}")
    print(f"平均AUC: {mean_auc:.4f}")
    
    # 在完整训练集上训练模型
    model.fit(X_train, y_train)
    
    # 预测测试集
    print("\n开始预测测试集...")
    test_pred = model.predict(X_test)
    
    # 生成提交文件
    submission = pd.DataFrame({"id": test_df["id"], "sentiment": test_pred})
    submission.to_csv("sampleSubmission.csv", index=False)
    
    # 生成评估指标文件
    metrics = {
        "validation_scheme": "GroupKFold(5) grouped by id prefix before underscore",
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "cv_results": {
            "mean_accuracy": mean_acc,
            "mean_auc": mean_auc,
            "fold_accuracies": cv_accuracies,
            "fold_aucs": cv_aucs
        },
        "model": "Logistic Regression with TF-IDF features"
    }
    
    with open("imdb_validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    print("\n训练完成！")
    print(f"提交文件已保存至: sampleSubmission.csv")
    print(f"评估指标已保存至: imdb_validation_metrics.json")

if __name__ == "__main__":
    main()