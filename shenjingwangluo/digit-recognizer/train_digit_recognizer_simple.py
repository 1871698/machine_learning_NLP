import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import time

print("Loading data...")

# 加载数据
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print(f"Training data shape: {train_df.shape}")
print(f"Test data shape: {test_df.shape}")

# 准备数据
X = train_df.drop('label', axis=1).values
y = train_df['label'].values

# 数据归一化
X = X / 255.0

# 分割数据
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")

print("\nTraining model...")
start_time = time.time()

# 创建并训练模型
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

end_time = time.time()
print(f"Training time: {end_time - start_time:.2f} seconds")

# 验证模型
print("\nEvaluating model...")
y_pred = model.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)
print(f"Validation accuracy: {accuracy:.4f}")

# 预测测试集
print("\nPredicting test data...")
test_X = test_df.values / 255.0
test_predictions = model.predict(test_X)

# 生成提交文件
submission = pd.DataFrame({
    'ImageId': range(1, len(test_predictions) + 1),
    'Label': test_predictions
})

submission.to_csv('submission.csv', index=False)
print("Submission file saved as 'submission.csv'")

print("\nTraining completed successfully!")
print(f"Final validation accuracy: {accuracy:.4f}")
