import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

train = pd.read_csv('open/train.csv')
test = pd.read_csv('open/test.csv')
submission = pd.read_csv('open/sample_submission.csv')

features = [f'X_{i:02d}' for i in range(1, 53)]
X = train[features]
y = train['target']
X_test = test[features]

num_classes = len(np.unique(y))

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
preds = np.zeros((len(X_test), num_classes))

for train_idx, val_idx in kf.split(X, y):
    clf = LGBMClassifier(objective='multiclass', num_class=num_classes, random_state=42)
    clf.fit(X.iloc[train_idx], y.iloc[train_idx])
    preds += clf.predict_proba(X_test) / kf.n_splits

submission['target'] = np.argmax(preds, axis=1)
submission.to_csv('baseline_submission.csv', index=False)
print('Created baseline_submission.csv')
