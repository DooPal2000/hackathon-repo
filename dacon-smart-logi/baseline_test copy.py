import pandas as pd
import numpy as np
import lightgbm as lgb

from lightgbm import LGBMClassifier 
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from datetime import datetime

import warnings
warnings.filterwarnings('ignore')

# ========== 1. 데이터 로드 ==========
train = pd.read_csv('open/train.csv')
test = pd.read_csv('open/test.csv')
submission = pd.read_csv('open/sample_submission.csv')

# ========== 2. Feature Engineering 함수 ==========
def advanced_feature_engineering(df):
    """고급 피처 엔지니어링 함수"""
    df_fe = df.copy()
    base_features = [f'X_{i:02d}' for i in range(1, 53)]
    
    # 통계적 피처들
    df_fe['mean'] = df_fe[base_features].mean(axis=1)
    df_fe['std'] = df_fe[base_features].std(axis=1)
    df_fe['max'] = df_fe[base_features].max(axis=1)
    df_fe['min'] = df_fe[base_features].min(axis=1)
    df_fe['median'] = df_fe[base_features].median(axis=1)
    df_fe['range'] = df_fe['max'] - df_fe['min']
    df_fe['iqr'] = df_fe[base_features].quantile(0.75, axis=1) - df_fe[base_features].quantile(0.25, axis=1)
    
    # 고주파/저주파 피처 (임의로 구분)
    high_freq_cols = [f'X_{i:02d}' for i in range(1, 27)]  # X_01~X_26
    low_freq_cols = [f'X_{i:02d}' for i in range(27, 53)]  # X_27~X_52
    
    df_fe['high_freq_mean'] = df_fe[high_freq_cols].mean(axis=1)
    df_fe['low_freq_mean'] = df_fe[low_freq_cols].mean(axis=1)
    df_fe['freq_ratio'] = df_fe['high_freq_mean'] / (df_fe['low_freq_mean'] + 1e-8)
    
    # 센서 간 상관관계 기반 피처
    df_fe['X_01_X_10_ratio'] = df_fe['X_01'] / (df_fe['X_10'] + 1e-8)
    df_fe['X_11_X_19_diff'] = df_fe['X_11'] - df_fe['X_19']
    
    return df_fe

# 피처 엔지니어링 적용
train_fe = advanced_feature_engineering(train)
test_fe = advanced_feature_engineering(test)

# ========== 3. 피처 선택 ==========
base_features = [f'X_{i:02d}' for i in range(1, 53)]
engineered_features = ['mean', 'std', 'max', 'min', 'median', 'range', 'iqr', 
                      'high_freq_mean', 'low_freq_mean', 'freq_ratio',
                      'X_01_X_10_ratio', 'X_11_X_19_diff']
all_features = base_features + engineered_features

X = train_fe[all_features]
y = train_fe['target']
X_test = test_fe[all_features]

# ========== 4. 다중 모델 앙상블 설정 ==========
def get_models():
    """최적화된 하이퍼파라미터를 가진 모델들 반환"""
    models = {
        'lgb': LGBMClassifier(
            objective='multiclass',
            num_class=len(np.unique(y)),
            learning_rate=0.05,
            num_leaves=31,
            max_depth=8,
            min_data_in_leaf=20,
            feature_fraction=0.9,
            bagging_fraction=0.8,
            bagging_freq=5,
            n_estimators=1000,
            random_state=42,
            verbose=-1
        ),
        'xgb': XGBClassifier(
            objective='multi:softprob',
            num_class=len(np.unique(y)),
            learning_rate=0.05,
            max_depth=8,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            n_estimators=1000,
            random_state=42,
            verbosity=0
        ),
        'cat': CatBoostClassifier(
            objective='MultiClass',
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=3,
            iterations=1000,
            random_seed=42,
            verbose=False
        )
    }
    return models

# ========== 5. 교차검증 + 앙상블 학습 ==========
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = get_models()

# 각 모델별 예측 저장
ensemble_preds = {}
oof_scores = {}

for model_name, model in models.items():
    print(f"\n=== Training {model_name.upper()} ===")
    
    fold_preds = np.zeros((len(X_test), len(np.unique(y))))
    oof_pred = np.zeros(len(X))
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        print(f"Fold {fold+1}/5")
        
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Early stopping 적용
        if model_name == 'lgb':
            # model.fit(X_train, y_train, 
            #          eval_set=[(X_val, y_val)], 
            #          callbacks=[LGBMClassifier().early_stopping_callback(50)])
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric='multi_logloss',
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=True)]
            )
            
        elif model_name == 'xgb':
            model.fit(X_train, y_train, 
                     eval_set=[(X_val, y_val)], 
                     early_stopping_rounds=50)
        else:  # CatBoost
            model.fit(X_train, y_train, 
                     eval_set=(X_val, y_val), 
                     early_stopping_rounds=50)
        
        # 검증 세트 예측 (OOF)
        val_pred = model.predict(X_val)
        oof_pred[val_idx] = val_pred
        
        # 테스트 세트 예측
        fold_preds += model.predict_proba(X_test) / kf.n_splits
    
    # OOF 점수 계산
    oof_score = f1_score(y, oof_pred, average='macro')
    oof_scores[model_name] = oof_score
    ensemble_preds[model_name] = fold_preds
    print(f"{model_name.upper()} OOF F1-Score: {oof_score:.4f}")

# ========== 6. 가중 앙상블 ==========
print("\n=== 앙상블 결과 ===")
for name, score in oof_scores.items():
    print(f"{name.upper()}: {score:.4f}")

# 성능 기반 가중치 계산
total_score = sum(oof_scores.values())
weights = {name: score/total_score for name, score in oof_scores.items()}

print("\n=== 앙상블 가중치 ===")
for name, weight in weights.items():
    print(f"{name.upper()}: {weight:.3f}")

# 가중 평균으로 최종 예측
final_preds = np.zeros((len(X_test), len(np.unique(y))))
for model_name, pred in ensemble_preds.items():
    final_preds += pred * weights[model_name]

# ========== 7. 제출 파일 생성 ==========
# submission['target'] = np.argmax(final_preds, axis=1)
# submission.to_csv('advanced_ensemble_submission.csv', index=False)
# print('\n=== 제출 파일 생성 완료 ===')
# print('파일명: advanced_ensemble_submission.csv')

try:
    # Python 3.9+ 권장: zoneinfo 사용
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("Asia/Seoul"))
except Exception:
    # 구버전 환경 대비: pytz fallback (pytz가 설치되어 있어야 함)
    import pytz
    now = datetime.now(pytz.timezone("Asia/Seoul"))

submission['target'] = np.argmax(final_preds, axis=1)

# 형식: YYYYMMDDHHMM (예: 202509142247)
timestamp = now.strftime("%Y%m%d%H%M")
filename = f"advanced_ensemble_submission_{timestamp}.csv"

submission.to_csv(filename, index=False)
print('\n=== 제출 파일 생성 완료 ===')
print('파일명:', filename)
