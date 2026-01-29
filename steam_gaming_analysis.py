"""
Steam User Gaming Behavior Classification - FIXED VERSION
Predictive Analytics - Classification Model
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')
import os

# Setup
os.makedirs('/home/claude/visualizations', exist_ok=True)
sns.set_style("whitegrid")

print("="*80)
print("STEAM USER GAMING BEHAVIOR CLASSIFICATION - FIXED")
print("="*80)

# ============================================================================
# 1. DATA LOADING
# ============================================================================
print("\n[1] DATA LOADING")
print("-"*80)

df = pd.read_csv('/mnt/user-data/uploads/steam-200k.csv', 
                 names=['user_id', 'game_title', 'behavior', 'value', 'unknown'])
print(f"Dataset shape: {df.shape}")

# ============================================================================
# 2. PREPROCESSING
# ============================================================================
print("\n[2] DATA PREPROCESSING")
print("-"*80)

df = df.drop('unknown', axis=1)
df = df.drop_duplicates()
print(f"After cleaning: {len(df)} records")

# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================
print("\n[3] FEATURE ENGINEERING")
print("-"*80)

user_purchase = df[df['behavior'] == 'purchase'].groupby('user_id').agg({
    'game_title': 'count',
    'value': 'sum'
}).rename(columns={'game_title': 'total_purchases', 'value': 'total_purchase_value'})

user_play = df[df['behavior'] == 'play'].groupby('user_id').agg({
    'game_title': 'count',
    'value': ['sum', 'mean', 'max', 'std']
})
user_play.columns = ['total_games_played', 'total_hours_played', 
                     'avg_hours_per_game', 'max_hours_game', 'std_hours']

user_features = user_purchase.join(user_play, how='outer').fillna(0)
user_features['play_to_purchase_ratio'] = (
    user_features['total_games_played'] / (user_features['total_purchases'] + 1)
)
user_features['hours_per_purchase'] = (
    user_features['total_hours_played'] / (user_features['total_purchases'] + 1)
)

median_hours = user_features['total_hours_played'].median()
user_features['engaged_user'] = (user_features['total_hours_played'] > median_hours).astype(int)

print(f"Features shape: {user_features.shape}")
print(f"Target distribution:\n{user_features['engaged_user'].value_counts()}")

# ============================================================================
# 4. VISUALIZATIONS
# ============================================================================
print("\n[4] CREATING VISUALIZATIONS")
print("-"*80)

# VIZ 1: Distributions
print("Creating distribution plots...")
fig = plt.figure(figsize=(16, 10))

# Create subplots
ax1 = plt.subplot(2, 3, 1)
ax1.hist(user_features['total_purchases'], bins=40, color='#3498db', edgecolor='black', alpha=0.7)
ax1.set_xlabel('Total Purchases', fontsize=11)
ax1.set_ylabel('Frequency', fontsize=11)
ax1.set_title('Distribution of Total Purchases', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

ax2 = plt.subplot(2, 3, 2)
ax2.hist(user_features['total_hours_played'], bins=40, color='#e74c3c', edgecolor='black', alpha=0.7)
ax2.set_xlabel('Total Hours', fontsize=11)
ax2.set_ylabel('Frequency', fontsize=11)
ax2.set_title('Distribution of Total Hours Played', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

ax3 = plt.subplot(2, 3, 3)
ax3.hist(user_features['avg_hours_per_game'], bins=40, color='#2ecc71', edgecolor='black', alpha=0.7)
ax3.set_xlabel('Average Hours', fontsize=11)
ax3.set_ylabel('Frequency', fontsize=11)
ax3.set_title('Distribution of Avg Hours per Game', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)

ax4 = plt.subplot(2, 3, 4)
ax4.hist(user_features['play_to_purchase_ratio'], bins=40, color='#9b59b6', edgecolor='black', alpha=0.7)
ax4.set_xlabel('Ratio', fontsize=11)
ax4.set_ylabel('Frequency', fontsize=11)
ax4.set_title('Play to Purchase Ratio', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3)

ax5 = plt.subplot(2, 3, 5)
counts = user_features['engaged_user'].value_counts().sort_index()
bars = ax5.bar(['Not Engaged', 'Engaged'], counts.values, 
               color=['#ff6b6b', '#51cf66'], edgecolor='black', alpha=0.7, width=0.5)
ax5.set_xlabel('User Type', fontsize=11)
ax5.set_ylabel('Count', fontsize=11)
ax5.set_title('Target Variable Distribution', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')
for i, v in enumerate(counts.values):
    ax5.text(i, v + 50, str(v), ha='center', va='bottom', fontweight='bold')

ax6 = plt.subplot(2, 3, 6)
ax6.hist(user_features['hours_per_purchase'], bins=40, color='#f39c12', edgecolor='black', alpha=0.7)
ax6.set_xlabel('Hours per Purchase', fontsize=11)
ax6.set_ylabel('Frequency', fontsize=11)
ax6.set_title('Hours per Purchase Distribution', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3)

plt.suptitle('Feature Distribution Analysis', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('/home/claude/visualizations/01_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Distribution plots saved")

# VIZ 2: Correlation
print("Creating correlation heatmap...")
fig, ax = plt.subplots(figsize=(12, 10))
corr = user_features.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r', 
            center=0, square=True, linewidths=1.5, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('/home/claude/visualizations/02_correlation.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Correlation heatmap saved")

# ============================================================================
# 5. MODEL TRAINING
# ============================================================================
print("\n[5] MODEL TRAINING")
print("-"*80)

X = user_features.drop('engaged_user', axis=1)
y = user_features['engaged_user']

X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
}

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    results[name] = {
        'model': model,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    print(f"  Accuracy: {results[name]['accuracy']:.4f}, F1: {results[name]['f1']:.4f}")

# ============================================================================
# 6. MODEL COMPARISON VISUALIZATION
# ============================================================================
print("\n[6] CREATING MODEL COMPARISON")
print("-"*80)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [r['accuracy'] for r in results.values()],
    'Precision': [r['precision'] for r in results.values()],
    'Recall': [r['recall'] for r in results.values()],
    'F1-Score': [r['f1'] for r in results.values()],
    'ROC-AUC': [r['roc_auc'] for r in results.values()]
})

print("\nModel Performance:")
print(comparison_df)

best_model_name = max(results.items(), key=lambda x: x[1]['f1'])[0]
print(f"\n🏆 Best Model: {best_model_name}")

# VIZ 3: Model Comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart
x = np.arange(len(comparison_df))
width = 0.15
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

for i, metric in enumerate(metrics):
    offset = (i - 2) * width
    ax1.bar(x + offset, comparison_df[metric], width, label=metric, color=colors[i], alpha=0.8)

ax1.set_xlabel('Model', fontsize=12, fontweight='bold')
ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
ax1.legend(loc='lower right', fontsize=10)
ax1.grid(axis='y', alpha=0.3)
ax1.set_ylim([0.9, 1.01])

# ROC Curves
roc_colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12']
for idx, (name, result) in enumerate(results.items()):
    fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
    ax2.plot(fpr, tpr, label=f"{name} (AUC={result['roc_auc']:.3f})", 
            linewidth=2.5, color=roc_colors[idx])

ax2.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1.5, alpha=0.5)
ax2.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax2.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax2.set_title('ROC Curves', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right', fontsize=10)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/visualizations/03_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Model comparison saved")

# VIZ 4: Confusion Matrix
best_model_results = results[best_model_name]
cm = confusion_matrix(y_test, best_model_results['y_pred'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Absolute
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1, 
            xticklabels=['Not Engaged', 'Engaged'],
            yticklabels=['Not Engaged', 'Engaged'],
            cbar_kws={'label': 'Count'},
            annot_kws={'size': 14, 'weight': 'bold'})
ax1.set_title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
ax1.set_ylabel('Actual', fontsize=12, fontweight='bold')
ax1.set_xlabel('Predicted', fontsize=12, fontweight='bold')

# Normalized
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens', ax=ax2,
            xticklabels=['Not Engaged', 'Engaged'],
            yticklabels=['Not Engaged', 'Engaged'],
            cbar_kws={'label': 'Percentage'},
            annot_kws={'size': 14, 'weight': 'bold'})
ax2.set_title(f'Normalized Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
ax2.set_ylabel('Actual', fontsize=12, fontweight='bold')
ax2.set_xlabel('Predicted', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/visualizations/04_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Confusion matrix saved")

# VIZ 5: Feature Importance
if best_model_name in ['Decision Tree', 'Random Forest', 'Gradient Boosting']:
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model_results['model'].feature_importances_
    }).sort_values('Importance', ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(feature_importance.head(10)))
    colors_grad = plt.cm.viridis(np.linspace(0.3, 0.9, 10))
    
    bars = ax.barh(y_pos, feature_importance['Importance'].head(10).values[::-1], 
                   color=colors_grad[::-1], edgecolor='black', linewidth=1.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_importance['Feature'].head(10).values[::-1])
    ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
    ax.set_ylabel('Features', fontsize=12, fontweight='bold')
    ax.set_title(f'Top 10 Feature Importances - {best_model_name}', 
                fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
               f'{width:.3f}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('/home/claude/visualizations/05_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Feature importance saved")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
print(f"\nBest Model: {best_model_name}")
print(f"Accuracy: {best_model_results['accuracy']:.4f}")
print(f"F1-Score: {best_model_results['f1']:.4f}")
print(f"ROC-AUC: {best_model_results['roc_auc']:.4f}")
print("\n✓ All visualizations saved to /home/claude/visualizations/")
