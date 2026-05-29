"""
Train DNA regulatory element classifier
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from pathlib import Path
import json

def load_data():
    print("=" * 60)
    print("DNA Regulatory Element Classification")
    print("=" * 60)
    
    print("\n📂 Loading features...")
    X_kmer = np.load('data/processed/X_kmer.npy')
    y = np.load('data/processed/y_labels.npy')
    
    class_mapping = pd.read_csv('data/processed/class_mapping.csv')
    class_names = class_mapping.sort_values('class')['label'].values
    
    print(f"   K-mer features: {X_kmer.shape[1]:,}")
    print(f"   Samples: {len(y):,}")
    print(f"   Classes: {list(class_names)}")
    
    return X_kmer, y, class_names

def train_models(X_train, y_train):
    print("\n🌳 Training models...")
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=10, random_state=42)
    }
    
    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        print(f"\n   Training {name}...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
        print(f"      CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        model.fit(X_train, y_train)
        results[name] = {'model': model, 'cv_mean': cv_scores.mean()}
    
    return results

def evaluate(results, X_test, y_test, class_names):
    print("\n📊 Evaluating on test set...")
    
    all_results = {}
    
    for name, data in results.items():
        y_pred = data['model'].predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\n   {name}: Acc={acc:.3f}, F1={f1:.3f}")
        all_results[name] = {'accuracy': acc, 'f1': f1, 'predictions': y_pred}
    
    best_name = max(all_results, key=lambda x: all_results[x]['accuracy'])
    print(f"\n   Best: {best_name}")
    print(f"\n{classification_report(y_test, all_results[best_name]['predictions'], target_names=class_names)}")
    
    return all_results, best_name

def visualize(results, y_test, class_names, best_name):
    print("\n🎨 Creating visualizations...")
    Path("figures").mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Model comparison
    names = list(results.keys())
    accs = [results[m]['accuracy'] for m in names]
    
    bars = axes[0].bar(names, accs, color=['#3498DB', '#E74C3C'], alpha=0.8)
    axes[0].set_ylabel('Accuracy', fontweight='bold')
    axes[0].set_title('Model Comparison', fontweight='bold')
    axes[0].set_ylim([0, 1])
    axes[0].axhline(0.33, color='gray', linestyle='--', alpha=0.5, label='Random')
    axes[0].legend()
    
    for bar, acc in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{acc:.3f}', ha='center', fontweight='bold')
    
    # Confusion matrix
    cm = confusion_matrix(y_test, results[best_name]['predictions'])
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', ax=axes[1],
                xticklabels=class_names, yticklabels=class_names)
    axes[1].set_ylabel('True', fontweight='bold')
    axes[1].set_xlabel('Predicted', fontweight='bold')
    axes[1].set_title(f'Confusion Matrix ({best_name})', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('figures/results.png', dpi=300, bbox_inches='tight')
    print("   ✅ Saved figures/results.png")

def main():
    X, y, class_names = load_data()
    
    print("\n🔪 Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"   Train: {len(y_train)}, Test: {len(y_test)}")
    
    results = train_models(X_train, y_train)
    all_results, best_name = evaluate(results, X_test, y_test, class_names)
    visualize(all_results, y_test, class_names, best_name)
    
    # Save
    Path("models").mkdir(exist_ok=True)
    summary = {
        'best_model': best_name,
        'test_accuracy': float(all_results[best_name]['accuracy']),
        'test_f1': float(all_results[best_name]['f1'])
    }
    
    with open('models/results.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*60)
    print("✅ Complete!")
    print("="*60)
    print(f"Best: {best_name}, Acc: {all_results[best_name]['accuracy']:.3f}")

if __name__ == "__main__":
    main()
