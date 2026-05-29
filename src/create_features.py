"""
Create features from DNA sequences
"""
import pandas as pd
import numpy as np
from itertools import product
from collections import Counter
from tqdm import tqdm
from pathlib import Path
import pickle

def one_hot_encode_dna(sequence):
    """
    Convert DNA sequence to one-hot encoding
    A=[1,0,0,0], T=[0,1,0,0], G=[0,0,1,0], C=[0,0,0,1]
    """
    mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    
    # Create matrix: length x 4
    one_hot = np.zeros((len(sequence), 4))
    
    for i, nucleotide in enumerate(sequence):
        if nucleotide in mapping:
            one_hot[i, mapping[nucleotide]] = 1
    
    return one_hot.flatten()  # Flatten to 1D array

def nucleotide_composition(sequence):
    """Calculate A, T, G, C percentages"""
    total = len(sequence)
    
    composition = {
        'A_content': sequence.count('A') / total,
        'T_content': sequence.count('T') / total,
        'G_content': sequence.count('G') / total,
        'C_content': sequence.count('C') / total,
        'GC_content': (sequence.count('G') + sequence.count('C')) / total,
        'AT_content': (sequence.count('A') + sequence.count('T')) / total,
    }
    
    return composition

def kmer_composition(sequence, k=6):
    """
    Calculate k-mer composition
    For k=6: 4^6 = 4096 possible k-mers
    """
    # Generate all possible k-mers
    nucleotides = ['A', 'T', 'G', 'C']
    all_kmers = [''.join(p) for p in product(nucleotides, repeat=k)]
    
    # Count k-mers in sequence
    kmer_counts = Counter()
    for i in range(len(sequence) - k + 1):
        kmer = sequence[i:i+k]
        if all(nt in nucleotides for nt in kmer):
            kmer_counts[kmer] += 1
    
    # Normalize
    total_kmers = len(sequence) - k + 1
    
    kmer_features = {}
    for kmer in all_kmers:
        kmer_features[f'kmer_{kmer}'] = kmer_counts[kmer] / total_kmers if total_kmers > 0 else 0
    
    return kmer_features

def motif_features(sequence):
    """
    Search for known regulatory motifs
    """
    motifs = {
        'TATA_box': ['TATAAA', 'TATAAT'],
        'CAAT_box': ['CCAAT', 'GGCCAATCT'],
        'GC_box': ['GGGCGG', 'GGGGCG'],
        'E_box': ['CANNTG', 'CACGTG'],
        'GATA': ['GATAAG', 'GATAA'],
    }
    
    features = {}
    
    for motif_name, patterns in motifs.items():
        count = 0
        for pattern in patterns:
            # Simple exact match (in real analysis, use position weight matrices)
            if pattern in sequence:
                count += 1
        features[f'has_{motif_name}'] = count
    
    return features

def structural_features(sequence):
    """
    Calculate DNA structural properties
    """
    features = {}
    
    # Dinucleotide properties
    dinucleotides = [''.join(p) for p in product('ATGC', repeat=2)]
    total_dinuc = len(sequence) - 1
    
    for dinuc in dinucleotides:
        count = sequence.count(dinuc)
        features[f'dinuc_{dinuc}'] = count / total_dinuc if total_dinuc > 0 else 0
    
    # CpG islands (CG is often methylated)
    cg_count = sequence.count('CG')
    features['CpG_count'] = cg_count
    features['CpG_ratio'] = cg_count / (len(sequence) // 2) if len(sequence) > 0 else 0
    
    return features

def create_features():
    """
    Create feature matrices from DNA sequences
    """
    print("=" * 60)
    print("Creating Features from DNA Sequences")
    print("=" * 60)
    
    # Load data
    print("\n📂 Loading DNA sequences...")
    df = pd.read_csv('data/raw/regulatory_elements.csv')
    print(f"   Loaded {len(df)} sequences")
    
    print(f"\n📊 Class distribution:")
    print(df['label'].value_counts())
    
    # Create features
    print("\n🔧 Extracting features...")
    
    all_features = []
    all_one_hot = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing sequences"):
        sequence = row['sequence']
        
        features = {}
        
        # 1. Nucleotide composition (6 features)
        features.update(nucleotide_composition(sequence))
        
        # 2. K-mer composition (4096 features for k=6)
        features.update(kmer_composition(sequence, k=6))
        
        # 3. Motif features (5 features)
        features.update(motif_features(sequence))
        
        # 4. Structural features (16 dinucleotides + 2 CpG = 18 features)
        features.update(structural_features(sequence))
        
        # 5. One-hot encoding (100bp * 4 = 400 features)
        one_hot = one_hot_encode_dna(sequence)
        
        all_features.append(features)
        all_one_hot.append(one_hot)
    
    # Create DataFrames
    feature_df = pd.DataFrame(all_features)
    one_hot_array = np.array(all_one_hot)
    
    print(f"\n✅ Created features:")
    print(f"   - K-mer features: {feature_df.shape[1]:,}")
    print(f"   - One-hot encoding: {one_hot_array.shape[1]:,}")
    print(f"   - Total traditional features: {feature_df.shape[1]:,}")
    
    # Breakdown
    print(f"\n📊 Feature breakdown:")
    print(f"   - Nucleotide composition: 6")
    print(f"   - 6-mer composition: {len([c for c in feature_df.columns if 'kmer' in c])}")
    print(f"   - Motif features: {len([c for c in feature_df.columns if 'has_' in c])}")
    print(f"   - Structural features: {len([c for c in feature_df.columns if 'dinuc' in c or 'CpG' in c])}")
    
    # Prepare labels
    y = df['class'].values
    
    # Save
    Path('data/processed').mkdir(exist_ok=True)
    
    # Save k-mer features
    X_kmer = feature_df.values
    np.save('data/processed/X_kmer.npy', X_kmer)
    
    # Save one-hot encoding
    np.save('data/processed/X_onehot.npy', one_hot_array)
    
    # Save labels
    np.save('data/processed/y_labels.npy', y)
    
    # Save feature names
    with open('data/processed/feature_names.pkl', 'wb') as f:
        pickle.dump(list(feature_df.columns), f)
    
    # Save class mapping
    class_mapping = df[['class', 'label']].drop_duplicates().sort_values('class')
    class_mapping.to_csv('data/processed/class_mapping.csv', index=False)
    
    print(f"\n💾 Saved:")
    print(f"   - X_kmer.npy: {X_kmer.shape}")
    print(f"   - X_onehot.npy: {one_hot_array.shape}")
    print(f"   - y_labels.npy: {y.shape}")
    
    print("\n" + "=" * 60)
    print("✅ Feature engineering complete!")
    print("=" * 60)
    print("\n🚀 Next: python src/train_model.py")

if __name__ == "__main__":
    create_features()
