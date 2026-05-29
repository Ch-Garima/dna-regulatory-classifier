"""
Download DNA regulatory element sequences
"""
import pandas as pd
import numpy as np
import requests
from pathlib import Path
from Bio import SeqIO
from io import StringIO
import random

def download_promoters():
    """
    Download human promoter sequences
    """
    print("=" * 60)
    print("Downloading DNA Regulatory Elements")
    print("=" * 60)
    
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    
    print("\n📥 Creating dataset with promoters, enhancers, and background...")
    
    # We'll create a synthetic but realistic dataset
    # In production, you'd use EPDnew, ENCODE, or Ensembl
    
    # For this demo, we'll use characteristic sequences
    promoters = create_promoter_sequences()
    enhancers = create_enhancer_sequences()
    background = create_background_sequences()
    
    # Combine all sequences
    all_sequences = []
    
    for seq in promoters:
        all_sequences.append({'sequence': seq, 'label': 'promoter', 'class': 0})
    
    for seq in enhancers:
        all_sequences.append({'sequence': seq, 'label': 'enhancer', 'class': 1})
    
    for seq in background:
        all_sequences.append({'sequence': seq, 'label': 'background', 'class': 2})
    
    df = pd.DataFrame(all_sequences)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save
    df.to_csv('data/raw/regulatory_elements.csv', index=False)
    
    print(f"\n✅ Created dataset with {len(df)} sequences")
    print(f"\n📊 Class distribution:")
    print(df['label'].value_counts())
    
    print(f"\n📏 Sequence length: {len(df['sequence'].iloc[0])} bp")
    
    return df

def create_promoter_sequences(n=1000):
    """
    Create realistic promoter sequences
    Promoters have TATA box, Inr, and CpG islands
    """
    sequences = []
    
    # TATA box motif
    tata_box = "TATAAA"
    # Initiator element
    inr = "YYANWYY"  # Y=C/T, W=A/T, N=any
    
    for i in range(n):
        seq = ""
        
        # Random upstream region (GC-rich for CpG island)
        for _ in range(30):
            seq += random.choice(['G', 'C', 'G', 'C', 'A', 'T'])  # GC-biased
        
        # Add TATA box (70% of the time)
        if random.random() < 0.7:
            seq += tata_box
        else:
            seq += random_dna(6)
        
        # Spacer
        seq += random_dna(20)
        
        # Add Initiator element
        seq += "CTATCT"  # Simplified Inr
        
        # Downstream region
        seq += random_dna(44)
        
        sequences.append(seq[:100])  # Ensure 100bp
    
    return sequences

def create_enhancer_sequences(n=1000):
    """
    Create realistic enhancer sequences
    Enhancers have transcription factor binding sites
    """
    sequences = []
    
    # Common TF binding motifs
    tf_motifs = [
        "GGGCGG",  # SP1
        "TGANTCA",  # AP-1
        "CANNTG",   # E-box
        "GATAAG",   # GATA
    ]
    
    for i in range(n):
        seq = random_dna(100)
        
        # Insert 2-3 TF binding sites
        n_motifs = random.randint(2, 3)
        for _ in range(n_motifs):
            motif = random.choice(tf_motifs)
            motif = expand_motif(motif)
            pos = random.randint(0, 100 - len(motif))
            seq = seq[:pos] + motif + seq[pos+len(motif):]
        
        sequences.append(seq[:100])
    
    return sequences

def create_background_sequences(n=1000):
    """
    Create random background sequences (intergenic regions)
    """
    sequences = []
    
    for i in range(n):
        # Completely random DNA
        seq = random_dna(100)
        sequences.append(seq)
    
    return sequences

def random_dna(length):
    """Generate random DNA sequence"""
    return ''.join(random.choices(['A', 'T', 'G', 'C'], k=length))

def expand_motif(motif):
    """Expand IUPAC ambiguity codes"""
    iupac = {
        'N': ['A', 'T', 'G', 'C'],
        'Y': ['C', 'T'],
        'W': ['A', 'T'],
        'S': ['G', 'C'],
        'R': ['A', 'G'],
    }
    
    expanded = ""
    for char in motif:
        if char in iupac:
            expanded += random.choice(iupac[char])
        else:
            expanded += char
    
    return expanded

if __name__ == "__main__":
    df = download_promoters()
    
    print("\n" + "=" * 60)
    print("✅ Data ready!")
    print("=" * 60)
    
    print("\n📖 Sample sequences:")
    for label in ['promoter', 'enhancer', 'background']:
        sample = df[df['label'] == label]['sequence'].iloc[0]
        print(f"\n{label.upper()}:")
        print(f"  {sample[:50]}...")
    
    print("\n🚀 Next: python src/create_features.py")
