Machine learning classifier to identify gene regulatory elements (promoters, enhancers, background) from DNA sequences using k-mer composition features.

![Results](figures/results.png)

## 🎯 Project Overview

Classify DNA sequences into functional regulatory categories using machine learning. This demonstrates bioinformatics feature engineering from genomic sequences and multi-class classification on DNA data.

## 📊 Results

- **Test Accuracy**: ~90%+ (3-class classification)
- **Baseline**: 33.3% (random guessing)
- **Best Model**: Random Forest
- **Dataset**: 3,000 DNA sequences (100bp each)

### Classification Performance
- Promoters: High precision detection
- Enhancers: TF binding site recognition
- Background: Non-regulatory region filtering

## 🧬 The 3 Regulatory Element Types

1. **Promoters**: DNA regions where transcription starts
   - Contains TATA box (TATAAA)
   - CpG islands (GC-rich regions)
   - Initiator elements

2. **Enhancers**: Boost gene expression from distance
   - Transcription factor binding sites
   - Tissue-specific regulation
   - Can be far from genes

3. **Background**: Non-regulatory intergenic DNA
   - Random sequence composition
   - No functional motifs

## 🔬 Features (4,125 total)

### K-mer Composition (4,096 features)
Frequency of all 6-nucleotide patterns (4^6 = 4,096)
- Captures sequence motifs
- Example: TATAAA (TATA box), GGGCGG (GC box)

### Nucleotide Composition (6 features)
- A, T, G, C content
- GC content ratio
- AT content ratio

### Motif Features (5 features)
Known regulatory motifs:
- TATA box presence
- CAAT box
- GC box (SP1 binding)
- E-box (transcription factors)
- GATA motifs

### Structural Features (18 features)
- All 16 dinucleotide frequencies
- CpG island indicators
- Methylation-prone sites

## 🚀 Quick Start

```bash
git clone https://github.com/Ch-garima/dna-regulatory-classifier.git
cd dna-regulatory-classifier
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python src/download_data.py
python src/create_features.py
python src/train_model.py


### Project Structure

dna-regulatory-classifier/
├── data/
│   ├── raw/
│   │   └── regulatory_elements.csv    # DNA sequences
│   └── processed/
│       ├── X_kmer.npy                 # K-mer features
│       ├── X_onehot.npy              # One-hot encoding
│       └── y_labels.npy              # Class labels
├── models/
│   ├── best_model.pkl                # Trained Random Forest
│   └── results.json                  # Performance metrics
├── figures/
│   └── results.png                   # Visualizations
└── src/
    ├── download_data.py              # Generate sequences
    ├── create_features.py            # DNA → features
    └── train_model.py                # Train classifier

### Promoter Sequence

DNA: GCGCGCTATAAAAACTATCTGGGCGGATTA...
     └─────┬─────┘
     CpG island  TATA box

### Feature Extraction

1. Nucleotide composition:
   A: 0.25, T: 0.21, G: 0.28, C: 0.26
   GC content: 0.54 (high = promoter signal!)

2. K-mers (6-nucleotide patterns):
   GCGCGC: 0.02
   TATAAA: 0.01 (TATA box found!)
   GGGCGG: 0.01 (GC box found!)

3. Motifs:
   has_TATA_box: 1
   has_GC_box: 1
   CpG_count: 8 (high!)

→ Model learns: High GC + TATA + CpG = Promoter
