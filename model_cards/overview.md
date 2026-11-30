# Model Overview

## Description:
Encodon is a family of mRNA foundation models from NVIDIA's CodonFM suite that predicts masked codons in mRNA coding sequences from codon-level context, enabling variant effect interpretation and codon optimization. Encodon models are trained using a masked language modeling (MLM) objective on codon-level tokenized sequences of up to 2,046 codons. The Encodon family includes four model sizes — 80M, 600M, 1B, and 5B parameters — with additional variants trained using codon frequency aware masking (Cdwt). <br>

An additional set of accelerated checkpoints are also available for use.

This model is ready for commercial or non-commercial use.


## License/Terms of Use

Governing Terms: Use of this model is governed by the [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).

## Deployment Geography:
Global <br>

## Use Case: <br>

- Optimized Expression and Stability for mRNA design: To design mRNAs with codon usage patterns that enhance translation efficiency, protein yield, and transcript stability across specific cell types and tissues.

- Variant Interpretation for pathogenicity: To identify and prioritize functional synonymous and missense variants in the context of diseases. <br>

## Release Date:  <br>
Github 10/27/2025 via https://github.com/NVIDIA-BioNeMo/CodonFM <br>
Hugging Face 10/27/2025 via:
- Random Mask
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-1B-v1
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-600M-v1
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-80M-v1
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-TE-1B-v1
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-TE-600M-v1
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-TE-80M-v1
- Codon Frequency Aware Mask
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-Cdwt-1B-v1
    - https://huggingface.co/nvidia/NV-CodonFM-Encodon-TE-Cdwt-1B-v1

NGC 10/27/2025 via https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/models/nv_codonfm_encodon <br>

5B checkpoints released on Hugging Face on December 1, 2026:

- [Encodon 5B (random masking)](https://huggingface.co/nvidia/CodonFM-Encodon-5B-v1)
- [Encodon 5B CDWT (codon frequency aware masking)](https://huggingface.co/nvidia/CodonFM-Encodon-5B-CDWT-v1)
- [Encodon TE 5B](https://huggingface.co/nvidia/NV-CodonFM-Encodon-TE-5B-v1)
- [Encodon TE Cdwt 5B](https://huggingface.co/nvidia/NV-CodonFM-Encodon-TE-Cdwt-5B-v1)



## Model Architecture:
**Architecture Type:** Transformer <br>
**Network Architecture:** Other: Transformer encoder <br>

Encodon models feature a **Transformer-based architecture** tailored for codon-level sequence modeling in mRNA. Models are trained via a **masked language modeling (MLM)** objective, predicting randomly masked codons from the surrounding context of up to 2,046 codons. Cdwt variants use codon frequency aware masking during pretraining.

| Model Name | Parameters |
|-------------|-------------:|
| Encodon-80M | 7.68 × 10⁷ |
| Encodon-600M | 6.09 × 10⁸ |
| Encodon-1B | 9.11 × 10⁸ |
| Encodon-Cdwt-1B | 9.11 × 10⁸ |
| Encodon-5B | 4.85 × 10⁹ |
| Encodon-Cdwt-5B | 4.85 × 10⁹ |
<br>

## Input: <br>
**Input Type(s):** Text (mRNA Sequence)  <br>
**Input Format:** fasta files converted to memmaps <br>
**Input Parameters:** 1D <br>
**Other Properties Related to Input:** mRNA sequence represented as a string of codons, of maximum length 2046. Longer sequences are automatically truncated to this length


## Output: <br>
**Output Type(s):** Other: mRNA Sequence <br>
**Output Format:** Text <br>
**Output Parameters:** 2D <br>
**Other Properties Related to Output:** Numeric 2D tensor with floating-point values representing probabilities of a given codon at each masked position within the sequence <br>

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA's hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions. <br>

## Software Integration:
**Runtime Engine(s):**
* Pytorch - 2.14


**Supported Hardware Microarchitecture Compatibility:** <br>
* NVIDIA Ampere <br>
* NVIDIA Hopper


**Preferred/Supported Operating System(s):**
* Linux <br>


The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment. <br>


## Model Version(s):
Encodon checkpoints can be loaded with the repository's PyTorch inference wrapper and integrated into pipelines for masked-codon prediction, variant scoring, and sequence embedding extraction.

- NV-CodonFM-Encodon-80M-v1 <br>
- NV-CodonFM-Encodon-600M-v1 <br>
- NV-CodonFM-Encodon-1B-v1 <br>
- CodonFM-Encodon-5B-v1 <br>
- NV-CodonFM-Encodon-Cdwt-1B-v1 <br>
- CodonFM-Encodon-5B-CDWT-v1 <br>
- NV-CodonFM-Encodon-TE-80M-v1 <br>
- NV-CodonFM-Encodon-TE-600M-v1 <br>
- NV-CodonFM-Encodon-TE-1B-v1 <br>
- NV-CodonFM-Encodon-TE-5B-v1 <br>
- NV-CodonFM-Encodon-TE-Cdwt-1B-v1 <br>
- NV-CodonFM-Encodon-TE-Cdwt-5B-v1 <br>


## Training, Testing, and Evaluation Datasets:

# Training Dataset:

**Link:** [RefSeq Data from NCBI](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/)   <br>

**Data Modality:** Text (mRNA coding sequences) <br>

**Training Data Size:** 1 Billion to 10 Trillion Tokens (estimated size bucket for the >130 million coding-sequence corpus using codon-level tokenization. <br>

**Properties:** Coding sequences from the NCBI RefSeq database (release 2024-04) were used for training. A total of >130M non-viral protein-coding sequences from >22,000 species were included, comprising >2,000 eukaryotes. Sequences not divisible by three or containing ambiguous bases were removed. Taxonomy-level deduplication using MMSeqs (Many-against-Many Sequence Search) eliminated redundant entries, and coding sequences from bacteria pathogenic to humans were excluded. The resulting dataset was partitioned into nine species groups: primates, archaea, bacteria, fungi, invertebrate, plant, protozoa, non-primate mammals, and non-mammal vertebrates. Sequences were clustered by similarity and then split into training and validation sets with stratification across groups to ensure balanced representation. These are biological nucleotide sequences represented as text and tokenized into codons, rather than natural-language prose.

Encodon models use codon-level tokenization, processing input sequences of up to 2,046 codons. All variants are trained using a masked language modeling (MLM) objective to predict masked codons from their surrounding context. Standard variants use random masking, while Cdwt variants use codon-frequency-weighted masking during pretraining. The Encodon pretraining dataset was sorted based on sequence taxonomy to maintain species balance, and sequence subsets could be resampled dynamically. <br>

**Non-Audio, Image, Text Training Data Size:**  NCBI RefSeq genomes FTP directory currently contains over 395,000 genomes totaling approximately 3.3 terabases (Tb)

**Data Collection Method for all data Dataset:**
* Automatic/Sensors <br>

**Labeling Method by Dataset:**
* Not Applicable <br>


### Testing Dataset:

Not Applicable

**Data Collection Method for all data Dataset:**
* Not Applicable <br>

**Labeling Method by Dataset:**
* Not Applicable <br>

### Evaluation Datasets:

| Link | Task | Inputs | Labels |
|------|------|--------|--------|
| [ClinVar Variant Interpretation](https://www.ncbi.nlm.nih.gov/clinvar/) | This task involves classifying genetic variants from ClinVar, a publicly available database that aggregates information about the clinical significance of human genetic variants, into pathogenic or benign categories based on their coding sequence context. | Human coding-sequence context, reference / alternate alleles, and variant position. | Pathogenic / likely pathogenic versus benign / likely benign clinical classifications. |
| [De novo variant classification](https://www.nature.com/articles/s41588-022-01148-2) | This task uses variants from the Deciphering Developmental Disorders (DDD) and autism spectrum disorder (ASD) cohort study, which catalogs genetic mutations linked to rare pediatric and developmental diseases, to evaluate classification of pathogenic versus benign variants based on coding sequence context. | Human coding-sequence context, reference / alternate alleles, and variant position. | Affected (ASD or developmental disorder) versus unaffected controls. |
| [mRNA Translation Efficiency](https://www.biorxiv.org/content/10.1101/2024.08.11.607362v2.full.pdf) | This task predicts ribosome profiling signal intensity along coding sequences, evaluating how well models capture translation efficiency and codon-level regulation from sequence context. | Human mRNA coding sequences. | Continuous translation efficiency score, measuring ribosome occupancy relative to mRNA abundance. |
| [Protein Abundance](https://www.biorxiv.org/content/10.1101/2023.09.09.556981v1.full.pdf) | This task predicts fluorescent protein expression levels (mRFP) from coding sequences, testing how accurately models capture codon-dependent effects on translation efficiency and protein abundance. | mRFP coding-sequence variants. | Continuous experimentally measured protein production in E. coli. |

#### Evaluation Dataset Properties

All evaluation data are biological nucleotide sequences (mRNA/DNA coding sequences written in the A/C/G/T alphabet and tokenized into codons) with associated labels or measurements. They contain no natural-language text, so linguistic characteristics are not applicable. All datasets are publicly available and contain no personally identifiable information.

| Dataset | Data count | Train / validation / test ratio (%) | Modality | Nature of content | Linguistic characteristics |
|---|---|---|---|---|---|
| [ClinVar missense / AlphaMissense](https://doi.org/10.1126/science.adg7492) | 82,849 variants | Zero-shot | Text (human coding sequences, GRCh38/hg38) | Single-nucleotide missense variants in full transcript coding-sequence context, labeled pathogenic/likely pathogenic versus benign/likely benign. | N/A |
| [ClinVar synonymous](https://www.ncbi.nlm.nih.gov/clinvar/) | 129,384 variants | Zero-shot | Text (human coding sequences, GRCh38/hg38) | Synonymous SNVs in CDS context with clinical pathogenicity labels, restricted to autosomes and ClinVar review status “practice guideline”, “reviewed by expert panel”, or “criteria provided, multiple submitters, no conflicts”. | N/A |
| [De novo variant classification (DDD / ASD)](https://doi.org/10.1038/s41588-022-01148-2) | 35,339 de novo missense variant records | Zero-shot | Text (human coding sequences, hg19) | De novo missense variants from DDD/ASD and unaffected controls, placed in full CDS context and labeled by the carrier’s phenotype. | N/A |
| [mRNA Translation Efficiency / RiboNN](https://doi.org/10.1038/s41587-025-02712-x) | 11,153 human mRNA transcripts | ≈90 / 0 / 10 per fold (10-fold cross-validation) | Text (human mRNA coding sequences) | Coding sequences paired with a continuous translation efficiency score, measuring ribosome occupancy relative to mRNA abundance across human cell lines. | N/A |
| [Protein Abundance (mRFP)](https://doi.org/10.1101/gr.278870.123) | 1,459 coding-sequence variant records | 70 / 15 / 15 | Text (mRFP coding sequences) | Synonymous mRFP coding-sequence variants paired with experimentally measured protein expression in E. coli. | N/A |
| [mRNA Stability](https://doi.org/10.1101/gr.278870.123) | 65,356 sequence records | 70 / 15 / 15 | Text (mRNA sequences) | mRNA sequences paired with a continuous experimentally measured stability/degradation value. | N/A |

**Data Collection Method for all data Dataset:**
* Manually-Collected <br>

**Labeling Method by Dataset:**
* Not Applicable <br>

# Inference:
**Acceleration Engine:** PyTorch <br>
**Test Hardware:** NVIDIA Ampere A100 <br>

## Ethical Considerations:
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

For more detailed information on ethical considerations for this model, please see the [Model Card++ Bias, Explainability, Safety & Security, and Privacy Subcards](https://catalog.ngc.nvidia.com/orgs/nvidia/clara/models/nv_codonfm_encodon/-/model-card/bias).

Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).
