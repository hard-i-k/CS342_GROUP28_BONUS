# Cryptographic Image Steganography System

This project implements a spatial-domain steganography system that leverages Least Significant Bit (LSB) manipulation to embed secret information within the perceptual redundancy of digital images. Before embedding, the plaintext message or file is secured with AES-128-CBC encryption via PBKDF2 key derivation (200,000 iterations of HMAC-SHA256), ensuring that even if the steganographic payload is mathematically detected, the contents remain cryptographically protected. 

The combination of information-hiding (steganography) and strong symmetric encryption provides a two-layer defense mechanism: the payload is invisible to casual inspection and heavily resistant to forensic cryptanalytic attack.

---

## Technical Features

| Feature | Description |
|---|---|
| **Text Steganography** | Encodes and hides AES-encrypted text messages sequentially within a designated cover image. |
| **File Vault** | Supports embedding any arbitrary binary file (PDF, ZIP, DOCX, images) via Base64 conversion prior to the AES block. |
| **Steganalysis Engine** | Built-in forensic toolkit offering chi-square Pairs of Values (PoV) testing, LSB plane visualization, and Pixel-Difference maps. |
| **Quality Metrics** | Automated computation of structural and visual preservation including Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index (SSIM), and Mean Squared Error (MSE). |
| **Statistical Histogram Analysis** | Per-channel RGB intensity distribution plotting to confirm statistical threshold preservation. |
| **Capacity Guard Limits** | Automatically rejects payloads exceeding 80% of the calculated image bit capacity to heavily mitigate structural saturation. |
| **Gradio Web Interface** | Comprehensive local web dashboard structured into specific modular tabs for Encoding, Decoding, File Handling, and Forensic Analysis. |

---

## Project Structure

```text
IMAGE_BONUS/
├── steganography.py   # Core spatial-domain LSB encode and decode engine
├── crypto.py          # Cryptography layer: AES encryption and PBKDF2 key derivation
├── analysis.py        # Steganalysis layer: chi-square, LSB planes, PSNR, SSIM, MSE
├── app.py             # Main entry point; Gradio dashboard construction
├── requirements.txt   # Python deployment dependencies
└── README.md          # Project documentation
```

---

## Installation and Setup

### 1. Environment Preparation
Ensure Python 3.8 or higher is installed. Proceed by installing the project dependencies:
```bash
pip install -r requirements.txt
```

### 2. Application Launch
Execute the main application file from the terminal:
```bash
python app.py
```
The unified Gradio interface will instantiate a local web server, typically accessible via `http://127.0.0.1:7860`.

---

## Functional Modules Overview

### 1. Encode Module
- **Purpose:** Securely embed a text message.
- **Workflow:** Input a cover image, establish a ciphertext payload via your password, and execute the encoding block. The system will output the modified Stego Image alongside a visual histogram comparison. 

### 2. Decode Module
- **Purpose:** Extract and decrypt a hidden text message.
- **Workflow:** Input a generated Stego Image and provide the authenticating password. The LSB extraction engine will pull the cipherstream and decrypt it to plaintext.

### 3. File Vault
- **Purpose:** Handle non-text binary file steganography.
- **Hide Process:** Upload an arbitrary binary file. The file is serialized, Base64-encoded, encrypted, and written into the cover image. 
- **Extract Process:** Submit the stego image and password to reconstruct the original binary file artifact exactly as it was provided.

### 4. Steganalysis and Security Audit
- **Single Image Analysis:** Upload any image to evaluate the likelihood of steganographic modification. The system extracts the LSB plane and performs a chi-square PoV test, generating a probabilistic forensic evaluation.
- **Comparative Analysis:** Compare an original cover image against a suspected Stego image to derive differential heatmaps and exact numerical quality metrics (PSNR, SSIM).

---

## Steganalysis Methodology Matrix

| Analytical Technique | Diagnostic Purpose |
|---|---|
| **Chi-Square PoV Test** | Measures the uniformity of adjacent bin pairs in intensity histograms. LSB manipulation reliably flattens these pairs; a rapid drop in $\chi^2$ value strongly indicates localized embedding. |
| **LSB Plane Extraction** | Amplifies the minimal 8th bit of all color channels to a boolean maximum (255), visualizing raw embedded bit patterns which appear as structured noise. |
| **PSNR Evaluation** | Computes Peak Signal-to-Noise Ratio. Uncompromised stego images in this system maintain values significantly greater than 50 dB, confirming strict spatial indistinguishability. |
| **SSIM Evaluation** | Assesses Structural Similarity Index characteristics. Values converging to 1.0 reliably confirm structural and perceptual equivalence. |
| **Differential Pixel Maps** | Computes the absolute difference map multiplied mathematically by 50 to isolate the specific pixel clusters modified across the spatial plane. |

---

## Engineering Considerations

- **Lossless I/O Enforcement:** All resulting stego images must be exported and retained in PNG format. The application of lossy compression protocols (such as JPEG) will irrevocably destroy the embedded LSB data layer.
- **Encryption Iteration Standard:** The crypto-module relies on a randomly generated 16-byte salt per encryption routine. Encrypting the identical payload multiple times natively results in disparate ciphertexts, effectively neutralizing precomputed rainbow-table vulnerabilities.
- **Stop Delimiters:** The data stream uses the unique `$$$END$$$` delimiter appended algorithmically; no user action is required for payload bound declaration.
- **Exception Handling:** Password mismatches or completely corrupted image payloads safely trigger handled `ValueError` exceptions, indicating integrity failure rather than crashing the interface. 

---

## Licensing
This project framework is provided expressly for academic research and authorized security evaluation purposes.
