# NextBill - Invoice Expense Classification API

NextBill is a lightweight, high-performance Machine Learning API built with **FastAPI** and **scikit-learn** that classifies invoice descriptions or line item text into correct expense categories.

## Supported Expense Categories
The API classifies incoming text into one of the following six categories:
1. **Logistics** (shipping, couriers, transport, freight)
2. **Office Supplies** (stationery, furniture, paper, printer cartridges)
3. **Cloud/Software** (hosting, SaaS, software licenses, online services)
4. **Utilities** (electricity, water, gas, internet, phone lines)
5. **Travel** (cabs, flights, hotels, lodging, train tickets)
6. **Inventory** (raw materials, bulk goods, restocking components)

---

## Features
- **FastAPI Framework**: Automatic Swagger/OpenAPI documentation, data validation, and high performance.
- **Machine Learning Classifier**: Text representation using TF-IDF bigrams paired with a Logistic Regression classifier (balanced class weights to handle small datasets).
- **Confidence Scores**: Outputs probability score for the top predicted category as well as the complete probability distribution across all categories.
- **Auto-Training on Startup**: Trains automatically if the model binary is missing but training data is present.
- **Docker Ready**: Standard `Dockerfile` and `docker-compose.yml` for containerized environments.
- **Robust Testing**: Pytest suite for code preprocessing, model predictions, and API response contracts.

---

## Directory Structure
```
NextBill/
├── data/
│   └── sample_data.csv       # 90 high-quality labeled training examples
├── models/
│   ├── .gitkeep              # Folder for saved model files
│   └── invoice_classifier.joblib  # Serialized trained model pipeline
├── src/
│   ├── __init__.py
│   ├── main.py               # FastAPI application code
│   ├── model.py              # ML classifier pipeline wrapper
│   └── preprocessing.py      # Text cleaning and preprocessing functions
├── scripts/
│   └── train.py              # ML training & validation script
├── tests/
│   ├── __init__.py
│   ├── test_api.py           # Pytest unit tests for API endpoints
│   └── test_model.py         # Pytest unit tests for the ML pipeline
├── Dockerfile                # Production Docker build configuration
├── docker-compose.yml        # Docker compose orchestrations
├── requirements.txt          # Python package dependencies
├── .gitignore                # Git ignore config
├── .dockerignore             # Docker context ignore config
└── README.md                 # Project instructions and documentation
```

---

## Local Setup

### 1. Prerequisites
- Python 3.8+ (Python 3.10+ recommended)
- `pip` package manager

### 2. Create and Activate Virtual Environment
```bash
# Navigate to NextBill folder
cd NextBill

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# .\venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Training the Model
To train the model on the sample dataset and inspect its classification accuracy:
```bash
python scripts/train.py
```
This script will:
1. Load `data/sample_data.csv`.
2. Perform a stratified 80/20 train/test split.
3. Validate and output training metrics (accuracy, precision, recall, f1-score).
4. Retrain the model on the full dataset and save the serialized binary to `models/invoice_classifier.joblib`.

---

## Running the API locally
Start the local FastAPI development server:
```bash
uvicorn src.main:app --reload
```
Once running, the API will be available at:
- **Service Root / Healthcheck**: `http://127.0.0.1:8000/`
- **Interactive Swagger Documentation**: `http://127.0.0.1:8000/docs` (Use this to test the endpoint directly in your browser)

---

## API Usage Examples

### 1. POST `/predict`
Accepts a JSON payload with a `"text"` field and returns the predicted `"category"`, the `"confidence"` score, and `"all_confidences"` breakdown.

#### Example Request (cURL)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "AWS monthly cloud hosting bill"}'
```

#### Example Output
```json
{
  "category": "Cloud/Software",
  "confidence": 0.389014700532258,
  "all_confidences": {
    "Cloud/Software": 0.389014700532258,
    "Inventory": 0.113489260847343,
    "Logistics": 0.111915410844742,
    "Office Supplies": 0.113080359944769,
    "Travel": 0.106835701004319,
    "Utilities": 0.16566456682657
  }
}
```

#### Python Request Example
```python
import requests

url = "http://127.0.0.1:8000/predict"
payload = {"text": "Blue Dart courier charges for warehouse delivery"}
response = requests.post(url, json=payload)

print(response.json())
```

---

## Docker Setup

### Using Docker CLI
1. **Build the container image**:
   ```bash
   docker build -t nextbill-api .
   ```
   *(Note: The model trains automatically during the image build process so the container is immediately ready.)*

2. **Run the container**:
   ```bash
   docker run -p 8000:8000 nextbill-api
   ```

### Using Docker Compose
Alternatively, run the app using Docker Compose:
```bash
docker-compose up --build
```
The FastAPI server will be reachable at `http://localhost:8000/`.

---

## Vercel Deployment

This project is configured to deploy directly to **Vercel** as a serverless Python function.

### Prerequisite: Model Binary
Because Vercel runs in a read-only serverless environment, the model **must** be pre-trained and checked into Git so it is packaged inside the deployment bundle.
1. Run `python scripts/train.py` locally to generate `models/invoice_classifier.joblib`.
2. Commit `models/invoice_classifier.joblib` to your Git repository (it is explicitly allowed by `.gitignore`).

### Steps to Deploy
1. **Using GitHub (Recommended)**:
   - Push your repository to GitHub.
   - Go to your [Vercel Dashboard](https://vercel.com/dashboard) and click **Add New Project**.
   - Select your GitHub repository.
   - Click **Deploy**. Vercel will automatically read `vercel.json` and build the serverless API.

2. **Using Vercel CLI**:
   - Install the Vercel CLI: `npm install -g vercel`
   - Run the deploy command from the `NextBill` directory:
     ```bash
     vercel
     ```
   - Follow the CLI prompts to deploy.

---

## Running Unit Tests
We use `pytest` for unit testing. Execute all tests in the virtual environment with:
```bash
pytest
```
This runs 5 separate tests validating text cleanup rules, model serialization/deserialization, and API route expectations.
