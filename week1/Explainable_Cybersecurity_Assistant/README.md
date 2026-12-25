# Explainable Cybersecurity Assistant

A beginner-friendly Python project that classifies NSL-KDD network traffic, explains model predictions, and answers cybersecurity questions using retrieved reference notes.

## Project folders

- `datasets/raw/NSL_KDD/` — official NSL-KDD training and test files
- `datasets/raw/CICIDS2017/` — optional separate benchmark folder
- `notebooks/` — notebooks for Steps 1 to 5
- `models/` — saved preprocessing, classifier, and FAISS index
- `knowledge_base/` — text or PDF documents used by the RAG assistant
- `src/rag_assistant.py` — document retrieval and local answer generation
- `app/streamlit_app.py` — Streamlit dashboard
- `main.py` — app entry point

## Install packages

Open a terminal in the project folder and run:

```text
pip install -r requirements.txt
```

The first RAG run downloads the sentence embedding model and the local Flan-T5 model. Internet access is needed for this first download. No LLM API key is required.

## Run the notebooks

Open the project folder in VS Code and run these notebooks in order:

1. `notebooks/01_dataset_collection.ipynb`
2. `notebooks/02_data_understanding_preprocessing.ipynb`
3. `notebooks/03_machine_learning.ipynb`
4. `notebooks/04_explainable_ai.ipynb`
5. `notebooks/05_retrieval_augmented_assistant.ipynb`

Run notebooks with the project folder as the current folder. Steps 2 and 3 create the model files. Step 5 builds the FAISS index and its chunk data.

The NSL-KDD partitions stay separate: `KDDTrain+.txt` is used for training and `KDDTest+.txt` for evaluation. CICIDS2017 is optional and must remain a separate benchmark.

## Start the dashboard

After running the required notebooks, run:

```text
streamlit run main.py
```

Use the sidebar to open the dashboard pages. Upload a CSV on the Threat Detection page. It must include all 41 NSL-KDD network feature columns. Extra columns such as `label` and `difficulty_level` are ignored for prediction.

The XAI page explains a selected uploaded row with feature importance, SHAP, and LIME. It can also generate a threat report using the prediction, SHAP features, and retrieved knowledge. The AI Cybersecurity Assistant page accepts general questions and displays its retrieved sources.

## Notes

- Unknown categories in categorical input features are handled by the saved one-hot encoder.
- Rows with missing values or invalid numeric feature values must be corrected before prediction.
- Model predictions are indicators for investigation, not proof of an incident.
- The optional CICIDS2017 folder is separate and is not included in NSL-KDD training.

## Windows પર પ્રોજેક્ટ ચલાવવાની રીત (ગુજરાતીમાં)

### જરૂરી વસ્તુઓ

- Python 3.11 અથવા તેનાથી નવું અને VS Code ઇન્સ્ટોલ કરો.
- આ પ્રોજેક્ટનું ફોલ્ડર VS Codeમાં ખોલો.
- પેકેજ ઇન્સ્ટોલ કરવા માટે ઇન્ટરનેટ કનેક્શન રાખો. પ્રથમ AI assistant ઉપયોગ વખતે language models પણ ડાઉનલોડ થાય છે.

### 1. Virtual environment બનાવો

VS Codeમાં **Terminal → New Terminal** ખોલો અને project folderમાં હોવાની ખાતરી કરો. પછી PowerShellમાં ચલાવો:

```powershell
py -m venv .venv
```

જો `.venv` પહેલેથી જ બનાવેલું હોય, તો આ command ફરી ચલાવવાની જરૂર નથી.

### 2. Packages ઇન્સ્ટોલ કરો

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset અને model તૈયાર કરો

જો `datasets/raw/NSL_KDD/`માં `KDDTrain+.txt` અને `KDDTest+.txt` ન હોય, તો પહેલા `notebooks/01_dataset_collection.ipynb` ચલાવી dataset મેળવો. પછી VS Codeમાં notebooks આ ક્રમમાં ચલાવો:

1. `notebooks/01_dataset_collection.ipynb`
2. `notebooks/02_data_understanding_preprocessing.ipynb`
3. `notebooks/03_machine_learning.ipynb`
4. `notebooks/04_explainable_ai.ipynb`
5. `notebooks/05_retrieval_augmented_assistant.ipynb`

દરેક notebookમાં ઉપરથી નીચે સુધી **Run All** કરો. VS Code notebook માટે `.venv` Python interpreter પસંદ કરો. Dashboard માટે notebooks 02 અને 03ના trained model files જરૂરી છે. AI assistant અને threat report માટે notebook 05 પણ ચલાવો. Notebook 05 પ્રથમ વખત embedding અને Flan-T5 models ડાઉનલોડ કરી શકે છે.

### 4. Dashboard શરૂ કરો

Terminalમાં projectના મુખ્ય folderમાંથી ચલાવો:

```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py
```

Browserમાં `http://localhost:8501` ખુલશે. Dashboard બંધ કરવા માટે terminalમાં `Ctrl+C` દબાવો.

### 5. Threat detection અજમાવો

Sidebarમાંથી **Threat Detection** પસંદ કરો અને CSV upload કરો. CSVમાં NSL-KDDના તમામ 41 feature columnsનાં નામ હોવા જોઈએ; ખાલી કે ખોટા numeric values ન હોવા જોઈએ. પરિણામો download કરવા માટે **Download prediction results** પસંદ કરો. પછી **XAI Explanation**માં row પસંદ કરીને તેની explanation જુઓ.

### સામાન્ય સમસ્યાઓ

- `No module named ...` આવે તો પગલું 2ના બંને install commands ફરી ચલાવો.
- Model files મળતાં ન હોય તો notebooks 02 અને 03 સફળતાપૂર્વક ચલાવ્યા છે તેની ખાતરી કરો.
- Assistant માટે knowledge index ન મળે તો notebook 05 ચલાવો અને `models/cybersecurity_knowledge.index` તથા `models/cybersecurity_chunks.json` બને છે તેની ખાતરી કરો.
- `streamlit` command ન મળે તો ઉપર આપેલો `python.exe -m streamlit` command વાપરો.
