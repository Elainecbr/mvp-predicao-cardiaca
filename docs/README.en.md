# Academic MVP: heart disease classification with Machine Learning - ML [Português](../README.md)
## Postgraduate Program in Software Engineering — PUC-Rio - course: Intelligent Software Systems Engineering
### Student: Elaine das Chagas Bundscherer

Academic prototype for study, testing and experimentation with a machine learning notebook, a Flask API and a separate HTML/CSS/JavaScript interface. **It has not been clinically validated and must not be used for diagnosis, health decisions or real-world screening.** The predicted class is not an estimate of future risk.

The dataset is limited and cannot establish that the results apply to other populations or regions. Investigating demographic and geographic differences would require appropriate data and further evaluations beyond the scope of this MVP. Such characteristics must not be assumed or invented.

Machine learning is a field of computing, data science and artificial intelligence that allows systems to learn and improve from data rather than relying exclusively on additional programming. See [IBM: types of machine learning](https://www.ibm.com/br-pt/think/topics/machine-learning-types#1694164798) (Portuguese).

# The project

### This canvas follows Louis Dorard's official model presented in the slides for Lesson 1 — Intelligent Software Systems Engineering — at PUC-Rio, adapted to the system:

### ML Canvas block and project specification (CardioCare AI — Heart Disease Prediction)

1. **Value proposition:** provide an academic web prototype for studying and experimenting with heart disease classification, not for clinical screening or decisions.
2. **Data source:** the public Heart Failure Prediction Dataset (Kaggle), containing 918 records and 11 features, hosted at a public GitHub URL. Its use in this project does not constitute clinical validation.
3. **ML task:** supervised learning — binary classification:
   - Input (`X`): 11 patient attributes.
   - Output (`y`): class 0 (no heart disease) or class 1 (heart disease), according to the dataset's target,this is not a forecast of future risk.
4. **Features:** Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak and ST_Slope.
5. **Model creation:** offline training in Google Colab (Scikit-Learn), comparing KNN, Decision Tree (CART), Naive Bayes, SVM and Random Forest, with StandardScaler, MinMaxScaler and GridSearchCV optimization.
6. **Offline evaluation:** stratified 10-fold cross-validation on the 80% training split and final testing on the reserved 20% holdout. Pytest checks accuracy and recall ≥ 80% on the saved test split.
7. **Predictions:** the selected serialized model (`.pkl`) is included in a Flask REST API on a separate port, called on demand by the HTML/CSS/vanilla JavaScript form.
8. **Decisions and action:** the interface displays the experimental class and states that it is not a diagnosis and must not guide health decisions.
9. **Monitoring:** `api/test_app.py` checks the API and metric thresholds when run manually,continuous monitoring is not implemented.

## 2. Visual diagram of the Canvas flow

```mermaid
flowchart LR
    subgraph Business ["🎯 Business & Value"]
        direction TB
        V["<b>Value proposition:</b><br/>Academic heart classification experiment"]
        D["<b>Result:</b><br/>Experimental class 0 or 1, not for clinical use"]
    end
    subgraph Data ["🗄️ Data & Engineering"]
        direction TB
        F["<b>Source:</b> Heart Failure Dataset (918 records)"]
        A["<b>11 clinical features:</b><br/>Age, RestingBP, Cholesterol, ECG, etc."]
    end
    subgraph AI ["🧠 Modeling & Quality (MLOps)"]
        direction TB
        M["<b>Training (Colab):</b><br/>KNN, CART, NB, SVM, RF + GridSearchCV"]
        Q["<b>Evaluation:</b><br/>Holdout 80/20 + Pytest: accuracy and recall >= 80%"]
    end
    subgraph Prod ["🚀 Full-stack operation"]
        direction TB
        P["<b>Real-time execution:</b><br/>Front end (JS) ⇄ Flask API + model (.pkl)"]
    end
    Business --> Data --> AI --> Prod
```

## MVP architecture

<img width="546" height="565" alt="MVP architecture" src="https://github.com/user-attachments/assets/69756814-38fc-4eca-9fe5-bdd2702a6ffb" />

The updated notebook is at [api/MachineLearning/notebooks/Predicao_Doenca_Cardiaca_A.ipynb](api/MachineLearning/notebooks/Predicao_Doenca_Cardiaca_A.ipynb). The model was serialized with scikit-learn 1.6.1,compatibility with other versions is not guaranteed.

<img width="1010" height="454" alt="Project diagram" src="https://github.com/user-attachments/assets/2099b8c1-2206-4e8e-bd15-072e06aa70ec" />

## Project structure — front end and API

The project uses a **decoupled client-server architecture** in a **monorepo** [<sup>1</sup>](docs/acs-d-m.md) (Portuguese). A static front end (HTML/CSS/JS) communicates over HTTP/JSON with a Python/Flask REST API. The API incorporates the machine learning pipeline (`.pkl`), previously trained offline in the notebook, to perform real-time inference at `POST /predict`.

The project can run locally in a Python virtual environment (venv), without external infrastructure dependencies. Optional Docker and Docker Compose support is also provided, using Nginx to serve the front end and a dedicated API container.

The front end and API are in separate directories. Training and test files are inside the API directory, but training takes place in the notebook, independently of the application.

```text
mvp-predicao-cardiaca/
├── README.md                            # Portuguese project overview and instructions
├── README.en.md                         # English documentation
├── .gitignore                           # Local files ignored by Git
├── compose.yaml                         # Optional Docker API and front-end services
├── heart.csv                            # Copy of the public dataset used in the notebook
├── arquitetura-mvp.jpg                  # Project architecture image
├── api/                                 # Back end and ML experiment files
│   ├── app.py                           # Flask configuration and POST /predict route
│   ├── validacao.py                     # Validation, field order and mappings
│   ├── predicao.py                      # Pipeline loading and predict call
│   ├── requirements.txt                 # Python dependencies for API and tests
│   ├── test_app.py                      # Validation, API and model tests
│   ├── Dockerfile                       # API Docker image
│   ├── .dockerignore                    # Files excluded from the API image
│   ├── README                           # Existing file in the API directory
│   └── MachineLearning/
│       ├── notebooks/
│       │   ├── Predicao_Doenca_Cardiaca_A.ipynb  # Documented Colab experiment
│       │   └── predicao_doenca_cardiaca_a.py    # Python export of the notebook
│       ├── data/
│       │   ├── X_test_cardiaco.csv      # Encoded test split inputs
│       │   └── y_test_cardiaco.csv      # Expected test split classes
│       └── pipelines/
│           └── modelo_cardiaco_pipeline.pkl  # Trained StandardScaler and KNN
├── front/                               # Web interface
│   ├── index.html                       # Form and page content
│   ├── styles.css                       # Visual styles
│   ├── scripts.js                       # Fictional example and API communication
│   ├── img/consulta-cardiovascular.png  # AI-generated background image
│   ├── Dockerfile                       # Nginx front-end Docker image
│   └── .dockerignore                    # Files excluded from the front-end image
└── docs/
    ├── guia-estudo-apresentacao.md       # Notebook and application study guide
    ├── resultados-testes.md             # Test and refactoring record
    └── roteiro-video.md                 # Suggested script for a video up to three minutes
```

This tree describes the files in the local copy. Virtual environments, caches and Git's internal history are not shown.

## What is machine learning?

Instead of following rules programmed for every situation, machine learning (ML) uses algorithms to identify patterns in data and make predictions or recommendations based on them. As new data becomes available, a model can be updated or retrained to improve its estimates, although this does not happen automatically in every system.

For example, online stores may analyze previous purchases and other signals of interest to recommend products. These recommendations can personalize the experience but may also influence customer choices. Prediction quality depends on the data and the model,incomplete or biased data can lead to inappropriate results.

**Machine learning** is an area of computing in which algorithms learn patterns from data rather than relying only on manually written rules. This project uses **supervised learning**: during training, the algorithm receives examples with input features (`X`) and a known class (`y`).

The task is **classification**: using 11 variables recorded in the dataset, the model returns one of the classes in the `HeartDisease` column: `0` (no heart disease) or `1` (heart disease). This class is an experimental output, not a medical diagnosis or a proven forecast of future risk.

### How the experiment was conducted

The notebook, inspired by course materials (*Implementation of Machine Learning Models — Professor Tatiana Escovedo*), documents each stage:

1. **Loading and analyzing data:** reads [heart.csv](heart.csv) from a public URL and examines its columns, statistics and class distribution. The copy contains 918 records and 12 columns: 11 features and a target class.
2. **Preparation:** converts text categories to numbers and splits the data into 80% for training and 20% for testing, approximately preserving class proportions (stratified holdout).
3. **Comparison:** evaluates KNN, a classification tree, Naive Bayes, SVM and Random Forest using unscaled, standardized and normalized data. Stratified cross-validation divides the training data into ten folds to compare candidates.
4. **Optimization:** uses `GridSearchCV` to try hyperparameters for KNN, SVM and Random Forest, selecting the one with the highest mean cross-validation accuracy among these three optimized candidates.
5. **Evaluation and export:** evaluates the selected model on the reserved test split and saves the pipeline and `X_test` and `y_test` files. Performance tests use these files,they are not needed to answer application requests.

The pipeline in the current files contains a **`StandardScaler` and a KNN** with seven neighbors and Manhattan distance. KNN compares a new set of attributes with nearby training examples to produce a class. The fitted scaler is part of the saved pipeline,**category mappings are performed outside it** and must remain consistent between the notebook and API.

In the current experiment, the model achieved approximately **88.04% accuracy** and **91.18% recall for the positive class** on the test split. Of the 102 positive cases in this sample, 93 were identified and 9 were missed. These figures describe only this experiment: they do not establish clinical validity, absence of overfitting or equivalent performance in other populations. The dataset contains zero values for cholesterol and blood pressure that deserve investigation,their origin is not assumed here.

<img width="1317" height="850" alt="Experiment chart" src="https://github.com/user-attachments/assets/829a2571-62e2-4afa-b063-2b2c762efccb" />

For a detailed study of each step, see the [study and presentation guide](../docs/guia-estudo-apresentacao.md) (Portuguese). The notebook can be opened in [Google Colab](https://colab.research.google.com/drive/1mDXO10ZhG3y53Pxy_IkTbA_vl3N_huph),access depends on the Google Drive sharing permissions. MVP video: [presentation video](https://www.youtube.com/watch?v=gCa04O2Zgl0).

## Run locally without Docker

Python 3.11 to 3.13 is required. Clone the repository, enter the project directory and create a virtual environment. The example uses Python 3.13 on macOS or Linux,if you use another compatible version, replace `python3.13`:

```bash
git clone https://github.com/Elainecbr/mvp-predicao-cardiaca.git
cd mvp-predicao-cardiaca
python3.13 -m venv .venv-api
source .venv-api/bin/activate
python -m pip install -r api/requirements.txt
python api/app.py
```

In another terminal, from the same directory:

```bash
python3 -m http.server 8000 --directory front --bind 127.0.0.1
```

Open <http://127.0.0.1:8000>. The API runs at `http://127.0.0.1:5000`. These services are for local use and do not have authentication or production configuration. Press `Ctrl+C` in each terminal to stop its server.

To run the tests with the virtual environment activated:

```bash
python -m pytest api/test_app.py -q
```

To study detailed output or record a real run, use the VS Code integrated terminal (**Terminal → New Terminal**):

```bash
cd "/Users/elainebundscherer/Downloads/zz- MVP-VScode/mvp-predicao-cardiaca"
source .venv-api/bin/activate
python -m pytest api/test_app.py -v
```

The path above is the author's local development copy,anyone downloading the project must enter their own extracted or cloned directory. The environment and dependencies must already have been created and installed as described above.

To run only the evaluation of the saved model:

```bash
python -m pytest api/test_app.py::test_model_against_saved_test_split -v
```

There is no need to start the servers or Docker for these commands: Pytest imports modules, discovers `test_*` functions and supplies Flask's test client to functions that request it. This client runs the real application and model in memory, without opening an HTTP port. The application does not import `test_app.py`, and tests do not run automatically when the form is submitted.

`PASSED` means the checks succeeded,`FAILED` indicates a failure that needs investigation. The model evaluation computes accuracy and recall and checks the 0.80 thresholds. By default it does not print the metric values: `-v` shows test names and status, not a numerical report. Running `python api/test_app.py` directly does not replace running Pytest.

## Run with Docker (optional)

Install and start Docker Desktop with the Docker Compose plugin. From the project root:

```bash
docker compose up --build
```

Compose creates two independent containers: the Flask API on port 5000 and the Nginx-served front end on port 8080. Open <http://127.0.0.1:8080>,both services are available only on the local computer. Press `Ctrl+C` to stop them and remove the Compose containers with:

```bash
docker compose down
```

Port 5000 is used by the API in both options,port 8000 serves the local front end and 8080 serves the Docker front end. The corresponding ports must be free. Do not run both APIs on port 5000 simultaneously. The Flask server used here is intended for local demonstration, not production.

## Application and API flow

The model is loaded when the API starts. A prediction request does **not** retrain the model:

```mermaid
flowchart TD
    A["Form: 11 fields or fictional example"] --> B["JavaScript sends JSON to POST /predict"]
    B --> C{"Valid JSON and fields?"}
    C -- "No" --> D["API returns HTTP error"]
    C -- "Yes" --> E["validacao.py: categories and input order"]
    E --> F["predicao.py: calls loaded pipeline"]
    F --> G["StandardScaler → KNN"]
    G --> H["API returns class 0 or 1 as JSON"]
    H --> I["Front end displays experimental result"]
    F -. "Prediction error" .-> J["API logs the error and returns HTTP 500"]
```

1. The interface collects the 11 dataset variables, without name, phone number or date of birth, and sends JSON to `POST /predict`.
2. The API validates the fields, converts categories using the same mappings as the notebook and orders them as used during training.
3. The saved pipeline applies the scaler and classifier and returns `{"prediction": 0}` or `{"prediction": 1}`.

The route and Flask configuration are in [api/app.py](api/app.py), validation and mappings in [api/validacao.py](api/validacao.py), and model loading and execution in [api/predicao.py](api/predicao.py). The tests and their results are explained in [docs/resultados-testes.md](docs/resultados-testes.md) (Portuguese).

```mermaid
flowchart LR
    subgraph Client ["🖥️ Front end (port 8080)"]
        A["Web form<br/>(HTML / CSS / vanilla JS)"]
    end
    subgraph Server ["⚙️ Back-end API (Flask - port 5000)"]
        B["POST /predict route<br/>(schema validation)"]
        C["Preprocessing<br/>& pipeline (.pkl)"]
        D["Trained model<br/>(Scikit-Learn)"]
    end
    subgraph QA ["🛡️ Quality"]
        E["Automated tests<br/>(Pytest + accuracy and recall)"]
    end
    A -- "1. Sends data (JSON)" --> B
    B -- "2. Forwards validated data" --> C
    C -- "3. Scales and predicts" --> D
    D -- "4. Returns class (0 or 1)" --> B
    B -- "5. Displays result" --> A
    E -. "Checks API and model" .-> Server
```

The **Fill fictional example** option fills the 11 fields to demonstrate the application without personal data,it does not change the dataset or train the model. The limits shown beside fields are technical prototype validations, not clinical reference values.

# Front end

<img width="518" height="806" alt="Front-end screenshot" src="https://github.com/user-attachments/assets/cd78c40e-99d9-4265-8343-b7e008476345" />

The application does not save inputs. This does not guarantee compliance with Brazil's LGPD data protection law: clinical data is sensitive, and real-world processing requires appropriate assessment of security, privacy and legal basis. Do not use real data in this prototype.

Performance tests use the test split saved in the project,the 0.80 thresholds are initial technical checks, not clinical validity criteria. Pickle files should only be loaded from trusted sources: they can execute code when opened.

Dataset source: [Heart Failure Prediction Dataset, fedesoriano (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction). [heart.csv](heart.csv) is the copy used by the project. The interface is an initial implementation inspired by the author's mockup,its background image was generated by AI.
