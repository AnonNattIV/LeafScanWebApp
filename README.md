# Plant Disease Detection Web App

## Project Overview
This repository wraps a fine-tuned EfficientNet-B0 model in a lightweight Flask interface. Point it at a photo of a plant leaf and it returns the disease label along with the probability scores. The trained weights (`efficientnet_b0_plant_disease.pth`) and the basic front end are already included, so you can focus on running or customizing the app.

- Inference-ready EfficientNet-B0 weights are bundled so you can run predictions immediately.
- Photos that are not a tomato, potato or pepper leaf are answered with **Unknown** instead of a wrong disease.
- A minimal Flask backend serves both the browser front end and a JSON `/predict` endpoint.
- The responsive UI in `templates/index.html` visualises confidence scores and shares care tips.

## Requirements
- Python 3.10 or newer with `pip`
- Git (optional, for cloning)
- A virtual environment tool such as `venv` (recommended)
- `curl` (optional, for command-line endpoint testing)

## Installation
### 1. Obtain the project files
- Clone the repository or download it as an archive and extract it.
- Ensure the model checkpoint (`efficientnet_b0_plant_disease.pth`) and label map (`class_names.json`) stay in the project root.

```powershell
# Windows (PowerShell)
git clone <repository-url>
cd project
```

```bash
# macOS / Linux
git clone <repository-url>
cd project
```

If you downloaded a ZIP, unzip it and open a shell in the extracted folder instead of running `git clone`.

### 2. Create and activate a virtual environment
Pick the commands that match your operating system.

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

When activation works, your prompt shows `(.venv)` before the current path. Deactivate with `deactivate` when you are done.

### 3. Install the Python packages
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
The first PyTorch install may take a few minutes because it downloads a large wheel. Add `--user` if you prefer per-user installs, and use `pip3` when your system distinguishes Python 3 from Python 2. All required packages (Flask, Torch, Torchvision, Pillow) are listed in `requirements.txt`.

### 4. Validate the bundled assets
`class_names.json` stores the human-readable labels that appear in the UI.
- The file is already populated with the tomato, potato, and pepper classes that match the bundled checkpoint.
- If you bring your own model, replace the entries so they match the new output order exactly.
- If the list is empty or the counts do not match the model outputs, the app falls back to generic names like `Class 0`.

> Tip: If you trained with `torchvision.datasets.ImageFolder`, the classes are sorted alphabetically by folder name, so you can copy the order straight from your training dataset.

### 5. Capture the environment (recommended)
For strict reproducibility, freeze the environment after installation so you can recreate it later or on another machine.

```bash
pip freeze > requirements.lock
```
Commit the generated `requirements.lock` file or store it alongside experiment notes.

## Running the web application
### Launch the development server
```bash
python app.py
```
Flask prints a URL such as `http://127.0.0.1:5000`. Set `FLASK_DEBUG=1` to enable auto-reload and the debugger (never on a public server), and `HOST`/`PORT` to change the bind address. Uploads are capped at 10 MB (`MAX_UPLOAD_MB`). Open it in a browser, choose a leaf image, and the UI will report "The plant appears healthy..." or "This plant is most likely affected by..." along with confidence scores for all classes.

### Confirm the REST endpoint
```bash
curl -F "image=@path/to/leaf.jpg" http://127.0.0.1:5000/predict
```
The server responds with JSON: `label`, `display_label` (friendly name), `confidence`, and `probabilities` sorted from most to least likely. Invalid images return `400`, oversized uploads `413`. A photo that is not a tomato, potato or pepper leaf returns the label `Unknown`. Replace `path/to/leaf.jpg` with an actual image of a leaf.

### Production server
```bash
gunicorn -w 2 -b 0.0.0.0:8000 app:app
```
Each worker loads its own copy of the model. On a shared CPU set `OMP_NUM_THREADS` (for example 2) so workers do not fight over cores. `GET /health` returns a JSON status for uptime checks.

### Run the tests
```bash
pip install pytest
python -m pytest -q
```

### Shut down
Press `Ctrl+C` in the terminal to stop the Flask development server.

## Reproducibility checklist
- Use the same Python version (3.10+) and install dependencies via `pip install -r requirements.txt`.
- Keep `efficientnet_b0_plant_disease.pth` and `class_names.json` in sync; mismatches cause incorrect predictions.
- Document the `pip freeze` output (see step 5) when you publish results or hand off the project.
- The train/val/test split is published as a GitHub release asset (`python training/get_data.py`).
- Run `python -m pip check` to confirm there are no dependency conflicts before sharing the environment.

## Dataset and retraining
The training images are not stored in git (they made cloning slow). Download them with
`python training/get_data.py`, then see [`training/README.md`](training/README.md) for training,
evaluation, accuracy numbers and why the model works on colour (not grayscale) images.

## Project structure
```
project/
|-- app.py                      # Flask entry point and HTTP endpoints
|-- model.py                    # EfficientNet loader and inference helpers
|-- class_names.json            # Label IDs aligned with the checkpoint outputs (16, incl. Unknown)
|-- disease_info.json           # Cause / symptoms / treatment text per class (Thai)
|-- class_names_display.json    # Optional display names shown in the UI
|-- efficientnet_b0_plant_disease.pth
|-- requirements.txt            # Runtime dependencies for the web app
|-- tests/                      # pytest suite for the Flask endpoints
|-- plant_disease_training.ipynb # Original 15-class training notebook
|-- training/                   # Fine-tune with Unknown class + shadows, evaluate, download data
|-- templates/
|   `-- index.html              # Upload form, fetch logic, and UI rendering
|-- static/
|   |-- styles.css              # Glassmorphism styling and responsive rules
|   `-- img/
|       |-- should/             # Example images that yield good predictions
|       `-- shouldnot/          # Example images to avoid
`-- README.md
```
The repository also contains a `.venv/` folder and `__pycache__/` directory when you run the code locally; these artefacts are not required for distribution.

**File reference**
- `app.py`: Boots the Flask app, exposes `/` for the UI and `/predict` for JSON inference, and wires in the model loader.
- `model.py`: Wraps EfficientNet-B0, handles preprocessing, inference, and label lookups for both display and prediction labels.
- `class_names.json`: Canonical class order exported from training; must match the checkpoint tensor order.
- `class_names_display.json`: Optional mapping that supplies friendly names for the front end while predictions still use `class_names.json`.
- `efficientnet_b0_plant_disease.pth`: Fine-tuned EfficientNet-B0 weights ready for inference.
- `templates/index.html`: Front-end page that collects the image, makes fetch calls, and renders results.
- `static/styles.css`: Styling for the single-page UI; references example images under `static/img/`.
- `disease_info.json`: Text shown under a prediction; edit it to change advice without touching HTML.
- `training/`: Scripts to download data, retrain and evaluate the model (see its README).
- `plant_disease_training.ipynb`: Jupyter notebook that fine-tunes EfficientNet-B0 and exports updated checkpoints.

## Troubleshooting & FAQs
- **PyTorch fails to install or complains about CUDA:** Try rerunning `pip install -r requirements.txt`. CPU wheels install by default; GPU support is optional.
- **Runtime error about label length:** Confirm `class_names.json` has the same number of entries as the model outputs.
- **State dict mismatch when loading the checkpoint:** Ensure you are using the provided EfficientNet-B0 checkpoint or retrain and update the classifier definition in `model.py`.
- **Large image uploads cause slow responses:** Compress or resize images before uploading, or add validation logic in `app.py` for production use.

### PowerShell activation blocked by a revoked certificate
Older Python releases signed the virtual-environment activation script with a certificate that has since been revoked. PowerShell therefore stops on `.\.venv\Scripts\Activate.ps1` with `A certificate was explicitly revoked by its issuer`.

1. Prefer installing a newer Python build (3.10.11+, 3.11.3+, 3.12.x), delete `.venv`, and recreate it with `python -m venv .venv`. The fresh `Activate.ps1` carries a valid signature.
2. Short-term, run PowerShell with a relaxed execution policy (`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`) before activating, or use `cmd` and run `.venv\Scripts\activate.bat`.
3. As a last resort, remove the signature block at the bottom of `.venv\Scripts\Activate.ps1` (between `# SIG # Begin signature block` and `# SIG # End signature block`) so it runs under `RemoteSigned`.

### Demo


https://github.com/user-attachments/assets/adfaa80f-0bc2-4244-833b-de720a8da9c8

https://github.com/user-attachments/assets/e2153f39-115e-4401-9f6d-02fad914ae6a

https://github.com/user-attachments/assets/4f46a6f8-5664-4fd7-920e-3459c73e16fc

https://github.com/user-attachments/assets/1f6ba39c-3267-49b9-a14b-53eeeb06678c


1. Demo: demo/demo.mp4 
2. Easy: demo/easy.mp4
3. Medium: demo/medium.mp4
4. Hard: demo/hard.mp4
