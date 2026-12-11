# Solar Panel Defect Classification Using Deep Learning

[Open the training and demo notebook in Colab](https://colab.research.google.com/github/Ashishsavarn/solar-defect-classifier/blob/main/notebooks/colab_train_and_app.ipynb)

Classify one panel image as clean, crack, hotspot, dust or electrical damage. The included synthetic generator lets you exercise the full workflow before collecting data. Simulated heat spots and burns are visual illustrations. A visible-light photo alone cannot establish panel temperature or electrical safety. Validate with representative field data and qualified inspection before using any predictions.

## Train on real infrared images

[Open the real-data notebook in Colab](https://colab.research.google.com/github/Ashishsavarn/solar-defect-classifier/blob/main/notebooks/colab_infrared.ipynb)

Start a fresh runtime, choose a T4 GPU if available, and run sections 1–4. Authorize Drive. No Kaggle account or manual download is needed. The notebook downloads the [Raptor Maps, Inc. InfraredSolarModules dataset](https://github.com/RaptorMaps/InfraredSolarModules/tree/88e2d1febbcefe401c17ec80b8973f36a02a1653) with its MIT license and checks the pinned archive hash. The archive stays under MyDrive/solar-defect-project/raptormaps-ir and its models subfolder holds checkpoints and reports. The synthetic run stays separate. Repeat setup after a reset and increase EPOCHS to continue training.

Use 24 × 40 grayscale infrared crops of single modules for this model. All 12 original classes are retained. Soiling includes more than dust, and diode anomalies are distinct from general electrical damage. Exact duplicate removal and exclusion of conflicting groups leave 19,972 images. The seeded split is image-level. Site and physical panel independence cannot be verified from the supplied metadata. Training uses inverse square root class weights and 64 × 64 inputs. The notebook includes a held-out example and an optional Streamlit upload interface.

A five-epoch CPU baseline reached 64.72% accuracy and 0.366 macro F1 on 2,996 test images. Soiling F1 was 0.091 and Diode-Multi F1 was 0.069. Treat these results as an initial benchmark. For research, see the [original workshop paper](https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf).

## Start in a browser

1. Open the notebook above and sign in to Google. To keep edits, choose **File → Save a copy in Drive**. If starting from a fork, set REPO_URL and REF to your repository and branch in section 2.
2. Choose **Runtime → Change runtime type** and select a GPU if available. CPU also works. Run the first cell and authorize Drive access after reviewing the code.
3. Run sections 2 and 3. Colab clones the source into temporary runtime storage and installs missing packages. GitHub stores code. Drive keeps data and model artifacts under `/content/drive/MyDrive/solar-defect-project`. No installation or download on your computer is needed.
4. For a first run leave ZIP unset and run section 4. If no images exist, it creates 40 JPEGs per class in Drive. A second run skips generation when images exist. Use a fresh folder after an interrupted generation.
5. Run section 5 for five epochs of the baseline CNN. Each epoch writes checkpoints directly to Drive. On a disconnect, reconnect and repeat sections 1–5 with the same dataset and settings. The notebook detects the last checkpoint. To continue longer, raise EPOCHS.
6. Run section 6 once model selection is finished. Inspect the confusion matrix (rows are true classes) and the report. Macro F1 gives each class equal importance. Weighted F1 accounts for class frequencies.
7. Run section 7 and use the app embedded below the first cell. Rerun that cell to refresh the preview. Select **Generated sample** or upload a JPEG, PNG or WebP. The app shows the predicted label, softmax scores, architecture and epoch. These scores are uncalibrated.
8. For an optional public URL set PUBLIC to True before launching section 7. The notebook downloads the Cloudflare tunnel client. Use only where permitted by the runtime provider. Anyone with the link can submit images through the third-party tunnel. Keep sensitive data private. The link expires when the tunnel stops.
9. When done, set FINISHED to True in section 8 and run it to stop both processes and flush and unmount Drive. Leave it False during **Run all**.

## Bring your own images

Use one class folder per label, with at least three distinct readable images per class. Collect considerably more for meaningful evaluation. Keep real and synthetic runs in separate data and model directories. For example, set DATA and MODELS in notebook section 2 to ROOT / 'field-data' and ROOT / 'field-models' before creating the folders.

```text
data/
  clean/
  crack/
  hotspot/
  dust/
  electrical_damage/
```

Alternatively, place a trusted ZIP in the Drive project folder with these five folders directly at its root. Set ZIP to ROOT / 'panels.zip' in section 4. It extracts to /content/data for faster reads. Keep the original ZIP on Drive and re-extract after each runtime reset. Avoid an extra enclosing directory in the ZIP.

The loader skips unreadable files, hashes decoded RGB pixels and dimensions with SHA-256, drops exact duplicates and rejects conflicting labels. It shuffles sorted files with seed 42 within each class. The default 70/15/15 split rounds per class to keep each represented. Paths and hashes must be disjoint. A partition fingerprint prevents evaluation or resumption on changed splits. Similar frames and different views of one physical panel may still leak information. For field studies, group by panel or site before splitting, or use one independent image per panel.

Training uses random flips, rotations up to 10 degrees, brightness and contrast jitter. All inputs become RGB, resized to 224 × 224, converted to tensors and normalized with ImageNet statistics. Validation, test and app inference omit augmentation.

## Commands and configuration

Run from the repository root in a Colab terminal or a Python 3.11/3.12 environment. In notebook cells prefix shell commands with an exclamation mark. For a CPU-only host, install a compatible CPU build of PyTorch and torchvision first using the [PyTorch selector](https://pytorch.org/get-started/locally/). Colab normally includes both.

```bash
python -m pip install -r requirements.txt
python -m src.data_pipeline --generate-sample-data
python src/train.py --epochs 5
python src/train.py --resume --epochs 10
python src/evaluate.py
streamlit run app/streamlit_app.py
```

Edit [the YAML defaults](configs/config.yaml) or supply --config PATH. Relative YAML data_dir and output_dir resolve under the Drive project in Colab and under the working directory elsewhere. CLI --data-dir and --output-dir override them literally. Use absolute paths in Colab. Mount Drive first. To generate and train in one command, add --generate-sample-data to training. The built-in renderer supports the original five names.

```bash
python src/train.py --data-dir data --output-dir models/mobile --model mobilenet_v2 --fine-tune-blocks 2 --epochs 8
python src/train.py --output-dir models/mobile --resume models/mobile/last_checkpoint.pt --epochs 12
python src/evaluate.py --output-dir models/mobile
streamlit run app/streamlit_app.py -- --model-path models/mobile/best_model.pt --locked
```

- **baseline_cnn** trains from scratch. **mobilenet_v2** and **efficientnet_b0** download ImageNet weights on first use. With --fine-tune-blocks 0 only the classifier trains. Positive N unfreezes the final N feature blocks and -1 trains all. Pair --no-pretrained with --fine-tune-blocks -1 for offline training from scratch.
- CUDA enables automatic mixed precision by default. Use --no-amp to disable it. Adjust --batch-size, --lr, --weight-decay, --dropout or --workers as needed.
- For a search run `python src/train.py --tune --output-dir models/search`. The YAML grid overrides the four corresponding single-run settings. Its 24 combinations each use the full epoch budget. Reduce the grid for short sessions. Only validation macro F1 determines the winner, with the earliest epoch retained on ties. Evaluate with the same output path.
- Use distinct output folders for new experiments. Fresh runs replace previous artifacts. Resume takes the saved architecture, optimizer, scheduler, scaler, trial and history from last_checkpoint.pt. It resumes at the next epoch and uses the larger of the saved and requested total epochs. Keep the same budget when resuming a grid search. Interrupted partial epochs repeat. Drive synchronization and GPU nondeterminism can affect recovery and reproducibility.

| Output | Contents |
| --- | --- |
| last_checkpoint.pt | Latest completed epoch, training state, class order, settings, split fingerprint and progress |
| best_model.pt | Highest validation macro F1 checkpoint across epochs and trials |
| metrics_history.json | Per-epoch losses, macro F1, learning rate and trial parameters |
| test_report.json | Accuracy, per-class and macro/weighted precision, recall, F1 and support |
| confusion_matrix.png | Test prediction counts |

## Host just the demo

On a lightweight CPU host install the dependencies and mount a trusted best_model.pt as a read-only file. The app requires no training images or pretrained downloads. Start it with the explicit path above. Add Streamlit server options before the double dash if your host requires a particular port. Use --locked on shared servers to disable arbitrary server-side checkpoint selection. Keep uploads private and never load untrusted checkpoints.

## Verify the pipeline

```bash
python -m pytest -q
```

Tests use small temporary synthetic datasets, CPU inference and randomly initialized models. They check duplicate handling and split isolation, shapes for all architectures, optimizer and scheduler restoration, resumed versus continuous training, validation selection, inference probabilities, report generation and dataset change detection. No weights or datasets are downloaded by tests.
