# ScentSpace

An applied machine learning project for molecular odor prediction
and molecular similarity exploration.

ScentSpace uses cheminformatics and machine learning to explore
relationships between molecular structures and human-annotated
odor descriptors.

## Technology

Python, PyTorch, RDKit, Scikit-learn, FastAPI, Streamlit.

## Development Setup

Install [uv](https://docs.astral.sh/uv/) if you haven't already.

```bash
uv sync --dev
uv run python -c "import scentspace; print(scentspace.__version__)"
```

## Scientific Disclaimer

ScentSpace predicts recorded odor descriptors. It does not establish
the exact real-world smell, safety, toxicity, or odor intensity of
a chemical compound.
