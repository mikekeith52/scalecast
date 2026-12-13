# Testing Updates

## 1. Create a virtual environment

From root directory:

`uv venv` 

## 2. Activate the environment

Terminal:

```bash
source .venv/bin/activate
```

Powershell:

```powershell
.venv\Scripts\Activate.ps1
```

Command line:

```cmd
.venv\Scripts\activate.bat
```

## 3. Install the package in editable mode with pip
`uv pip install -e ".[test]"`

## 4. Run the tests
```bash
cd test
uv run test_all.py
```

If the resulting `error.log` file is free of errors, the test was successful.

## Updating Pypi
From root:

```bash
rm -rf dist build *.egg-info
uv run python -m build
twine check dist/*
twine upload dist/*
```