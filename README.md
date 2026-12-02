# MARULA

This supplement contains the MARULA code, configs, scripts, and small metadata
files needed to inspect the paper setup.

## Data

Primary experiments use the XTraffic city partitions `Alameda`,
`Contra_Costa`, and `Orange`. Their sensor manifests are under
`data/xtraffic/`.

`data/demo_marula/` is a tiny smoke-test sample. The full XTraffic time-series
archive is not included.

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Quick checks

Run the smoke demo:

```powershell
python scripts/run_demo.py
```

Run training after preparing a local dataset:

```powershell
python code/train_marula.py --cfg configs/marula/Alameda.py
```

Run tests:

```powershell
$env:PYTHONPATH = "$(Get-Location)\code"
python -m unittest discover -s tests -p "test_*.py"
```
