# Co-evolution of Reputation, Triadic Closure Networks and Public Goods Games

This repository contains the code and data used in the manuscript **“Co-evolution of Reputation, Triadic Closure Networks and Public Goods Games.”** It includes the main R-TCN-PGG simulations, parameter-scan experiments, control and benchmark models, Bitcoin-Alpha-based empirical-network simulations and parameter estimation, initial-condition generation, and statistical analyses.

## Repository structure

```text
.
├── B\_A\_R\_TCN\_PGG/
│   ├── B\_A\_R\_TCN\_PGG.py
│   └── run\_B\_A\_R\_TCN\_PGG.py
├── Fu\_baseline/
│   ├── Fu\_baseline.py
│   └── run\_Fu\_baseline.py
├── holme\_kim\_baseline/
│   ├── holme\_kim\_baseline.py
│   └── run\_holme\_kim\_baseline.py
├── R\_TCN\_PGG/
│   ├── R\_TCN\_PGG.py
│   └── run\_R\_TCN\_PGG.py
├── R\_TCN\_PGG\_fixed\_size\_rewiring/
│   ├── R\_TCN\_PGG\_fixed\_size\_rewiring.py
│   └── run\_R\_TCN\_PGG\_fixed\_size\_rewiring.py
├── simplify\_R\_TCN\_PGG/
│   ├── simplify\_R\_TCN\_PGG.py
│   └── run\_local\_gamma\_eta\_scan.py

├── data/
│   ├── initial/
│   ├── initial\_3100/
│   ├── coop/
│   └── soc-sign-bitcoinalpha.csv.gz
├── generate\_initial\_conditions.py
├── run\_cooperation\_significance\_analysis.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

### Main components

* **`R\_TCN\_PGG/`**: Main simulations for the reputation, triadic closure network and public goods game (R-TCN-PGG).
* **`simplify\_R\_TCN\_PGG/`**: Streamlined and optimized parameter-scan code used for phase-diagram experiments.
* **`R\_TCN\_PGG\_fixed\_size\_rewiring/`**: Rewiring-control experiments used to compare structural adaptation with the main growth model.
* **`holme\_kim\_baseline/`**: Holme-Kim preferential-attachment and triad-formation benchmark.
* **`Fu\_baseline/`**: Fu-style reputation-based partner-switching benchmark on a fixed-size network.
* **`B\_A\_R\_TCN\_PGG/`**: Bitcoin-Alpha-based parameter estimation and empirical-network simulation experiments.
* **`generate\_initial\_conditions.py`**: Generates the reproducible initial network and initial strategy assignments.
* **`run\_cooperation\_significance\_analysis.py`**: Performs the permutation-based statistical analyses reported in the manuscript.
* **`data/`**: Input data, generated initial conditions, and cooperation-rate files used by the analysis scripts.

## Requirements

Python 3.10 or later is recommended.

Install the required Python packages with:

```bash
pip install -r requirements.txt
```

`numba` is used for acceleration in selected simulations. Some scripts provide a slower fallback when it is unavailable.

## Data

### Synthetic initial conditions

Initial networks and strategy assignments can be regenerated with:

```bash
python generate\_initial\_conditions.py
```

The main synthetic-network experiments use fixed random seeds to ensure reproducibility.

### Bitcoin-Alpha

The empirical-network experiments use the **Bitcoin Alpha trust weighted signed network** from the Stanford Network Analysis Project (SNAP):

https://snap.stanford.edu/data/soc-sign-bitcoinalpha.html

The original data file is:

```text
soc-sign-bitcoinalpha.csv.gz
```

and each record contains:

```text
SOURCE, TARGET, RATING, TIME
```

When using the Bitcoin-Alpha dataset, please also cite:

> Kumar, S., Spezzano, F., Subrahmanian, V. S., \& Faloutsos, C. (2016). Edge Weight Prediction in Weighted Signed Networks. \*2016 IEEE 16th International Conference on Data Mining (ICDM)\*, 221–230.

If the raw SNAP dataset is not redistributed in this repository, download it from the SNAP page above and place it in the location expected by the Bitcoin-Alpha scripts.

## Reproducibility settings

Unless otherwise stated in an individual experiment script, the main synthetic-network simulations use:

|Parameter|Value|
|-|-:|
|Monte Carlo runs|50|
|Simulation horizon T|3000|
|Base random seed|42|
|New-node degree m|2|
|Reputation bias intensity gamma|1.0|
|Triadic-closure probability eta|1.0|
|PGG multiplication factor r|3.5|
|Cooperation cost c|1.0|
|Fermi noise kappa|0.5|
|Strategy-update probability mu|0.1|
|Reputation memory beta|0.8|
|Reputation increment alpha|0.2|

Experiment-specific deviations from these default settings, as well as rewiring settings and empirical parameter estimates, are defined in the corresponding `run\_\*.py` files.

The statistical-analysis script uses a fixed permutation-test seed and 100,000 permutations, as specified directly in the script.

## Running the experiments

### Main R-TCN-PGG simulation

```bash
python R\_TCN\_PGG/run\_R\_TCN\_PGG.py
```

### Parameter-scan experiments

```bash
python simplify\_R\_TCN\_PGG/run\_local\_gamma\_eta\_scan.py
```

### Rewiring control

```bash
python R\_TCN\_PGG\_fixed\_size\_rewiring/run\_R\_TCN\_PGG\_fixed\_size\_rewiring.py
```

### Holme-Kim benchmark

```bash
python holme\_kim\_baseline/run\_holme\_kim\_baseline.py
```

### Fu benchmark

```bash
python Fu\_baseline/run\_Fu\_baseline.py
```

### Bitcoin-Alpha experiments

```bash
python B\_A\_R\_TCN\_PGG/run\_B\_A\_R\_TCN\_PGG.py
```

### Statistical analysis

```bash
python run\_cooperation\_significance\_analysis.py
```

## Outputs

Each experiment creates its output directories automatically. Simulation outputs include cooperation-rate trajectories and, where required, network-structure statistics and degree-distribution snapshots.

The statistical-analysis script produces an Excel workbook containing descriptive statistics, seven-model omnibus permutation tests, reputation × triadic-closure interaction tests, and planned Model 1 versus Model 2–7 comparisons.

## Notes on reproducibility

* Random seeds are explicitly specified in the experiment scripts.
* Monte Carlo runs use deterministic run-specific seeds derived from the base seed.
* Initial network and strategy files should not be modified after the reported experiments are generated.
* Output files generated by the scripts should not be used as input unless explicitly stated.
* Paths should remain relative to the repository root so that the repository can be cloned and executed on another machine without editing user-specific absolute paths.

## Citation

If you use this repository, please cite the associated manuscript:

> \*\*Co-evolution of Reputation, Triadic Closure Networks and Public Goods Games\*\*

Full citation information will be added after publication.

## License

The source code in this repository is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

The Bitcoin-Alpha dataset is provided by the Stanford Network Analysis Project (SNAP) and is not covered by this repository's MIT License. Please refer to the original data source for its terms of use and citation requirements.

