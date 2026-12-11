# Fuzzy C-Means Clustering

A small NumPy implementation of fuzzy c-means clustering, with a Bokeh visualization example.

## Prerequisites

- Python 3.10 or newer
- Git

## Setup

```bash
git clone https://github.com/amirphl/fuzzy-cmean-clustring.git
cd fuzzy-cmean-clustring
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Run the example

```bash
python main.py
```

The example generates 1,000 deterministic two-dimensional points, fits five clusters, prints the cluster centers and memberships, writes `plot.html`, and opens the plot in a browser.

To generate the plot without opening a browser:

```bash
python main.py --no-show
```

## Use the clustering model

```python
import numpy as np

from fuzzy_clustering import FCM

data = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
model = FCM(n_clusters=2, m=2, max_iter=10, random_state=42)
membership = model.learn(data)

print(model.cluster_centers_)
print(membership)  # One row per point; each row sums to 1.
```

`random_state` makes initialization reproducible. Omit it for random initialization.

## Tests and linting

Install the development dependencies as shown above, then run:

```bash
pytest
ruff check .
ruff format --check .
```

The test suite includes a subprocess smoke test that runs the example and verifies that it creates `plot.html`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and pull request guidelines.

## License

No license has been selected yet. The repository owner must choose and add a license before others have explicit permission to use, modify, or redistribute this code.
