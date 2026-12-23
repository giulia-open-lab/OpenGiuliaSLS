# Giulia

A simulator for wireless radio access networks, developed at UPV.

[![Documentation](https://a11ybadges.com/badge?text=Documentation&logo=book-open)](https://giulia-open-lab.github.io/OpenGiuliaSLS/)
[![Matrix](https://a11ybadges.com/badge?logo=matrix)](https://matrix.to/#/!hbiCQOdYflhWRcHwyT:matrix.org?via=matrix.org)

Giulia is a system-level simulator written in Python, with parts in PyTorch. It models each user's channel and each
cell's power in 3GPP and ITU-R scenarios, on an event-driven core. It is developed for research on network
optimization and energy saving.

> [!NOTE]
> Giulia is in alpha: it is still under construction.

## Documentation

The documentation is at <https://giulia-open-lab.github.io/OpenGiuliaSLS/>:

- [Install Giulia](https://giulia-open-lab.github.io/OpenGiuliaSLS/start/) and run a
  [first simulation](https://giulia-open-lab.github.io/OpenGiuliaSLS/start/first-simulation/).
- [Capabilities and limitations](https://giulia-open-lab.github.io/OpenGiuliaSLS/capabilities/) of the current version.
- The [reference manual](https://giulia-open-lab.github.io/OpenGiuliaSLS/reference/architecture/), the
  [examples](https://giulia-open-lab.github.io/OpenGiuliaSLS/examples/) and the
  [API](https://giulia-open-lab.github.io/OpenGiuliaSLS/api/).
- The [publications](https://giulia-open-lab.github.io/OpenGiuliaSLS/publications/) that use Giulia.

The site's source is in [`website/`](website/). It is an alpha version: its design was made with Claude, to get a
first version online quickly and see what the documentation needs; a design made by people will follow. The content
is not invented: the numbers, ideas and explanations come from manuals, documentation and research written by people,
and from runs of Giulia itself.

Authors of the site: Matteo Bernabè (matteo.bernabe@iteam.upv.es) and David López-Pérez (d.lopez@iteam.upv.es).

## Install

Giulia uses Sionna 2 by NVIDIA, which is built on PyTorch and needs PyTorch 2.9+ and Python 3.11+. The validated
environment is Python 3.11 with Sionna 2.0.1, which brings in PyTorch 2.13.0 and its CUDA 13.0 runtime. The direct
dependencies are pinned in [`scripts/installer.sh`](scripts/installer.sh) and
[`scripts/installer_dependencies.sh`](scripts/installer_dependencies.sh); the full Conda snapshot, with the exact
PyTorch build, is [`environment.yml`](environment.yml).

Other packages: NumPy, Pandas, SciPy, Shapely, GeoPandas, PyProj, Matplotlib, Seaborn, scikit-learn, itur, Astropy,
Trimesh, Mitsuba.

The steps are in [Environment setup](docs/environment-setup.md) and on the site's
[install page](https://giulia-open-lab.github.io/OpenGiuliaSLS/start/).

## Shadowing maps and Git LFS

The spatially correlated shadowing maps (14 `*.mat` files, about 2.7 GB) are not in the repository, neither in Git
nor in Git LFS. Giulia looks for them in `shadowing/` at the root of the repository, or in the folder set by the
`SHADOWING_FILES` environment variable. Without them it stops with
`AssertionError: No .mat files found in the shadowing directory.`

To get them:

```shell
python scripts/download_shadowing_files.py
```

The download server is reachable only from the UPV network or its VPN; otherwise, ask a UPV member for the files. The
script unpacks the archive at the root of the repository: check that the `*.mat` files end up in `shadowing/`, or set
`SHADOWING_FILES` to the folder that holds them.

[Git LFS](https://git-lfs.com/) holds only the test references under `tests/references/` (about 665 MB), needed only
for the regression tests:

```shell
git lfs install
git lfs pull
```

## Run Giulia

Giulia runs from a configuration file, which sets the scenario and the outputs. `main.py` reads `config.yml` at the
root of the repository; if that file does not exist, it is created from the commented template
[`config.example.yml`](config.example.yml). The `config.yml` in the repository runs a 4G/5G multilayer scenario, which
is heavy and needs a GPU with a large memory. For a first, light run, use the template, an ITU-R M.2135 UMa scenario:

```shell
python main.py config.example.yml
```

Without an argument, `python main.py` uses `config.yml`. Both commands need the environment above. More in the
[Getting Started guide](GETTING_STARTED.md) and on the site's
[first simulation](https://giulia-open-lab.github.io/OpenGiuliaSLS/start/first-simulation/) page.

## Run the tests

The tests run models and distributions and compare them with precomputed references. More in the
[tests guide](tests/README.md) and on the site's [tests page](https://giulia-open-lab.github.io/OpenGiuliaSLS/examples/tests/).
