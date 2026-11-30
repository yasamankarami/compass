# Background

> Understanding Communication Networks in Molecular Complexes 


**compass** is an advanced computational tool that analyzes the communication networks between protein-protein and protein-nucleic acid complexes. It leverages molecular dynamics (MD) simulation data to extract essential inter-residue properties, including dynamical correlations, interactions, and distances. For a comprehensive methodological introduction, please refer to the following [paper](https://doi.org/10.1021/acs.jctc.5c00445).

Development continues at [gitlab.inria.fr/delta/compass](https://gitlab.inria.fr/delta/compass); releases are mirrored here.

The code as used in the paper is tagged `v1.0+jctc2025`. Later releases fix small bugs (see [CHANGELOG.md](CHANGELOG.md)), so results may differ slightly.


## Installation
The installation of **compass** is straightforward. It needs Python 3.10 or newer; just type the following command in your terminal (it works in a venv or a conda environment):

```bash
   pip install mdcompass
```

The package is called **mdcompass** on PyPI, as the name compass was already taken there; the command and the Python module are still called `compass`. To install the latest code from the repository instead:

```bash
   pip install "git+https://github.com/yasamankarami/compass.git"
```
   
## Basic usage
As a command-line tool, **compass** requires only the path to a well-structured configuration file (refer to the [documentation](#documentation) for instructions on preparing it). Once installed, you can run it using the following command:

```bash
   compass path-to-config-file.cfg
``` 

Optional outputs can be switched off when they are not needed:

- `--no-images`: no PNG plots
- `--no-pymol`: no PyMOL scripts
- `--no-shortest-paths`: no shortest paths between all residue pairs, and so no top paths
  (the slowest and largest output)

```bash
   compass path-to-config-file.cfg --no-images --no-pymol --no-shortest-paths
```

## Documentation

For comprehensive documentation and tutorials, visit [the wiki](https://github.com/yasamankarami/compass/wiki).

## Contributing
To report a bug or propose a change, open an issue on the repository.


## License
This project is licensed under the BSD 3-Clause License. For more details, check the [LICENSE](LICENSE) file.


## Citation
If you use **compass** in your research, please let us know by citing the following paper:

```
Bheemireddy S, González-Alemán R, Bignon E, Karami Y. Communication pathway analysis within protein-nucleic acid complexes. J. Chem. Theory Comput. 2025, 21(17), 8255-8266.
```
