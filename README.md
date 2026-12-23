# pint-lite 🍻
[![main](https://github.com/open-atmos/pint-lite/actions/workflows/main.yml/badge.svg)](https://github.com/open-atmos/pint-lite/actions/workflows/main.yml)
[![codecov](https://codecov.io/gh/open-atmos/pint-lite/graph/badge.svg?token=AECEO075G7)](https://codecov.io/gh/open-atmos/pint-lite)

A lightweight mock of the [Pint](https://pint.readthedocs.io/en/stable/) physical-units package 
  aimed at interoperability with Python packages that, at times, handle plain floats only, e.g.,
  [SciPy](https://scipy.org), 
  [Numba](https://numba.readthedocs.io/en/stable/), 
  [JAX](https://docs.jax.dev/en/latest/101/index.html).
Pint-lite is a free and open-source project (GNU General Public License v3.0).

The goal of Pint-lite is to enable two modes of execution for number-crunching code:
  a unit-aware mode using `pint.UnitRegistry`, and a unit-naive mode using `pint_lite.LiteUnitRegistry`.
As a result, the same unit-friendly codebase can be used for unit-aware plotting and testing,
  while unit-naive execution can be used for number crunching.

Using units helps with:
- code readability: physical quantities are easier to understand when their units are explicit,
- unit testing: dimensional correctness can be checked during code development and testing,
- prefix handling: convenient support for nano-, micro-, milli-, kilo-, and other prefixes,
- unit conversions: consistent conversion between different representations of physical quantities.

Please note that the `LiteUnitRegistry` does not perform dimensional analysis,
  as it works in unit-naive mode of execution (e.g., for Numba or SciPy interoperability). 
However, since its interface mimics `pint.UnitRegistry`, the same code can also be used with 
  a genuine registry (yielding a unit-aware mode of execution, e.g. for unit testing).

For other approaches at Pint interoperability, see:
- https://pypi.org/project/solve_ivp_pint/
- https://pint.readthedocs.io/en/stable/advanced/wrapping.html

## ![PyPi](https://img.shields.io/badge/pypi-%23ececec.svg?style=for-the-badge&logo=pypi&logoColor=1f73b7) Installation 

Install the package using pip: 
```bash
pip install pint-lite
```

## ![Python](https://img.shields.io/badge/python-%233670A0.svg?style=for-the-badge&logo=python&logoColor=ffdd54) Usage
We demonstrate how to use the package using a set of code snippets with tests and assertions embedded in this README.md file
  (to actually run the code, you can use `pytest --markdown-docs`, see [section Development](#development)).

### Basic usage

Import `pint` and `pint_lite` packages and create two registries:
- `ureg = pint.UnitRegistry()` retains `pint` quantities and dimensional analysis
- `ur = pint_lite.distill(ureg)` a distilled version of `pint` registry that
  provides numerical conversion factors to base units and stores only floats
  in a `namedtuple` with element names matching the Pint API.

Variables can be defined as in Pint: using either multiplication by a unit or
  using the `Quantity` class constructor: 

```python
import pint

import pint_lite

ureg = pint.UnitRegistry()
ur = pint_lite.distill(ureg)


def density(si):
    """Calculate dry air density using unit registry `si`
    with an arbitrary chosen set of environmental conditions.
    """
    pressure = 1000 * si.hPa
    temperature = si.Quantity(300, si.K)
    dry_air_gas_const = 287.0 * si.m ** 2 / si.K / si.s ** 2

    return pressure / temperature / dry_air_gas_const


assert 1.0 * ur.kg / ur.m ** 3 < density(ur) < 1.5 * ur.kg / ur.m ** 3

# The same expressions with unit-aware pint registry and dimensional analysis enabled
assert density(ureg).check("[density]")
```

### ![SciPy](https://img.shields.io/badge/SciPy-%230C55A5.svg?style=for-the-badge&logo=scipy&logoColor=%white) [SciPy](https://scipy.org) interoperability
The lite registry `ur` can be used with SciPy numerical routines, i.e.,
  `scipy.optimize.root`, `scipy.integrate.solve_ivp`, `scipy.fft.fft`, 
  and many more that require arguments to be floats,
  and passing `pint.Quantity` yields `pint.errors.DimensionalityError`.


```python
import pint
import pytest
import scipy

import pint_lite


def try_to_solve(si):
    """Find the root of a simple function with physical units."""
    args = (10 * si.s**2, -4 * si.s)
    return scipy.optimize.root_scalar(
        f=lambda t, a, b: a / t + b, x0=1 * si.s, args=args
    ), args


ureg = pint.UnitRegistry()

# doesn't work with pint
with pytest.raises(pint.errors.DimensionalityError):
    try_to_solve(si=ureg)

# works with pint_lite
sol, (arg1, arg2) = try_to_solve(si=pint_lite.distill(ureg))

assert sol.converged, sol.flag
assert sol.root == -arg1 / arg2
```

### Numba/JAX interoperability
When trying to compile a function that takes an instance of `pint.Quantity` as argument 
  or uses any other element of Pint API, an incompatibility is reported:
```
TypingError('Failed in nopython mode pipeline (step: nopython frontend)
non-precise type pyobject
During: typing of ... by the following argument(s):
- argument 1: Cannot determine Numba type of <class \'pint.registry.UnitRegistry\'>')
```

The `LiteUnitRegistry` allows Numba/JAX to be used within JIT-compiled code in a unit-naive mode.
The `distill()` function accepts an optional `jit` argument, allowing the `Quantity` 
  helper to be decorated with a relevant JIT-compilation logic, see example below:

```python
import numba
import pint
import pytest

import pint_lite

jit = numba.jit

@jit
def f(arg, si):
    """Arbitrary calculation with physical units."""
    return arg * si.m**2


ureg = pint.UnitRegistry()

# doesn't work with pint
with pytest.raises(numba.core.errors.TypingError):
    f(arg=10, si=ureg)

# works with pint_lite
f(arg=10, si=pint_lite.distill(ureg, jit=jit))
```

### Custom units configuration
The `distill()` function can accept additional units (`add_units`) and prefixes (`add_prefixes`)
  to be included in the `LiteUnitRegistry`.
These extend the list of default units and prefixes, unless `no_defaults=True` is set, 
  in which case they replace the defaults.

Provided units must be valid (default or user-defined) units supported by the `pint.UnitRegistry` instance passed to the `distill()` function
  (see [Pint list of default units](https://pint.readthedocs.io/en/stable/default-units.html)).

```python
import pint

import pint_lite

ur = pint_lite.distill(ureg=pint.UnitRegistry(), add_units=("erg",))

dry_air_gas_const = 2.87e6 * ur.erg / ur.g / ur.K
```

All user-defined units in `pint.UnitRegistry` need to be added manually to distill function.
As an example, we define new `marathon` unit that corresponds to the length of the marathon
  in kilometres. 
To use it with `pint_lite`, we need to add it via `add_units`. 
The conversion to base units is done during distillation. 

```python
import pint

import pint_lite

ureg = pint.UnitRegistry()
ureg.define('marathon = 42.195 * km')

ur = pint_lite.distill(ureg, add_units=("marathon",))

assert 1 * ur.marathon == (1 * ureg.marathon).to_base_units().magnitude
```

We decided on a small subset of physical units (`u`) and prefixes (`p`) as defaults in `LiteUnitRegistry`
  due to the noticeable time it takes to instantiate a `LiteUnitRegistry`, and due to its size affecting 
  compilation times with Numba.
The `distill()` function creates a Cartesian product of units and prefixes (`u` x `p` elements).

To use all possible units supported by `Pint` you can run the following code:
```python
import pint

import pint_lite

ureg = pint.UnitRegistry()
pint_lite.distill(
        ureg,
        add_units=tuple(ureg._units.keys()),
        add_prefixes=tuple(ureg._prefixes.keys()),
        no_defaults=True,
    )

```

### Demo in a Jupyter Notebook
For the example of how to combine unit-aware and naive modes, check out the following Jupyter notebook:

 [![preview notebook](https://img.shields.io/static/v1?label=render%20on&logo=github&color=87ce3e&message=GitHub)](https://github.com/open-atmos/pint-lite/blob/main/example.ipynb)
 [![launch on mybinder.org](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/open-atmos/pint-lite.git/main?urlpath=lab/tree/example.ipynb)
 [![launch on Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/open-atmos/pint-lite/blob/main/example.ipynb)


## ![GitHub](https://img.shields.io/badge/github-%23121011.svg?style=for-the-badge&logo=github&logoColor=white) Development

### Setup and tooling
Clone repository and install the dependencies in the editable mode:

```bash
git clone git@github.com:open-atmos/pint-lite.git
cd pint-lite
pip install -e .
```

For local testing and CI purposes, additional dependencies are available. 
Install them using flags `dev` and/or `CI_version_pins`:

```bash
pip install -e ".[dev,CI_version_pins]"
```

In order to run tests included in this repository, you can use [pytest](https://pytest.org/). 
To run and test code inside the documentation (i.e., this `README.md` file), 
install [pytest-markdown-docs package](https://pypi.org/project/pytest-markdown-docs/)
and run `pytest` with the appropriate flag:

```bash
pytest --markdown-docs
```

In order to set up [pre-commit hooks](https://pre-commit.com/) used in the project, try:
```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
```
(further runs will be automatically triggered on each `git commit` invocation).

### Contributions
You're welcome to contribute to the project, human feedback is warmly welcome (PR, issue, comment, prompt)!
