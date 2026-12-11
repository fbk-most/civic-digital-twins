# Civic-Digital-Twins Modeling Framework

[![Build Status](https://github.com/fbk-most/civic-digital-twins/actions/workflows/ci-release.yml/badge.svg)](https://github.com/fbk-most/civic-digital-twins/actions) [![codecov](https://codecov.io/gh/fbk-most/civic-digital-twins/branch/main/graph/badge.svg)](https://codecov.io/gh/fbk-most/civic-digital-twins) [![PyPI version](https://img.shields.io/pypi/v/civic-digital-twins.svg)](https://pypi.org/project/civic-digital-twins/) [![Python Versions](https://img.shields.io/pypi/pyversions/civic-digital-twins.svg)](https://pypi.org/project/civic-digital-twins/) [![License](https://img.shields.io/pypi/l/civic-digital-twins.svg)](https://pypi.org/project/civic-digital-twins/)

This repository contains a Python package implementing a Civic-Digital-Twins
modeling framework. The framework is designed to support defining digital
twins models and evaluating them in simulated environments with varying
contextual conditions. We develop this package at [@fbk-most](
https://github.com/fbk-most), a research unit at [Fondazione Bruno Kessler](
https://www.fbk.eu/en/).

*Note: this package is currently in an early development stage.*

## Conceptual Overview

The framework is organised in three layers.

### Engine layer

The engine (`civic_digital_twins.dt_model.engine`) is an embedded DSL
compiler.  The programmer builds a *computation graph* (DAG) by composing
typed nodes — constants, placeholders, and operations — using ordinary Python
expressions.  The graph is then linearised by topological sorting and
evaluated by a NumPy-based interpreter that maps each node to the
corresponding `numpy` operation.

```python
import numpy as np

from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor

a = graph.placeholder("a")
b = graph.placeholder("b")
c = a * 2 + b

state = executor.State(values={a: np.asarray(3.0), b: np.asarray(1.0)})
executor.evaluate_nodes(state, *linearize.forest(c))
print(state.get_node_value(c))  # 7.0
```

See [docs/design/dd-cdt-engine.md](docs/design/dd-cdt-engine.md) for a
full description of the engine.

### Model layer

The model layer (`civic_digital_twins.dt_model.model`) provides typed
building blocks for defining a digital-twin model on top of the engine:

- **`Index`** / **`TimeseriesIndex`** — named wrappers around graph nodes.
  An index can be a constant, a distribution (sampled at evaluation time),
  or a formula.
- **Axes** — an index's value can vary along DOMAIN axes (time, zones,
  entities), declared with `axes=`; a `DomainAxis` may declare its length
  and the labels of its members.  A *shape class*
  (`class ZoneTimeIndex(Index, axes=(ZONE, TIME_AXIS))`) fixes the axes
  once, and contracts check fields by axes.
- **`Model`** — a typed computation unit.  Use the `@define` decorator to
  declare a `Model` subclass via a `compute()` method; `@inputs`, `@outputs`,
  and `@expose` decorators mark the contractual interface.  Sub-models are
  wired via constructor arguments in `compute()`, producing a composable
  pipeline.
- **`ModelVariant`** — selects among pre-constructed `Model` implementations
  sharing the same I/O contract.  The active variant is resolved by a string
  key (static) or a `CategoricalIndex`/graph node (runtime dispatch).

```python
from scipy import stats

from civic_digital_twins.dt_model import DistributionIndex, Index, Model, define, inputs, outputs

@define("example")
class ExampleModel(Model):
    @inputs
    class Inputs:
        x: DistributionIndex
        y: DistributionIndex

    @outputs
    class Outputs:
        result: Index

    def compute(self, inputs: Inputs) -> Outputs:
        result = Index("result", inputs.x + inputs.y)
        return ExampleModel.Outputs(result=result)

model = ExampleModel(inputs=ExampleModel.Inputs(
    x=DistributionIndex("x", stats.uniform, {"loc": 0.0, "scale": 1.0}),
    y=DistributionIndex("y", stats.uniform, {"loc": 0.0, "scale": 1.0}),
))
```

See [docs/design/dd-cdt-model.md](docs/design/dd-cdt-model.md) for the full
reference: index types, `Model` API, `ModelVariant`, and the domain modeling
pattern; see [docs/design/dd-cdt-modularity.md](docs/design/dd-cdt-modularity.md)
for multi-model composition and decomposition patterns.

### Simulation layer

The simulation layer (`civic_digital_twins.dt_model.simulation`) runs a
model against one or more scenarios:

- **`Scenario`** — wraps a model with optional value overrides and parameter
  axes; the canonical first argument to `Evaluation` and all ensemble classes.
- **`Evaluation`** — evaluates a model over an ensemble of *weighted
  scenarios*, each of which maps every abstract index to a concrete value,
  and returns an `EvaluationResult`.
- **Ensembles** — `DistributionEnsemble`, `PartitionedEnsemble` and
  `CrossProductEnsemble` draw or enumerate the scenarios; they implement
  the `AxisEnsemble` protocol that `Evaluation` consumes.
- **`EvaluationResult`** — reads the results as labelled arrays:
  `expected(index)` (the expected value), `samples(index)` (each sample),
  and `probabilities(by=...)` (the probabilities of categorical outcomes).

See [docs/design/dd-cdt-simulation.md](docs/design/dd-cdt-simulation.md) for
the full reference: `Scenario`, ensembles, `Evaluation`, `EvaluationResult`,
`EvaluationHandle`, and `ModelEvaluator` — the higher-level runner used by
the worked examples (see Usage patterns below).

Besides the three layer subpackages, `civic_digital_twins.dt_model` hosts two
top-level modules (`axes`, `graph`) with narrowly-scoped, deliberate roles —
see [civic_digital_twins/dt_model/README.md](civic_digital_twins/dt_model/README.md)
for the package-layout policy.

### Usage patterns

The `examples/` directory contains two worked examples, both driven through
a domain-specific `ModelEvaluator` subclass
(`civic_digital_twins.dt_model.simulation.runner`) rather than calling
`Evaluation` directly: `evaluator.evaluate(Scenario(model, ...),
EvaluationConfig(...))` runs the engine internally and returns a
domain-specific `ModelOutput` — a JSON-serialisable, optionally resumable
summary — rather than a raw `EvaluationResult`.  Both use the
`@define`/`compute()` API (`@inputs`, `@outputs`, `@expose`, `ModelVariant`) —
see [docs/design/dd-cdt-modularity.md](docs/design/dd-cdt-modularity.md).

They differ in whether the model has *context variables*: categorical
scenario factors outside the modeller's control (e.g. season, weather),
as opposed to `DistributionIndex` parameters, which represent uncertainty
the modeller chooses to sample directly.

**Direct pattern** (`examples/mobility_bologna/`) — no context variables,
only `DistributionIndex` parameters.  `DistributionEnsemble` draws *S*
Monte-Carlo samples to produce weighted scenarios.

**Context-variable pattern** (`examples/overtourism_molveno/`) — the model
has categorical context variables (season, weather, …), expressed as
`CategoricalIndex`, and quantities whose distribution depends on that
context, expressed as `ConditionalDistributionIndex`.  Internally,
`CrossProductEnsemble` enumerates the context combinations into weighted
scenarios, and presence quantities are swept over a multi-dimensional grid
via `Evaluation.evaluate(parameters={pv: array, …})`.

## Installation

The package name is `civic-digital-twins` on [PyPi](
https://pypi.org/project/civic-digital-twins/). Install
using `pip`:

```bash
pip install civic-digital-twins
```

or, using `uv`:

```bash
uv add civic-digital-twins
```

The main package name is `civic_digital_twins`:

```python
import civic_digital_twins
```

or

```python
from civic_digital_twins import dt_model
```

## Minimum Python Version

Python 3.12 (deprecated: support will be removed in a future milestone; use
Python 3.13 or later). Tested against Python 3.12, 3.13, 3.14, and 3.15.

## API Stability Guarantees

The package is currently in an early development stage. We do not
anticipate breaking APIs without a good reason to do so, yet, breaking
changes may occur from time to time. We generally expect subpackages
within the top-level package to change more frequently.

## Development Setup

We use [uv](https://astral.sh/uv) for managing the development environment.

To get started, run:

```bash
git clone https://github.com/fbk-most/civic-digital-twins
cd civic-digital-twins
uv venv
source .venv/bin/activate
uv sync --dev
```

We use [pytest](https://docs.pytest.org/en/stable/) for testing. To run
tests use this command (from inside the virtual environment):

```bash
pytest
```

Pull requests are automatically tested using GitHub Actions. PRs targeting
`dev` run the fast [`CI (dev)`](.github/workflows/ci-dev.yml) workflow
(format, lint, type-check, tests on Python 3.12). PRs targeting `main` run
the full [`CI (release)`](.github/workflows/ci-release.yml) workflow (all
Python versions, doc examples, domain examples, SPDX check, dependency
audit, and build smoke test).

Significant portions of this codebase — implementation, tests, and
documentation — are developed with AI coding assistants (primarily
Claude/Claude Code, also GitHub Copilot and OpenAI tools), directed and
reviewed by the project's maintainers, who remain responsible for the
correctness and design of everything merged.

## Updating Dependencies

```bash
uv self update
uv sync --upgrade
```

## Development model

This project follows a simplified GitHub Flow with an explicit `dev` branch:

```
feature/* ──PR─▶ dev ──PR─▶ main ──tag─▶ PyPI
           (CI dev)   (CI release)  (publish)
```

- **Feature work** happens on short-lived branches cut from `dev`.
- **`dev`** is the integration branch. It always carries a `+dev` version
  marker (e.g. `0.11.0+dev`).
- **`main`** contains only released commits. Merging `dev` into `main` is
  always immediately followed by a version tag and a PyPI release. Only
  repository admins can update `main` and create release tags.

## Releasing

Steps 2–4 must be performed by a repository admin: they push directly to the
protected `dev` branch, merge into `main`, and push a release tag — all of
which only admins can do (see
[docs/repository-setup.md](docs/repository-setup.md)).

Every PR into `main` — the `dev → main` release PR, a hotfix PR, or a fix
merged straight into `main` before tagging — must end its description with
the line:
```
Release-PR: true
```
GitHub uses the PR description as the merge commit message, so the commit
that lands on `main` carries the trailer. `main`'s commits later become part
of `dev`, where the trailer tells `CI (dev)` that their version legitimately
has no `+dev` marker. `CI (dev)` also skips that check for any commit already
contained in `main`, as a second safeguard.

### Step 1 — Merging a feature PR into `dev`

Before opening the PR, verify locally:

- Tests pass: `uv run pytest`
- Format, lint, and type-check pass: `uv run ruff format --check .`,
  `uv run ruff check .`, `uv run pyright`
- `CHANGELOG.md` `[Unreleased]` section updated (Added / Changed / Removed /
  Fixed; breaking changes flagged).
- Design docs (`docs/design/`) updated if public API or architecture changed.
- SPDX licence header present on any new `.py` or `.md` file.

Open the PR targeting `dev`. The `CI (dev)` workflow runs automatically; merge
once it is green.

### Step 2 — Preparing a release (promoting `dev` to `main`)

Perform the following steps on the `dev` branch before opening the
`dev → main` PR:

1. Set the final version in `pyproject.toml` (remove the `+dev` suffix):
   ```toml
   version = "<version>"
   ```

2. Regenerate the lockfile:
   ```bash
   uv lock
   ```

3. Update `CHANGELOG.md`: promote `[Unreleased]` to `[<version>] - <date>`
   and add the corresponding comparison link at the bottom.

4. Check that documentation `Last-Updated` dates are in sync with actual
   commit dates:
   ```bash
   git log -1 --format="%ai" -- docs/design/dd-cdt-engine.md
   git log -1 --format="%ai" -- docs/design/dd-cdt-model.md
   git log -1 --format="%ai" -- docs/design/dd-cdt-modularity.md
   git log -1 --format="%ai" -- docs/design/dd-cdt-simulation.md
   git log -1 --format="%ai" -- docs/getting-started.md
   git log -1 --format="%ai" -- docs/network-axes.md
   ```
   Update any `Last-Updated` fields that are out of date.

5. Verify that the runnable doc scripts are in sync with the documentation
   and execute without errors (also enforced by `CI (release)`):
   ```bash
   uv run python examples/doc/doc_engine.py
   uv run python examples/doc/doc_model.py
   uv run python examples/doc/doc_modularity.py
   uv run python examples/doc/doc_simulation.py
   uv run python examples/doc/doc_getting_started.py
   uv run python examples/doc/doc_network_axes.py
   uv run python examples/doc/doc_overtourism_getting_started.py
   uv run python examples/doc/doc_readme.py
   ```

6. Verify that the full domain examples run end-to-end without errors (also
   enforced by `CI (release)`; output images are written to
   `examples/*/output/`):
   ```bash
   uv run python examples/mobility_bologna/mobility_bologna.py
   uv run python examples/overtourism_molveno/overtourism_molveno.py
   ```

7. Verify that every tracked Python and Markdown file carries an SPDX header
   (also enforced by `CI (release)`):
   ```bash
   # Python files — should print nothing
   git ls-files '*.py' | xargs grep -rL "SPDX-License-Identifier"
   # Markdown files — should print nothing
   git ls-files '*.md' | xargs grep -rL "SPDX-License-Identifier"
   ```
   Add `# SPDX-License-Identifier: Apache-2.0` (Python) or
   `<!-- SPDX-License-Identifier: Apache-2.0 -->` (Markdown) to any file
   that is missing the header.

8. Commit the release preparation. The `Release-PR: true` trailer tells
   `CI (dev)` to skip the `+dev` marker check for this specific commit — see
   [`ci-dev.yml`](.github/workflows/ci-dev.yml):
   ```bash
   git add pyproject.toml uv.lock CHANGELOG.md docs/
   git commit -m "$(cat <<'EOF'
   chore: prepare v<version> release

   Release-PR: true
   EOF
   )"
   git push origin dev
   ```

Open the PR from `dev` to `main`, ending its description with
`Release-PR: true` (see above). The `CI (release)` workflow runs the full
verification suite automatically (all Python versions, doc examples, domain
examples, SPDX headers, dependency audit, build smoke test). Merge once it
is green, using **"Create a merge commit"** (the only method `main`'s
ruleset allows) — this keeps `dev`'s commit history intact and attached to
`main`, so the next release's `dev → main` diff only shows genuinely new
commits.

### Step 3 — Tagging and publishing

Tag and push the release:
```bash
git checkout main && git pull
git tag v<version> && git push origin v<version>
```

Go to the repository's **Releases** page, create (or review) the draft
release for the tag, write the release notes, and click **Publish release**.
This triggers the [`publish.yml`](.github/workflows/publish.yml) workflow,
which builds the sdist + wheel, runs `twine check`, and — once the run is
approved in the `publish` environment — publishes to PyPI via OIDC. No
manual build or upload step is needed. Check that the release notes list
every PR merged since the previous release: the generated list can omit some.

### Step 4 — Post-release: bump `dev` back to development

After the release is published, bring `dev` up to `main`'s tip, which now
also contains the release merge commit:

```bash
git checkout dev && git pull
git merge --ff-only origin/main
```

Do not push `dev` yet: the next commit restores the `+dev` marker, and `dev`
is pushed once, with it on top. Don't merge feature PRs into `dev` between
the release merge and this push: `--ff-only` then fails, and `dev` has to
absorb `main` with a real merge (`git merge origin/main`) instead.

Edit `pyproject.toml` to bump to the next planned version with the `+dev`
marker:
```toml
version = "<next-version>+dev"
```

Then:
```bash
uv lock
```

Add a fresh `[Unreleased]` section at the top of `CHANGELOG.md`:
```markdown
## [Unreleased]
```

Commit and push:
```bash
git add pyproject.toml uv.lock CHANGELOG.md
git commit -m "chore: start v<next-version> development"
git push origin dev
```

### Hotfix and backport releases

Two situations don't fit the normal `dev → main` flow above:

- **Hotfix** — a bug needs fixing in the version `main` currently sits at,
  while `dev` has independently moved on to unfinished next-version work
  that isn't ready to ship. Branch directly off `main`'s current tip.
- **Backport** — a bug needs fixing in an *older*, already-superseded
  release line (`main` has moved past it by one or more versions). Branch
  off the old release tag instead.

Both use a dedicated `hotfix/vX.Y.Z` or `backport/vX.Y.Z` branch as a
short-lived staging branch: individual pieces of work are PR'd and merged
into it (never committed to directly), then it is either merged onward
(hotfix) or tagged and released directly (backport). Any contributor can
work on these branches; merging into `main` and tagging require a
repository admin, as for regular releases.

#### Hotfix procedure

1. `git checkout -b hotfix/v<version> origin/main`, push it:
   `git push -u origin hotfix/v<version>`.
2. For each piece of work (bug fixes, release prep), branch off
   `hotfix/v<version>`, PR into it, merge. `CI (release)` runs
   automatically on these PRs (see below).
3. Once `hotfix/v<version>` contains everything for the release, open a PR
   from it into `main` — this is the actual release PR (version bump,
   changelog, etc. is typically already in place from step 2) and triggers
   `CI (release)` normally, exactly like a `dev → main` PR. End its
   description with `Release-PR: true`, like every PR into `main`.
4. Tag and publish from `main`'s new tip, exactly as in Step 3 above.
5. Forward-port the same fix into `dev` as its own small PR, so the next
   regular release doesn't reintroduce it. Don't touch `dev`'s in-progress
   work otherwise.

#### Backport procedure

1. `git checkout -b backport/v<version> v<old-version>`, push it.
2. For each piece of work, branch off `backport/v<version>`, PR into it,
   merge — same as the hotfix flow.
3. Tag and publish **directly from `backport/v<version>`'s tip**. This
   branch never merges into `main` or `dev` — their code has diverged too
   far for that to be meaningful. On the Releases page, review the draft
   and explicitly set **"Set as the latest release"** to **No** before
   publishing, so the repository's "latest" designation stays on the
   current release.
4. Separately, port the same fix forward into whichever line is actually
   current (typically as a hotfix per above, or folded into normal `dev`
   work).

#### CI on maintenance branches

`CI (release)` (`.github/workflows/ci-release.yml`) triggers on
`push`/`pull_request` against `main`, `hotfix/**`, and `backport/**`, plus
`workflow_dispatch` for manual runs. A brand-new `hotfix/*`/`backport/*`
branch created straight from a historical tag may carry an older snapshot
of the CI workflow that lacks this pattern — add it (and a
`workflow_dispatch: {}` fallback) as part of setting up the branch.

The pattern trigger only fires once a branch's *own* committed copy of the
workflow already includes it, so the very first PR into a brand-new branch
(before that trigger exists there) won't auto-fire. Verify it manually
instead, dispatching against the PR's source branch directly (this works
even if the target branch doesn't have the trigger yet):
```bash
gh workflow run <workflow-file> --ref <branch-name>
```

## Documentation

| Document | Description |
| -------- | ----------- |
| [Getting Started](docs/getting-started.md) | Step-by-step guide: define a model with `@define`/`compute()`, sample with `DistributionEnsemble`, evaluate with `Evaluation`. |
| [Modelling a Network](docs/network-axes.md) | Tutorial on defining axes: custom node and edge axis types declared by a network object, shape classes, structure and state, `take` and `group_sum`, functions with axis signatures, what-if scenarios, origin–destination matrices, results by label. |
| [dd-cdt-engine.md](docs/design/dd-cdt-engine.md) | DSL compiler engine — graph nodes, topological sorting, NumPy executor. |
| [dd-cdt-model.md](docs/design/dd-cdt-model.md) | Model layer reference — index types, `@define`/`compute()`, `Model`, `Evaluation`, `EvaluationResult`, and the domain modeling pattern. |
| [dd-cdt-modularity.md](docs/design/dd-cdt-modularity.md) | Model modularity concept guide — `@define`/`compute()`, `ModelVariant`, decomposition patterns, and Bologna worked example. |
| [dd-cdt-simulation.md](docs/design/dd-cdt-simulation.md) | Simulation guide — `Scenario`, `CrossProductEnsemble`, `EvaluationHandle`, incremental evaluation, `ModelEvaluator`. |
| [repository-setup.md](docs/repository-setup.md) | Repository configuration for admins — branch rulesets and bypass, CI workflows, PyPI publishing, Codecov, Dependabot. |

## License

```
SPDX-License-Identifier: Apache-2.0
```
