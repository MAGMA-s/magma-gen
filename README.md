# magma-gen
This repository provides code for using MAGMA-GEN, a data generation pipeline for language-guided robotics without human data. 

Its version correspond to the paper MAGMA-GEN (june version).

**COMPLETE DOCUMENTATION:** [here](https://magma-rob.github.io/docs/use-magma-gen/overview)

---

To use MAGMA-GEN, you will need to have magma-core, magma-scenarios, a magma-planner service and a magma-agent service. For services, we provide some default implementation that can be used as it is.

Installation, links and recommendation are provided here: [core installation](https://magma-rob.github.io/docs/installation)

## Install from GitHub

Install the latest code from `main`:

```bash
pip install "git+https://github.com/MAGMA-rob/magma-core.git@main"
pip install -e ../magma-scenarios-dev
pip install "git+https://github.com/MAGMA-rob/magma-gen.git@main"
```

Install a pinned release tag:

```bash
pip install "git+https://github.com/MAGMA-rob/magma-core.git@v0.1.0"
pip install -e ../magma-scenarios-dev
pip install "git+https://github.com/MAGMA-rob/magma-gen.git@v0.1.0"
```

`magma-scenarios` is expected to be installed from source, usually in editable mode, so
local scenario changes are immediately visible to MAGMA-GEN.

---

If you spot any documentation errors, problem in the code. Please contact me at `l.bernat@sileane.com`
