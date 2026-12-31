# Working on G1 Code as Policy

Keep the runtime installable from the source distribution alone. Use the pinned public asset downloader and install dependencies in a virtual environment. Keep robot files, experiment records and generated video outside the source branch.

Exercise the installed package with `python -I -m unittest discover -s tests` and `python -I -m g1nav --benchmark --seed 42 --json`. Preserve physics, noise, contact limits, goal conditions and time budgets when modifying a controller. Report failures with their scene and seed. Keep demo results separate from historical benchmark scores.

The website uses the independent gh-pages branch. Review public files, asset notices and links before publishing. Never upload credentials or local experiment files.
