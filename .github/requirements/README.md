# Exact versions for GitHub's workflows

`tests.txt`, `py3.11/tests.txt` and `build.txt` pin every package the tests and the release build install, with checksums, so a
changed or tampered package can't slip in. That includes the build tools (`setuptools`, `wheel`): the workflows
build without isolation, so nothing is downloaded outside these files. Dependabot updates them weekly.

They are made from the `.in` file of the same name with pip-tools, each on the oldest Python that uses it:
`tests.txt` and `build.txt` on Python 3.12 (they serve 3.12 to 3.15), `py3.11/tests.txt` on Python 3.11. Python
3.11 has a lock of its own because numpy 2.5, the first numpy with wheels for 3.15, no longer installs on 3.11,
and other packages will drop 3.11 too. It is in a folder of its own because Dependabot solves every lock in a
folder on one Python: when both locks were here, it solved the 3.11 lock on a newer Python and pinned numpy
2.5 in it (#126). Each folder has its own entry in `.github/dependabot.yml`, and a test keeps each folder's
locks to one Python. Its `tests.in` includes `../tests.in`, so both locks have the same packages. Delete
`py3.11/` and its Dependabot entry when 3.11 is dropped (it reaches end of life in October 2027). To
remake them by hand, from this folder:

    pip install "pip-tools==7.5.3"                                       # on Python 3.12
    pip-compile --generate-hashes --allow-unsafe --strip-extras tests.in
    pip-compile --generate-hashes --allow-unsafe --strip-extras build.in
    (cd py3.11 && pip-compile --generate-hashes --allow-unsafe --strip-extras tests.in)   # on Python 3.11

Every package needs a wheel for each Python that installs it: the jobs never build one from source.

If you add a dependency to `pyproject.toml`, add it to `tests.in` too.
