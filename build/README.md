# Windows x64 build

The application entry point is OpenFilmDarkroom.py. The portable executable launches a private CPython 3.12.10 runtime in isolated mode. It sets no system-wide PATH or registry entries. The normal user guide is Readme.txt.

1. On a Windows x64 build host with Python 3.12 and pip, install the build tool with `python -m pip install ziglang==0.13.0`.
2. Extract the eight model assets from the 1.0 models ZIP into a folder named models. See models.json for SHA-256 digests. These are runtime assets. They are not tracked in the main source tree.
3. Run `python build/windows.py` from the repository root with fresh work and dist directories. This stages official CPython MSIs, verified binary wheels and a GUI launcher with the Darkroom icon. The build checks model hashes before assembly.
4. Run `dist\\OpenFilm-Darkroom\\runtime\\python.exe -I -B tests\\smoke.py dist\\OpenFilm-Darkroom`. Launch the executable interactively to review the UI. Distribute the complete folder as a ZIP.

The Python and model manifests and win64.lock pin the inputs. To use updated dependencies, check their licenses, refresh hashes and rerun tests. The launcher is unsigned.
