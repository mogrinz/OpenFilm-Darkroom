# <img src="Darkroom.webp" width="54" alt=""> OpenFilm Darkroom

![OpenFilm Darkroom showing a lioness in the photo preview and a list of scans for review](docs/openfilm-darkroom.webp)

Review a roll of film, straighten scans and restore individual photos on Windows. Darkroom works with positive JPEG and TIFF images from any scanner. It runs locally and leaves your originals in place.

[Windows downloads](https://github.com/mogrinz/OpenFilm-Darkroom/releases) · [User guide](Readme.txt) · [Ogrinz Labs](https://www.youtube.com/@ogrinz_labs)

## Run on Windows

1. Download **OpenFilm-Darkroom-1.0-Windows-x64.zip** from Releases. Choose the Windows asset, not GitHub's automatic source archive.
2. Extract the **entire folder** to a writable location. Keep the runtime, models and program together.
3. Open **OpenFilmDarkroom.exe**. The portable build includes Python. It is unsigned. Some PCs need Microsoft's [Visual C++ x64 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) for native image processing libraries.

## Review a roll

> **Windows 1.0 ZIP users**  The folder and export changes below are in the source on main. To use them with the existing ZIP, close Darkroom and replace [OpenFilmDarkroom.py](https://raw.githubusercontent.com/mogrinz/OpenFilm-Darkroom/main/OpenFilmDarkroom.py) beside OpenFilmDarkroom.exe.

Choosing a folder automatically loads files matching the current name pattern and JPG/TIFF filters. After changing the filters, click **Load matches**. Use `*` for all filenames or enter a pattern such as `Roll07_??` without an extension. Click a row and move with the arrow keys. Use **L** or **R** to turn the photo 90° and **F** to flip it horizontally.

**Auto-rotate** checks selected rows, or all photos if nothing is selected. Optional text recognition helps spot mirrored images. **Next to Review** cycles through uncertain results and errors. **Mark as Reviewed** accepts a highlighted suggestion. Check the preview before exporting.

## Restore a photo

Double-click a row. Compare the original and enhanced versions side by side or drag the divider in Slider mode. Scroll to zoom, right-drag to pan, and hold Space to see the original.

- Drag crop edges independently or draw a box around a scratch or spot on Original. Right-click during a drag to cancel.
- Adjust grain, detail, contrast, shadows and highlights. Try Enrich Color on faded scans or Colorize B&W on monochrome images. Colorization and reconstruction can invent details.
- **Ctrl-Z** and **Ctrl-Y** undo and redo edits per photo. Copy and paste whole-photo adjustments across selected frames. Crops and local repairs stay with the original frame.
- **Apply**, **Previous** and **Next** retain edits in the current review. **Save Copy** writes one PNG. **Export selected** shows the selection count and saves only those photos to a new folder with a CSV report. Ctrl-click or Shift-click to select multiple rows, or press Ctrl+A in the table to select all. Export is disabled when nothing is selected.

**Export before closing or starting another review.** Session edits are temporary. Enhanced copies are full-resolution 8-bit RGB PNGs, subject to your crop. Keep 16-bit TIFF masters and originals with important metadata. Convert raw negatives to positive images before editing.

## Run from source

On Windows x64, install Python 3.12 with Tk. Copy the model files (`*.onnx` and `basis.npy`) from the Windows release next to `OpenFilmDarkroom.py`. The separate models ZIP contains the same files. Run `Start-Darkroom.cmd` to create a private environment and install packages. First setup requires internet access. See [build instructions](build/README.md) for version pins and verification.

## License and credits

Copyright © 2026 Michael Ogrinz. Darkroom application code is distributed under the [MIT License](LICENSE.txt). Models and libraries retain their own licenses. See [third-party notices](THIRD_PARTY.md) and the application's About dialog.

[Mike Ogrinz](https://www.ogrinz.com)
