OpenFilm Darkroom 1.1  |  Windows x64
Copyright (c) 2026 Mike Ogrinz
www.ogrinz.com / https://youtube.com/@ogrinz_labs

Extract the entire portable ZIP and double-click OpenFilmDarkroom.exe.
Keep runtime and model files in place. Python is included. Windows may
require the Microsoft Visual C++ x64 Redistributable. Get it from
https://aka.ms/vs/17/release/vc_redist.x64.exe if native modules fail.
For startup diagnostics, open a terminal in this folder and run
.\runtime\python.exe -I -B OpenFilmDarkroom.py

For the source distribution only, install Python 3.12, extract the
model files beside the script, then run Start-Darkroom.cmd.

Keyboard review
Click one row. Use the up/down arrows to navigate, L for 90 degrees left,
R for 90 degrees right and F to flip horizontally. Caps Lock and Num Lock
can stay on. Editing shortcuts are inactive while typing in text fields.

Review controls
Next to Review shows the number of yellow review flags and red errors.
It cycles through both and is disabled at zero. Select a single yellow
row and click Mark as Reviewed to accept its current orientation. The
Review column changes to Reviewed without changing the photo, its edits
or its rotation score. Red errors cannot be dismissed with this button.

During main-window processing, a green indicator moves between Photo
preview and Enhance photo. It disappears when the job ends. The bottom
status line still reports progress. The preview keeps its size.

Orientation and undo
Auto-rotate uses the current selection. With no rows selected it checks
the entire table. When starting without a table it loads all matches.
The button indicates the scope before you start. Ctrl-click to toggle a
selection. Loading a list shows the first preview without selecting a row.
Cancel keeps completed rotations and leaves the remaining photos in place.
Choosing a folder automatically loads matches. Click Load matches after
changing the name pattern or file types.

Select a single photo in the main window and press Ctrl-Z to undo an
enhancement or Ctrl-Y to redo it. These shortcuts also work in Enhance.
The history is independent for each photo and lasts for this review.
Each slider change is a step. Changing an existing adjustment leaves the
count unchanged. Pasting or removing a group of adjustments is one step
per photo. Undo preserves the current rotation and flip. Large images
and AI effects can take a few seconds to render again.

The teal Apply button sits between Save Copy and Discard All Changes.
Apply keeps edits for this review. Select and export photos to keep them on disk.

Photo navigation
Double-click a photo row to open Enhance. Previous and Next automatically
apply your changes to the current photo in this review before moving on.
The title shows the photo number and total. Navigation stops at the ends
of the list. If a file fails to open you stay on the current photo.
Apply still returns to the main window. Select and export photos before quitting
to keep your work. The source photos remain unchanged.

The editor remembers the selected tool. Your settings, crops and repairs
stay with each photo. If Convert to B&W is already selected on arrival,
the slider shows that photo's actual strength (zero on an untouched
photo). Selecting Convert to B&W manually for the first time on a new
photo starts at 100%. Drag the slider and release to update the image.

The slider positions now match the rendered adjustments after processing,
undo and redo. Main-window progress appears only during a batch job.
The status line stays visible.

Cropping and monochrome
Crop opens a side-by-side view. Drag any edge or corner on Original,
or drag inside the frame to reposition it. Release to see the new
Enhanced preview. Right-click or press Escape to cancel a drag. Zoom
in for finer control. Full frame clears the crop. Switching tools
restores your comparison mode. Reopen Crop to expand a selection even
after Apply. Save Copy and Export selected write the cropped pixels at
native resolution. The session keeps the full frame for editing.

Convert to B&W starts at 100%. Adjust Strength and release to preview
partial desaturation. Zero restores the color at that step. Switching
tools hides the control and keeps the adjustment. This is a weighted
grayscale conversion. Adjustments run before the final crop.

On the main screen, copy adjustments from a single adjusted photo.
Paste requires a selection and copied adjustments. Remove Adjustments
clears whole-photo settings on the selected rows. Neither operation
changes crops, local repairs, rotations or flips. The clipboard remains
available. Multiple selections ask for confirmation before removal.

About opens on Credits. Licenses has a selector for the application and
included models. The original license files remain in the folder.

Review and enhance
Load positive JPEG or TIFF scans. Select one row and click Enhance photo.
Choose Side by side or Slider. Drag the divider to reveal more of either
image. Hold Space for the original. Scroll to zoom and right-drag to pan.
100% fits the whole photo. A repair starts on Original. In Slider mode,
move the divider past the repair first. Right-click or press Escape while
drawing to cancel the rectangle. Release and start a fresh selection.

Choose a tool and click Whole photo for global effects. For White Balance
click a neutral patch on Original. It samples the current result at those
coordinates. Restore Faded Colors stretches each channel and increases
saturation. Shadows, Highlights and Local contrast accept negative and
positive settings. Move a slider and release to update. Zero removes it.
Ctrl-Z undoes an edit and Ctrl-Y redoes it. Discard all changes clears
the photo's enhancements. Apply commits that decision to the review.
Closing the editor with pending edits asks whether to discard them.

Apply keeps a full-resolution result for this review and returns to the
table. Save Copy writes a separate full-resolution PNG without committing
the edit to the review. Use Apply as well to retain it in the table.
Choose Copy Adjustments, select target rows with Ctrl or Shift and click
Paste Adjustments or press Ctrl-V. This replaces their global adjustments.
It keeps each target's orientation and local repairs. Each AI effect runs
on the target photo. White balance transfers the color gains. Local repairs
are processed before whole-photo adjustments. Check the results.
Export selected shows the selected count. Select rows with Ctrl or Shift,
or press Ctrl+A in the table to select all. With no selection, export
is disabled. Enhanced photos get a .png suffix
after the original filename. They are 8-bit RGB, including 16-bit TIFF
inputs. Metadata and color profiles may be lost. Originals stay untouched.
Rotation-only exports retain the options described below.

Session storage
Apply uses temporary disk space, about 44 MiB per enhanced 4800 x 3200
photo plus local patches. Export before leaving or loading another set.
Closing normally removes temporary files. Only preferences, including
the most recent folders, formats, pattern, window sizes and comparison
mode, persist in the OpenFilm folder under Local AppData.

Tools
Scratch Repair and Dust & Spots detect defects using nearby context and
repair within the selected rectangle. Reconstruction replaces the entire
box with a prediction. Try a small damaged area first, up to 512 pixels
on each side. The network sees a 192 x 192 view with surrounding context.
It can invent features. Check edges and fine detail before saving.

Auto Enhance predicts a color transform for this photo with the
Image-Adaptive-3DLUT model by Hui Zeng and collaborators. Darkroom uses
a converted ONNX classifier and three NumPy lookup tables with Pillow
interpolation. Apache 2.0. See AutoEnhance-LICENSE.txt.
https://github.com/HuiZeng/Image-Adaptive-3DLUT

Color tools
Select Colorize B&W or Enrich Color, then click Whole photo.
Colorize B&W uses predicted colors. These are guesses, not historical
evidence. Enrich Color uses the same predictions to increase the intensity
of muted existing colors, without intentionally changing their hue.
AI predicts color on a 512 x 512 input. Original full-resolution Lab
lightness is retained before conversion to display RGB. Out-of-gamut
values may clip. Photos stay local.
DDColor Tiny, Kang et al. ICCV 2023, Apache 2.0. See DDColor-LICENSE.txt.
https://github.com/piddnad/DDColor
Unmodified ONNX export by ipsilondev
https://huggingface.co/ipsilondev/ddcolor-onnx
SHA256 324c626acebe624c3f10fcdf1ca85f3c1ba9e896f1457b2ad5072237e34b5c87

Noise & blur uses Microsoft's quality model. For fine detail try a roughly
300 x 300 pixel box first. You can also use Whole photo.
AI inference is limited to approximately 96,000 pixels, at most 384 on
the long edge. The app applies luminance corrections back to the full-size
image with additional noise filtering and detail preservation. A large
area may show less fine detail improvement. Box edges are feathered.


Microsoft Bringing Old Photos Back to Life v1.0
Scratch detection U-Net and quality restoration (VAE_A_quality encoder,
mapping_quality, VAE_B_quality decoder) converted to ONNX with half-precision
weight storage. Reconstruction uses the quality encoder, mapping_scratch and VAE_B_scratch decoder converted to ONNX.
Source https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life
See Microsoft-LICENSE.txt.

Reduce grain uses a local pretrained Real-ESRGAN model to estimate noise
from 16 small regions when applied. OpenCV applies edge-aware
smoothing over the whole frame. No training or uploads. Very small inputs
under 20 pixels on either side use a fixed fallback. Try 40 to 60 percent
first. High strengths can smooth real texture. Enhance detail and local
contrast use traditional luminance filters and can amplify noise.
Real-ESRGAN general x4v3 by Xintao Wang and contributors, converted to
ONNX with residual output. See Real-ESRGAN-LICENSE.txt and
https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0

Orientation review
Before choosing a folder, set the pattern without the extension and select
JPG, TIFF or both. The pattern is case-insensitive. Only the chosen folder
is searched. * matches any sequence and ? matches one character.
Example: Roll05_??? matches Roll05_001.jpg and Roll05_042.TIFF.
Use * for everything. JPG includes JPEG and TIFF includes TIF.

Load matches and Flip all matches start a fresh review.
  Load matches        Review and edit by hand.
  Auto-rotate         Score 0, 90, 180 and 270 degrees on a reduced preview.
                      Select the text option BEFORE starting to compare OCR
                      both ways after rotation. This is slower.
  Flip all matches    Mirror each matching photo left to right, regardless
                      of text. This works well for a backwards film strip.

The preview shows the pending result. Hold for original to compare.
Use the left and right rotation buttons and Flip horizontal to adjust.
Reset rotation/flip keeps enhancements. Use Next to Review to cycle through warnings.
Rotation scores are model outputs, not accuracy guarantees. Below 80%,
the app keeps the original unless strong text evidence suggests an edit.
The text check uses Latin words and tries both ends of the likely vertical axis for uncertain rotations. Proposed
flips ARE staged. Reset or flip again to reverse a false suggestion.
A reflection, a shirt or lettering seen through glass can be misleading.
Review errors too. A failed analysis can leave a file unchanged.
Export to keep edits. Cancel stops after the current operation.

Export selected writes only selected rows to a unique Darkroom-* folder
under the selected destination. Check review.csv for edits and failures. Canceling
Auto-rotate keeps the whole list available for export. Canceled exports retain finished
files. Allow disk space for a full copy, including uncompressed TIFFs.

Unchanged files are byte copies. Rotation-only JPEGs default to an EXIF tag change
that preserves the compressed image. Viewers must honor EXIF, including
mirror values. Uncheck the lossless option to physically transform the
pixels and re-encode once at quality 98. This can increase size and is lossy.
Orientation-only TIFF edits physically transform single-page unsigned 8/16-bit RGB or
grayscale pixels without reducing precision. Edited files can lose metadata
such as thumbnails, custom tags or annotations. Keep your original scans.

The included orientation-int8.onnx is the unmodified quantized model from
https://huggingface.co/tinylens/image-orientation-small (Apache 2.0, see
MODEL-LICENSE.txt). Backbone DINOv2 via timm. The script verifies SHA-256
and downloads the model from that repository if missing or damaged.
OCR uses RapidOCR and its packaged models. Dependencies retain their licenses.

Darkroom application code is MIT licensed. See LICENSE.txt. Third-party models and dependencies retain their respective licenses.
