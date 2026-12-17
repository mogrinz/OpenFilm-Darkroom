# Third-party notices

The MIT license in LICENSE.txt covers OpenFilm Darkroom application code.
Third-party software, models and artwork remain subject to their own terms.
The distributed package includes the following notices.

| Component | Use and changes | Notice |
| --- | --- | --- |
| [TinyLens image-orientation-small](https://huggingface.co/tinylens/image-orientation-small) | Unmodified quantized ONNX. DINOv2 backbone via timm. | MODEL-LICENSE.txt |
| [Bringing Old Photos Back to Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) by Microsoft | Converted pretrained scratch detection, restoration and reconstruction networks to ONNX, including reduced-precision weight storage. | Microsoft-LICENSE.txt |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and contributors | Converted general x4v3 to an ONNX residual estimator for grain sampling. | Real-ESRGAN-LICENSE.txt |
| [DDColor](https://github.com/piddnad/DDColor) by Kang et al. | Unmodified [ipsilondev ONNX export](https://huggingface.co/ipsilondev/ddcolor-onnx) of DDColor Tiny. | DDColor-LICENSE.txt |
| [Image-Adaptive-3DLUT](https://github.com/HuiZeng/Image-Adaptive-3DLUT) by Hui Zeng and contributors | Converted classifier to ONNX and three lookup tables to NumPy for CPU interpolation. | AutoEnhance-LICENSE.txt |

The Windows distribution includes CPython and Tcl/Tk. See runtime/LICENSE.txt and the Tcl/Tk directories under runtime/tcl. Installed packages retain their metadata and licenses in runtime/Lib/site-packages, including the RapidOCR model attribution notice, ONNX Runtime third-party notices, OpenCV, NumPy, Pillow, tifffile and imagecodecs. See build/win64.lock in the source for the exact package versions and hashes.
