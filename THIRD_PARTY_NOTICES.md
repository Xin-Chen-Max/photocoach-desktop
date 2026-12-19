# Third-party notices

The [MIT license](LICENSE) covers PhotoCoach source. Dependencies retain their own licenses. Source installations obtain them separately; the Win64 release ZIP includes their runtime binaries and license texts under licenses/.

| Dependency | Purpose | License reference |
| --- | --- | --- |
| NumPy | Image arrays and processing | [NumPy license](https://numpy.org/doc/stable/license.html) |
| rawpy | Python RAW decoding interface | [rawpy license](https://github.com/letmaik/rawpy/blob/main/LICENSE) |
| LibRaw | Native RAW decoding used by rawpy | [LibRaw licensing](https://www.libraw.org/about#licensing) |
| PySide6 / Qt | Desktop interface | [Qt for Python licenses](https://doc.qt.io/qtforpython-6/licenses.html) |
| Pillow | Image conversion, JPEG, and ICC profiles | [Pillow license](https://pillow.readthedocs.io/en/stable/about.html#license) |
| tifffile | TIFF output | [tifffile license](https://github.com/cgohlke/tifffile/blob/master/LICENSE) |
| pytest | Test runner | [pytest license](https://docs.pytest.org/en/stable/license.html) |

The portable ZIP includes Python, PySide6/Qt and shiboken6, rawpy/LibRaw, NumPy, Pillow and tifffile. Qt/shiboken libraries remain separate DLLs so compatible modified versions can replace them. The bundle includes component copyright/license texts and source links in THIRD_PARTY_NOTICES.txt. Installing from source does not change dependency licenses.

## Demonstration screenshots

The editor showcase screenshots (`docs/images/editor.png` and `docs/images/editor-empty.png`) are captured directly from the live PhotoCoach Qt interface rendered offscreen. `editor.png` displays the processed twilight cityscape preview from `docs/images/showcase/twilight-cityscape-before-after.jpg` as a UI fixture alongside offline Coach text. `editor-empty.png` displays the empty-state Open / drag-and-drop workspace with no external photograph.
