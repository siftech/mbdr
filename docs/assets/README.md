# mbdr's logo

| File | What it's for |
|---|---|
| `mbdr-logo-light.svg`, `mbdr-logo-dark.svg` | The logo, for light and dark backgrounds. The masters: edit these. |
| `mbdr-logo-light.png`, `mbdr-logo-dark.png` | The README's header, rendered from the SVGs at 1280 px wide. PNG because PyPI proxies README images, which works reliably for PNGs. |
| `mbdr-mark.svg`, `mbdr-mark.png` | The square mark, for avatars and favicons (the PNG is 512 px). |
| `mbdr-social-preview.png` | GitHub's social preview card, 1280×640. Not used from here: upload it under the repository's Settings → General → Social preview. |

The design is in the style of its siblings (remmi, sifti, psymon): a
picture of what the tool does beside a plain word. A paragraph of rounded
chunks in four purples (`#5e1065`, `#a000aa`, `#c864d7`, `#e3b1ec`), set
flush right against a bar (the model), then a grid of teal cells shading
dark to light (`#1f5e5f`, `#3a8b8b`, `#6db8b8`, `#a9d8d8`): text in,
through the model, a vector out. The bar and "mbdr" are SIFT dark
(`#123436`). On dark, every color shifts lighter (purples `#a000aa` to
`#f1cbf5`, teals `#3f8f90` to `#c6e9e9`) and the bar and word are white.
"mbdr" is Montserrat SemiBold, converted to outlines, so the SVGs need no
font; the social card's text is Inter. Both fonts are under the SIL Open
Font License.

After editing an SVG, render its PNG again at the same size (any SVG
renderer will do), and check both on white and on GitHub's dark background
(`#0d1117`).
