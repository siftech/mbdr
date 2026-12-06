# mbdr's logo

| File | What it's for |
|---|---|
| `mbdr-logo-light.svg`, `mbdr-logo-dark.svg` | The logo, for light and dark backgrounds. The masters: edit these. |
| `mbdr-logo-light.png`, `mbdr-logo-dark.png` | The README's header, rendered from the SVGs at 1280 px wide. PNG because PyPI proxies README images, which works reliably for PNGs. |
| `mbdr-mark.svg`, `mbdr-mark.png` | The square mark, for avatars and favicons (the PNG is 512 px). |
| `mbdr-social-preview.png` | GitHub's social preview card, 1280×640. Not used from here: upload it under the repository's Settings → General → Social preview. |

The design: SIFT's brand colors and the geometry of its logo. A magenta
band (`#b12bb5`) narrows to a point, the way text narrows into a single
vector; the arcs (`#e402e5`) are chunk boundaries, clipped to the band so
none crosses its edge; the teal point (`#46a0a0`, or `#84c8da` on dark) is
the embedding. The letters are Inter Display ExtraBold Italic, converted to
outlines, so the SVGs need no font. Inter is under the SIL Open Font
License.

After editing an SVG, render its PNG again at the same size (any SVG
renderer will do), and check both on white and on GitHub's dark background
(`#0d1117`).
