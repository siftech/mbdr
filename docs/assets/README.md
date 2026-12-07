# mbdr's logo

| File | What it's for |
|---|---|
| `mbdr-logo-light.svg`, `mbdr-logo-dark.svg` | The logo, for light and dark backgrounds. The masters: edit these. |
| `mbdr-logo-light.png`, `mbdr-logo-dark.png` | The README's header, rendered from the SVGs at 1280 px wide. PNG because PyPI proxies README images, which works reliably for PNGs. |
| `mbdr-mark.svg`, `mbdr-mark.png` | The square mark, for avatars and favicons (the PNG is 512 px). |
| `mbdr-social-preview.png` | GitHub's social preview card, 1280×640. Not used from here: upload it under the repository's Settings → General → Social preview. |

The design follows SIFT's logo and colors. A band, rounded at its wide
end, narrows to a point, the way text narrows into a single vector: magenta
(`#a337af`) darkening to plum (`#47174b`; `#7a3f7d` on dark, so the tip
still shows). The dots along it (`#ec68f8`), shrinking toward the tip, are
the chunks; the teal dot past the tip (`#46a0a0`, or `#84c8da` on dark) is
the embedding. "mbdr" is Montserrat Bold, converted to outlines, so the SVGs
need no font; the social card's text is Inter. Both fonts are under the SIL
Open Font License.

After editing an SVG, render its PNG again at the same size (any SVG
renderer will do), and check both on white and on GitHub's dark background
(`#0d1117`).
