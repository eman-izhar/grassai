# Fresh grass donor textures

Real lawn photos used by Full Lawn's fresh-grass engine. They are laid over
the user's lawn (tiled, perspective-scaled, re-lit from the photo's own
sun/shade) so the result is NEW grass, not a colour shift of old grass.

Sources (Pexels License — free to use, no attribution required):
- lush: Pexels photo 36346063 — dense lush green grass close-up
- fine: Pexels photo 11255754 — light, even fine lawn
- mowed: Pexels photo 16984197 — freshly mowed short-cut lawn

Files are square 640px JPEGs, base64-split into <=100KB chunks because the
GitHub push path caps single files around ~128KB. The engine joins the
chunks in memory at first use; nothing is written to disk.
