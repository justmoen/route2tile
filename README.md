# route2tile
Take usr or gpx export from chartplotter/app and convert to mbtiles or raster images

Currently support input of usr or gpx file.

Usr file will prompt a selection of routes contained in the usr file.
Output runs automatically through Insight Map Creator application.

Configuration is currently basic.  Modify the py file if you need to change paths.

Dependencies:
GPSBabel (for parsing usr file)
Insight Map Creator Wineskin app at `~/Applications/Wineskin/Insight Map Creator.app`

## Python setup

Create and activate the repository virtual environment, then install its Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the scripts with the virtual environment interpreter:

```bash
python vulcan7r_route_atlas.py ~/Downloads/WaypointsRoutesTracks.usr
```

Use `--max-zoom N` to choose the highest Web Mercator zoom used for imagery. It
defaults to 18. For example, `--max-zoom 17` uses Zoom 17 imagery for all five
IMC resolutions.
Use `--open-water-buffer-nm N` and `--coastal-buffer-nm N` to set the corridor
widths in nautical miles. They default to 0.5 nm in open water and 1.5 nm near
coast. For example, `--open-water-buffer-nm 1 --coastal-buffer-nm 2` widens both
corridors.
By default, the script builds only the MBTiles output. Add `--process-at5` to also
launch the five IMC resolution builds and consolidate their AT5 files.

At the configured maximum Web Zoom, the script fetches each candidate land or reef
tile from all configured satellite sources concurrently. It keeps the highest-scoring image for
each tile, so the result can mix Esri, Google, and Bing imagery along the route.
Uniform deep-water tiles are skipped. Winning tiles are cached separately for reuse
on later runs.
Progress includes an estimated time remaining based on the rolling average of the most
recent uncached tile downloads.
The Insight Map Creator Atlas Description is set to `M=<route name>_<unique hash>`,
where `<route name>` is the selected route or track name and the hash prevents reuse of
the same description for another route or input file.
When `0. Process ALL routes/tracks` is selected, each route is built as a separate
atlas. Its corridor, GeoTIFF output folder, and `M=<route name>_<unique hash>` Atlas
Description are handled independently.

The maximum-zoom GeoTIFF set feeds the MBTiles export, which builds overviews down
to Web Zoom 14 (or the configured maximum if it is lower). MBTiles are targeted to
`~/Downloads`. With `--process-at5`, the same GeoTIFF set feeds five separate
Insight Map Creator instances using IMC resolutions 8, 4, 2, 1, and 0.5. The shared
input is copied to a separate Wineskin folder for each instance.
In AT5 mode, the script starts each build before launching the next instance, so
the builds run concurrently. Each run uses its own zoom/resolution output folder
and atlas description. For each minimum and maximum field, the macro selects 0.5 with the
original `0` keystroke, then presses Up 0, 1, 2, 3, or 4 times for target
resolutions 0.5, 1, 2, 4, or 8.
After all five outputs become bound, the script waits 10 seconds, closes the IMC
windows with File → Exit, then sends Tab and Space to discard each save prompt before consolidating
the AT5 files. The consolidated folder is named after the route and hash, without
the leading `M=` prefix used in the IMC Atlas Description.

If `python` or `python3` resolves outside `.venv`, verify the environment with:

```bash
which python
python -c "import cv2, gpxpy, mercantile, numpy, pyproj, rasterio, requests, shapely; print('Dependencies OK')"
```
