# wildfire-predictor

Predicting daily wildfire occurrence in Colorado's Front Range foothills (1992–2020), comparing classical ML (logistic regression, random forest, LightGBM) with a 3D CNN on gridded weather, fuel, and terrain data.

## Setup

```bash
pip install -r requirements.txt
```

Download these by hand into `data/raw/` (ignored by git):

| Data | Put it in | Source |
|---|---|---|
| FPA-FOD wildfire records (GeoPackage, unzipped) | `data/raw/fpa_fod/` | USDA Forest Service, [RDS-2013-0009.7](https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7) |
| USGS 3DEP 1 arc-second DEM tiles n39–n42 × w105–w106 | `data/raw/dem/` | [The National Map](https://apps.nationalmap.gov/downloader/) |

gridMET weather is downloaded automatically by `data.ipynb`.

## Run order

1. `data.ipynb`: download weather, put fires and terrain on the gridMET grid, sanity-check
2. `features.ipynb` *(coming)*
3. `classical.ipynb` *(coming)*
4. `cnn.ipynb` *(coming)*
5. `evaluate.ipynb` *(coming)*

Shared settings (region, years, variables, paths) are in `utils.py`.

### Data Sources

https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7

https://apps.nationalmap.gov/downloader/

https://www.climatologylab.org/gridmet.html
