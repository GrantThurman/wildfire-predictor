# wildfire-predictor

Predicting daily wildfire occurrence in the Colorado Front Range (38.30–41.21°N, 104.42–105.99°W) from 1992 to 2020. The area of interest is divided into a grid of roughly 4 km cells, and each model outputs the probability that a fire starts in each cell on a given day.

The project compares two approaches on the same data:
- **3D CNN:** learns directly from 7-day windows of gridded weather, terrain, recent fire, and calendar data.
- **XGBoost:** uses engineered features built from the same 7-day windows.

Fires happen on only about 0.26% of cell-days, so the models are scored with ROC-AUC and PR-AUC instead of accuracy.

## Files

The notebooks were run in this order:

1. **config.py** – This file contains shared constants imported by every notebook: the region's latitude and longitude limits, date range, data paths, train/val/test split points, the 7-day window length, and the variable names.
2. **data.ipynb** – This file cleans and combines the raw data. I filter the wildfire records to the region, load the gridMET weather grids, resample the USGS elevation tiles to the weather grid and compute steepness, then match each fire to a grid cell and day. I save these processed files at the end: `fires.csv`, `features.nc` (weather + terrain on one grid), and `labels.nc` (fire / no fire per cell per day).
3. **cnn.ipynb** – This file contains the code to build and train the 3D convolutional neural network on 7-day windows of the whole grid, with early stopping on validation PR-AUC. I save the best model (`best_fire_cnn.pt`) and its test predictions so that I can compare it later with the other model.
4. **xgboost.ipynb** – This file contains the code to turn the processed data into a table of engineered features (7-day mean, max, min, and change of each weather variable, terrain, recent fires in the cell and its neighbors, weekend/holiday) and tune an XGBoost model with a randomized search. I also include SHAP feature importance, then save the best model (`best_fire_xgb.json`) and its test predictions for the comparison.
5. **compare.ipynb** – This file loads both models' test predictions and compares them: ROC-AUC, PR-AUC, ROC and precision-recall curves, and a risk map for the day with the most fires.

Validation results are found in each model's notebook, while the test results are found in the comparison notebook. 

The data files (`data/`, `preds/`, saved models) are too large for GitHub and are not included. I downloaded the raw data from the sources below.

### Data Sources

https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7

https://apps.nationalmap.gov/downloader/

https://www.climatologylab.org/gridmet.html

### Resources Used

xarray: https://docs.xarray.dev/en/stable/  
I used this package to load the gridMET NetCDF files (3D data files), combine weather and terrain into one gridded dataset (`features.nc`, `labels.nc`), and build rolling 7-day features.

geopandas: https://geopandas.org/en/stable/docs.html  
I used this package to load the FPA-FOD wildfire records from the GeoPackage file and filter them to the area of interest.

rioxarray: https://corteva.github.io/rioxarray/stable/  
I used this package to read the USGS elevation GeoTIFF tiles, merge them, and resample them onto the gridMET grid.

rasterio: https://rasterio.readthedocs.io/en/stable/  
I used this package to use averaging when fitting the elevation data to the coarser weather grid.
