# Moonlight–Dixie reburn: how was past burn severity related to reburn severity?

**Astrid Sanna** · astridsannawork@gmail.com

An open Python workflow that explains burn severity with a random forest and SHAP, applied to a reburn in the northern Sierra Nevada, California: the Dixie Fire (2021) burning through the Moonlight Fire (2007).

## Why this project

In my research ([Sanna et al. 2025](https://doi.org/10.1186/s42408-025-00387-y)), I used random forests and SHAP to model burn severity and investigate how fuel treatments and fire suppression influenced it. That work was in R; this project translates most of those methods to Python and makes them available to anyone, applied to a different question: **how was Moonlight (2007) burn severity related to Dixie (2021) burn severity?** A past fire can act like a fuel treatment, so the question is close to the one in my paper, seen from a different angle.

Through that research I came to appreciate how much SHAP adds: it explains *why* a model predicts what it does, not just how well it performs. I wanted to make that kind of quantitative explanation accessible to anyone interested in it.

The project is deliberately small enough to run on a personal computer. Some drivers are not included (for example climate and fuel treatments), but the workflow is transferable to other research questions and datasets: swap in other perimeters, response and predictors, and the same steps apply.

## Study area

The study area is on the Plumas National Forest, in the northern Sierra Nevada of California. Elevations range from about 1,060 to 2,390 m on mountainous terrain (median slope about 15°). Before Moonlight, the forests were mostly mixed conifer, with Jeffrey and ponderosa pine woodland and red fir at higher elevations (LANDFIRE EVT 2001). The climate is characterized by dry summers and wet, snowy winters. Before fire exclusion, these forests burned frequently, mostly at low to moderate severity: median fire return intervals were about 7 years for yellow pine, 9–12 years for mixed conifer and about 33 years for red fir. Intervals were somewhat longer in the northern Sierra, with higher severity (van Wagtendonk et al. 2018). Since the early twentieth century, fire has become infrequent, and fires that do burn now have a much larger share of high severity (Williams et al. 2023).

- **Moonlight Fire (2007):** burned about 65,000 acres between September 3 and 19, 2007, including about 37,000 acres at uncharacteristically high (stand-replacing) severity ([Sierra Nevada Conservancy](https://sierranevada.ca.gov/local-partners-collaborate-to-restore-moonlight/)).
- **Dixie Fire (2021):** burned 963,309 acres between July 13 and October 25, 2021, the largest single (non-complex) wildfire in recorded California history ([CAL FIRE](https://www.fire.ca.gov/incidents/2021/7/13/dixie-fire)). It burned through the study area between August 5 and 25.

The study area combines:
- the **reburn area**: where Dixie burned through Moonlight (Moonlight ∩ Dixie, minus areas burned by any other MTBS fire), about 42,200 acres, 67% of Moonlight;
- a **reference area**: a 3 km ring around Moonlight burned only by Dixie, with no earlier MTBS fire, about 28,900 acres.

<img src="figures/overview_map.png" width="600" alt="The Dixie Fire perimeter, with the Moonlight Fire and the study area inside it">

<img src="figures/observed_rbr_maps.png" width="1000" alt="Moonlight 2007 and Dixie 2021 burn severity (RBR classes) in the study area">



### Why a reference area, and how its quality was checked

To ask whether Moonlight changed how Dixie burned, the reburn needs a comparison: places that burned in Dixie but not in Moonlight, and that were otherwise similar. The reference area is that comparison. It is not a statistical control, but if it differed strongly from the reburn before Moonlight, differences in Dixie severity could reflect those differences instead.

It was checked in three ways:
- **Topography** (notebook 05): elevation, heat load and TPI are very similar in both areas (standardized mean differences 0.10 or less).
- **Vegetation before Moonlight** (notebook 06): in LANDFIRE EVT 2001 both areas were about 90% conifer, with the same main forest types in a similar order and similar shares (mesic mixed conifer, Jeffrey pine woodland, red fir). By 2016 the reburn had shifted to about 57% conifer, 26% shrubland and 11% grassland, while the reference area was still about 90% conifer. This shift likely reflects Moonlight and possibly post-fire salvage logging (not verified for the study area).
- **Moonlight RBR in the reference area** (notebook 02): median 9, close to 0, as expected for an area Moonlight didn't burn.

## Notebooks

Run them in order from the project root. Each starts with its inputs and outputs, and every code cell has a short explanation before it.

| Notebook | What it does |
|---|---|
| `01_fire_perimeters` | MTBS perimeters from Earth Engine; reburn and reference areas |
| `02_burn_severity_rbr` | Relativized burn ratio (RBR) for both fires from Landsat mean composites, adapted from Sean Parks' Earth Engine script |
| `03a_day_of_burning` | Day of burning from satellite fire detections (Parks 2014a), with a check against the detections |
| `03b_weather_gridmet` | gridMET weather on each pixel's day of burning |
| `04_lidar_dem_tiles` | Which lidar covers the study area, and the USGS 1 m DEM tiles |
| `05_topography` | Elevation, slope, heat load index and TPI on the RBR grid |
| `06_vegetation` | Pre-Dixie lidar check, then LANDFIRE vegetation type and canopy cover |
| `07_model_dataframe` | Sample points, extraction, forest filter, spatial blocks, correlation screening and recursive feature elimination |
| `08_random_forest_shap` | Random forest, performance, residual spatial autocorrelation, SHAP and takeaways |

`dob_tools.py` (day-of-burning functions) and `spatial_tools.py` (Moran's I correlogram) are imported by the notebooks.

## Methods worth knowing

- **Response:** Dixie RBR (Parks et al. 2014b). Severity classes for interpretation use the Parks et al. 2018 thresholds (Table 7).
- **Predictors:** past burn (reburn or reference), Moonlight RBR, topography, burn-day weather, day of burning and LANDFIRE canopy cover 2016. Past burn, Moonlight RBR and canopy cover are kept regardless of variable selection: the first two are the question, canopy cover is the only vegetation variable.
- **Forest only:** points with canopy cover 2016 above 10%.
- **No resampling for extraction:** values are read at a 270 m point grid in each raster's own grid; points are reprojected, rasters are not.
- **Variable selection:** Spearman screening (|ρ| < 0.6) and recursive feature elimination, as in Sanna et al. 2025.
- **Model:** random forest tuned with spatial cross-validation; 11 predictors.
- **Performance, three ways:** in-sample R² 0.71 (includes memorization), out-of-bag R² 0.51 (RMSE 115 RBR) and spatial cross-validation R² 0.36 (RMSE 132 RBR).
- **Checks along the way:** Landsat 7 striping, distribution tails, day-of-burning agreement with detections (within ±1 day for 86% of detections), reference-area similarity.

## Why check spatial autocorrelation?

Burn severity is patchy: nearby places tend to burn alike. That matters for a model in two ways. First, if neighboring points end up in both the training and the test data, the model can look accurate just by recognizing places, so its performance is overstated. This project avoids that by testing on whole 5 km blocks the model never saw (spatial cross-validation). The blocks are larger than the distance over which severity stays correlated (about 4.6 km) and about three times the range of residual correlation (about 1.6 km), in line with Roberts et al. (2017). Second, if the model's errors are still spatially clustered after fitting, it is missing something spatial, and its explanations (SHAP) could partly reflect location rather than real drivers. The residuals here were correlated only over short distances (up to about 1.6 km, compared with about 4.6 km for severity itself), so the predictors captured most of the spatial pattern.

## Takeaways

Moonlight was associated with lower Dixie severity across the reburn area, most strongly where Moonlight had burned at low severity. With the other predictors held at their average effect, median predicted Dixie RBR was 314 in the reference area, 201 after low-severity Moonlight burning, 229 after moderate and 286 after high severity.

<img src="figures/moonlight_effect_boxplots.png" width="700" alt="Observed and predicted Dixie RBR by Moonlight severity class">

Day of burning was the most important predictor. This is mostly because part of the reference area burned on the most extreme days (August 5–6). Because burn-day conditions are in the model, the high severity in that area is attributed to those days, not to the area being unburned by Moonlight. However, the Moonlight association held even on extreme burn days.

Main limitations: this is an observational study (associations, not causal effects); post-fire management after Moonlight and site conditions are not accounted for; RBR can register lower severity in reburns because they start with less vegetation; and it is a single fire. Full results and limitations are in notebook 08.

## How to run it

1. **Environment:** create the conda environment from `environment.yml` and activate it:
   ```bash
   conda env create -f environment.yml
   conda activate geospatial
   ```
   Main packages: earthengine-api, geemap, geopandas, pyogrio, rasterio, shapely, pyproj, contextily, numpy, pandas, scipy, scikit-learn, shap, joblib, matplotlib.
2. **Google Earth Engine:** you need an Earth Engine account and a Cloud project registered for Earth Engine (free for noncommercial use). Run `earthengine authenticate` once, and replace the project ID `ee-astridsanna` in `ee.Initialize()` with yours (notebooks 01, 02, 03b).
3. **Manual downloads:** FIRMS fire detections for 2021 (MODIS and VIIRS) into `data/firms/`; LANDFIRE EVT 2001, EVT 2016 and CC 2016 into `data/landfire/`. The RBR rasters from notebook 02 are exported to Google Drive and need to be downloaded into `data/severity/`.
4. **Run the notebooks in order.** Output folders are created automatically.

## Credits and references

The burn severity and day-of-burning code is adapted from Sean Parks' Earth Engine and R scripts, shared with his permission.

- McCune, B., Keon, D. 2002. Equations for potential annual direct incident radiation and heat load. *Journal of Vegetation Science* 13: 603–606. https://doi.org/10.1111/j.1654-1103.2002.tb02087.x
- Parks, S.A. 2014a. Mapping day-of-burning with coarse-resolution satellite fire-detection data. *International Journal of Wildland Fire* 23: 215–223. https://doi.org/10.1071/WF13138
- Parks, S.A., Dillon, G.K., Miller, C. 2014b. A new metric for quantifying burn severity: the relativized burn ratio. *Remote Sensing* 6: 1827–1844. https://doi.org/10.3390/rs6031827
- Parks, S.A., Holsinger, L.M., Voss, M.A., Loehman, R.A., Robinson, N.P. 2018. Mean composite fire severity metrics computed with Google Earth Engine offer improved accuracy and expanded mapping potential. *Remote Sensing* 10: 879. https://doi.org/10.3390/rs10060879
- Roberts, D.R. et al. 2017. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40: 913–929. https://doi.org/10.1111/ecog.02881
- Sanna, A., Chamberlain, C., Prichard, S.J., Cansler, C.A., Hudak, A.T., Bienz, C., Moskal, L.M., Kane, V.R. 2025. Assessing fuel treatments and burn severity using global and local analyses. *Fire Ecology* 21: 44. https://doi.org/10.1186/s42408-025-00387-y
- van Wagtendonk, J.W., Fites-Kaufman, J.A., Safford, H.D., North, M.P., Collins, B.M. 2018. Sierra Nevada bioregion. In: van Wagtendonk, J.W. et al. (eds.), *Fire in California's Ecosystems*, 2nd ed. University of California Press, pp. 249–278. https://doi.org/10.1525/9780520961913
- Williams, J.N., Safford, H.D., Enstice, N., Steel, Z.L., Paulson, A.K. 2023. High-severity burned area and proportion exceed historic conditions in Sierra Nevada, California, and adjacent ranges. *Ecosphere* 14(1): e04397. https://doi.org/10.1002/ecs2.4397

Data: MTBS, USGS Landsat Collection 2, NASA FIRMS, gridMET, USGS 3DEP, LANDFIRE.

## AI disclosure

The code was written with the help of an AI assistant (Claude); the study design, methods, analytical decisions and interpretation are mine, and I reviewed and ran all the code.

## Contact

Questions or suggestions are welcome. Email me at [astrid.sanna.work@gmail.com](mailto:astrid.sanna.work@gmail.com).