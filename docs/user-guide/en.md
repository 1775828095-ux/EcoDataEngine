# EcoData Engine user guide

Compare single-source and fused estimates, check your results and prepare station and grid data for environmental models.

## Open the workbench

1. **Extract the package** Unzip the full app to a writable folder. Keep `_runtime`, `src` and the other folders together.
2. **Launch the app** Double-click `EcoDataEngine.exe` to open **Data and tasks**.
3. **Choose an output folder** Create a folder outside the input directory. Leave the original files in place and unchanged.

### Enter your DeepSeek API key

Skip this for the [local example](#example). [Review data sharing](#review) before using online file identification or recommendations.

1. Create and copy an API key on the [DeepSeek Platform](https://platform.deepseek.com/api_keys).
2. In **Data and tasks**, paste it into the key field below the file path.
3. Click **Connect** and look for **AI connected**.

**Change keys** by clicking **AI connected**, pasting your new key and clicking **Save**. If you see **DeepSeek key saved**, click it, paste the new key and click **Connect**.

**Verify a saved key.** The saved badge only indicates local storage. Click the badge, leave the field empty and click **Connect** to verify the stored key. This keeps the key in place.

**Connection failed?** Check your network and copy the full key again. If you hit a request limit, wait before retrying. Keep your key private.

### Find your way around

- **Switch languages.** Click **English** or **中文** in the upper right. Your selections stay in place. File names, field names and technical records keep their original text.
- **Track progress.** Open the **Run log** in the lower right to see the current file, active step, elapsed time and retry counts.
- **Check how a plan works.** Click the light bulb for an overview. Open `</>` for local checks and request details where available.

## Complete your first fusion in three steps

In this exercise, you will fill **36 missing hydraulic conductivity values** in a groundwater grid and check which cells used the combined result. The example uses synthetic data and can run locally without a groundwater solver.

[Download the example data, fusion.zip](../../examples/modflow6/fusion.zip)

### Step 1. Load the example

1. In **Data and tasks**, click **Choose file** and select `fusion.zip`. Leave this data archive compressed. Only the application package needs to be extracted.
2. Click **Select target model** and choose **MODFLOW 6**. This example can run locally. For online recommendations, [connect DeepSeek](#deepseek) and [check what you can share](#review) first.
3. Click **Start automatic processing** and wait for the second tab to open.

Keep all three files together. The primary grid, `aquifer.nc`, contains the gaps. The supporting measurements come from `survey.nc`, and `additional.nc` extends the coverage of that same source. The workbench checks grid locations and converts the supporting data from centimeters per day to meters per day.

### Step 2. Check paired cells and validation results

1. In **Plans and checks**, verify that the grid has **24 rows × 30 columns** and find the field `hydraulic_conductivity`.
2. Review the pair count and the spatial validation results. A pair is a location with valid measurements in both sources. The pair count tells you how many locations are available for comparison. The number of gaps filled is reported separately.
3. Leave **Also run MODFLOW 6 locally** unchecked and click **Continue**. This exercise only generates model inputs.

The workbench temporarily hides some known values. It tries to recover them using the primary source alone and then with the supporting source. It compares both estimates with the original values. The table shows one run using the example data and local algorithms.

| Check | Example result | Interpretation |
| --- | --- | --- |
| Valid pairs | 342 → 684 | The additional data increased the number of locations available for comparison. |
| Spatial validation | 98 held-out locations | These cells had known values that were set aside to test recovery. |
| Block RMSE | 0.23119 → 0.036316 m/day | Fusion produced a smaller recovery error at the same held-out locations. |

### Step 3. Verify the downloaded output

1. Open **Other verified options (optional)** in **Results and downloads**. Compare **Fill from the supporting source** and **Primary source nearest-neighbor fill** on the same 98 selection cells.
2. To keep a single-source comparison, choose rank 2 and click **Export selected output**. Save this project separately and check the method in `selection.json`.
3. Click **Download results and checks** to save the default project. Extract the ZIP and open `modflow6_fusion.json`. Under `fields`, check the `default` value for `hydraulic_conductivity`.

Selection RMSE fell from 0.2411 for the primary source to 0.03366 m/day for fusion. The independent check used 98 other cells and spatial blocks. Block RMSE fell from 0.23119 to 0.036316 m/day. The scores use different samples and aggregation methods.

> **What to expect in this example.** The default was `fusion`. Both the original gap count and the number of changed cells were 36. This example tests gap filling on a synthetic grid. It cannot establish simulation accuracy for a real aquifer.

The file `modflow6_manifest.json` lists project files and check results. Keep `mfsim.nam`, the MODFLOW 6 entry point, with the other project files. Because the solver was off, this run produces no simulated groundwater heads or water budget.

## Choose a task and model

In **Data and tasks**, open **Select target model**. Choose the output you need first, then gather the corresponding files.

- **Processed data.** Choose **Data processing only** to compare station observations with a grid or to align two grids, fill gaps and combine sources. This option does not create a model project.
- **Format conversion.** For supported models, select **Convert only** to skip fusion recommendations and algorithm search.
- **Model inputs or a project.** Choose a target model from the table below. For an existing project, include control files and dependencies. If you also need simulation results, check that the task supports a local run and install the appropriate executable.

| Model | Inputs you can prepare | What to check first |
| --- | --- | --- |
| SWAT+ | Precipitation, air temperature and other weather inputs for a watershed | Actual daily precipitation intervals, station locations and weather regions |
| WRF | Meteorological forcing, gap-filled station data and project inputs | Initialization time, projection, grid and the period covered by the forcing data |
| CMAQ | Meteorology, emissions and concentration inputs | Grid definition, vertical layers, species names and units |
| CAMx | Selected components of an air quality project | Chemical mechanism and time conventions for initial conditions, boundary conditions and emissions |
| CALPUFF | Weather data or components for dispersion modeling | Station metadata, wind direction and speed units, time zone and preprocessing requirements |
| MODFLOW 6 | Inputs for groundwater flow, solute transport and heat transport | Grid, layers, elevation datum, boundary conditions and stress periods |

## Prepare your data

Select one file, folder or ZIP per run. For several sources, put the files in a single folder or archive and preserve the relative paths used by the project. If you drag in several separate files at once, the workbench reads only the first.

### Before you import

| Input | Information to keep | Common mistake |
| --- | --- | --- |
| Station observations, such as CSV | Station ID, longitude, latitude, observation time and time zone, measured values, units and quality flags | Selecting a station ID or grid index as the measured value. |
| Grids, such as NetCDF | Variable definitions, units, time axis, coordinates, projection, missing-value codes and relevant layers | Replacing missing values with zeros, making gaps indistinguishable from measured zeros. |
| Totals or averages | Start and end times, calculation method and local time convention | Treating a 24-hour rainfall total ending in the morning as a calendar-day total. |
| Model project | Control files, dependencies, grid documentation and any task declaration | Supplying only the results, with too little information to rebuild the inputs. |

The workbench can usually identify common datasets from their files and metadata. Keep the original configuration or JSON declaration if a specialized task requires one. Document the source of independent validation data to prevent a reformatted copy of the same observations from entering the training set.

### Example with station and gridded air temperatures

1. Put a grid and station observations for the same area in one folder. Check that measurement heights and reporting periods match. Air temperature at 2 meters and land surface temperature are different quantities.
2. Click **Choose folder** and select **Data processing only**. Review the [online settings](#review), then click **Start automatic processing**.
3. On the second tab, check file names, temperature fields and units. If a station ID, index or unrelated quantity has been paired with temperature, correct the input metadata and repeat the checks.
4. Select an eligible plan and click **Continue**. Check which stations, time periods and areas the result covers. Station estimates alone do not establish that the entire grid has been corrected.

### When to change output settings

- **Grid spacing.** Enter latitude spacing first, then longitude spacing, in degrees. For example, `0.1,0.1` sets both to 0.1 degrees. This sets the final grid spacing in data-only mode. Model projects also have their own grid requirements.
- **Time resolution.** Enter an interval such as `1h`, `6h` or `1D`. Finer intervals do not add observations. Rainfall totals and mean temperature require different calculations.
- **Output format.** Start with automatic selection. Before requesting CSV or NetCDF, check that the format can preserve the required coordinates, timestamps and layers. Verify the actual format after processing.

## Online processing and plan review

### Check what you can share before starting

> **Check permissions for restricted data.** The workbench does not automatically send a full copy when a sample check fails. If sample coverage is insufficient, some tasks offer **Add samples or review the full copy** in the check details. Check the fields and record count before approving. If you may share only a small sample, select **No** in **Review the full perturbed dataset**.

- **Work locally.** Tasks that support local algorithms can run without a usable API key. Tasks that depend on online identification or recommendations may stop after some checks. For strictly offline work, check saved credentials, the `DEEPSEEK_API_KEY` environment variable and network settings. An empty key field does not rule out a stored key.
- **Use online recommendations.** Once you have permission, follow the [illustrated connection steps](#deepseek). After verification, the workbench attempts to store the key in Windows Credential Manager. If saving fails, the current connection remains usable. You may need to enter the key again next time.
- **Review what may be sent.** Clicking **Start automatic processing** can initiate requests. They may include file structure, field lists, project documentation excerpts, summary statistics, samples and summaries of output checks. Remove unrelated or sensitive material first. Computers configured to archive runs on GitHub may separately upload a run summary.
- **Review additional data.** If you approve a full copy, the workbench sends all records for the selected fields to DeepSeek in batches. It adds random variation to continuous values, which cannot guarantee anonymity. Uploading native GeoTIFFs requires separate approval. These files retain location information.

### Three checks after receiving a recommendation

1. **Are the inputs paired correctly?** Check file names, variables, units, coordinates and dates. Click **Review issues** to inspect individual entries. Click **Download issue list** to save a JSON copy.
2. **Which algorithms actually ran?** DeepSeek can suggest algorithms and their order. The workbench checks inputs and tests eligible plans locally. A search starting point may change during optimization. Additional sampling can only draw from eligible records in the available data.
3. **Where does the plan pass review?** Supported tasks compare a uniform plan with fixed and dynamic groups. For example, light and heavy rainfall may use different algorithms. Where evidence for a group is insufficient, some periods or areas may retain the original background.

Check which tasks can proceed before clicking **Continue**. The results tab shows the plan actually used.

## Interpret and export results

### Which plan produced the default output?

Match the task ID, variable, station and area before reading the output label. Different stations or regions within the same batch can use different plans.

| Label | Meaning | What to do next |
| --- | --- | --- |
| Executed | The plan ran during processing or evaluation. | Find the selected plan for the same task. |
| Selected, Default output | This plan supplied the default output for the task. | Check the algorithm, source type and actual coverage. |
| Trial only | The evidence is insufficient to replace the default plan. | Export the candidate separately for comparison if available. |
| Background retained | The original background was used for this area or period. | Review why the candidate failed and which areas or periods were affected. |
| Partially complete (`PARTIAL`) | Some steps are unfinished. | Check data processing, project updates and solver status separately. |

### How to compare scores

**RMSE** (root mean square error) gives more weight to large errors. **MAE** (mean absolute error) measures the average size of deviations. Compare scores only for the same variable, units, reference data and evaluation samples. Check sample counts, coverage and any substantial loss of accuracy during critical periods.

A first-place candidate can still fail independent review. Masking known values tests how well a method can recover them. Assessing prediction accuracy requires independent observations. To confirm that a model ran, look for a record of a completed solver run.

### Choose and export another plan

In **Results and downloads**, check **Candidate rankings and run history**. For tasks that support separate exports, look for **Other verified options (optional)** below the results.

1. **Open the list.** Compare the task, algorithm, source type and RMSE. Select a plan to view MAE, sample count and any parameters.
2. **Save the selected plan.** Click **Export selected output**. After export succeeds, check `selection.json` in the ZIP. Give each export a different name.
3. **Save the default results.** Click **Download results and checks**. Save the ZIP outside the input and temporary folders. Check for sensitive information before sharing.

For MODFLOW 6, exporting a different option changes only the selected field and the applicable layer or stress period. Other fields retain their defaults. If the original job ran the local solver, the exported project runs it again.

> **Export alternatives first.** Selecting a plan changes only the separate export. The default package still uses the plan marked “Default output”. After saving that package, the workbench clears the temporary task files.

## Troubleshooting

### Why doesn’t the workbench open when I double-click the program?

Check that you extracted the entire package and can read the application folder. Keep all files and folders next to `EcoDataEngine.exe`. If the error identifies an unreadable file, note the path. Extract the full package to a new folder where you have read and write access, then launch it again.

### Why can’t I find Data processing only?

Clear **Convert only** and reopen **Select target model**. For gap filling or fusion with two sources, see [Choose a task and model](#models).

### Why did data checks fail even though the workbench found a project?

Project detection and data fusion have separate checks. Click **Review issues** to see the files, fields and reasons for the failure. Eligible project checks can continue. Check the output label for the fusion task separately.

### Why are there too few valid samples when I have many observations?

Row counts may include other stations, other time periods and invalid records. Check station IDs, quality flags, time zones, grid extent and overlapping valid records for each period. Review the [input checklist](#inputs), then check how many pairs are missing for fitting, selection and confirmation.

### How can I check progress when the screen still says Processing?

Open the **Run log** and note the last step, file name, timestamp and retry count. Large file checks and local trials can take time. Avoid starting the same task again while it is running.

### Why is a single source still the default when fusion has a lower error?

First check that the scores refer to the same task and samples. Review the independent checks, coverage and any local loss of accuracy. A lower error in initial screening does not guarantee that a candidate will pass the final review. Use the [output labels](#results) to confirm the result.

### How do I save the results if no alternatives are listed?

The selector is hidden when a task only produces a default package or has no exportable candidates. Click **Download results and checks** to save the available results. [See an example with the selector](#results-3).

### Why did MODFLOW 6 generate only input files?

Check whether you enabled the local solver on the second tab. To run a simulation, install a suitable solver and set `ECODATA_MF6_EXE` to the absolute path of its executable. Restart the workbench and check again. An input-only package has no simulated heads or water budget from this run.

### What if the workbench says an input changed before I saved?

Restore the original input or select the updated data and run the checks again. Keep results from earlier runs separate from changed inputs.

> **Still need help?** Include the target model, steps to reproduce the issue, the issue list and a redacted log excerpt. Leave out API keys and any source data you do not have permission to share.
