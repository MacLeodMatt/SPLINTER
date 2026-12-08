# SPLINTER

### "The Linear **SP**line **IN**terannual **T**rend **E**valuato**R**"

SPLINTER is a generalized additive model (GAM) framework with outlier detection and removal for time series analysis of
environmental monitoring data for chemical contaminants. It combines a piecewise-linear (spline) trend with a Fourier
seasonal cycle and uses:

* GAM decomposition (trend + seasonal cycle, model selection by BIC)
* Change point detection (PELT) to propose spline knots
* Outlier identification and removal
* Half-lives, % change per year and statistical power / years-of-monitoring-needed estimates

SPLINTER (V014) reads **EBAS NetCDF files directly** (e.g. downloaded from [EBAS](https://ebas.nilu.no)): every time series is
identified from the metadata inside the files, so no renaming or pre-processing is needed. Your own data can be entered in an
Excel template and converted to the same format (see [Your own data](#your-own-data)).

## Repository contents

| File / folder | Purpose |
|---|---|
| [`SPLINTER_V014.ipynb`](SPLINTER_V014.ipynb) | The notebook. Set the options in the first (inputs) cell, then *Run All*: it analyses every series found in the input folder |
| [`splinter_functions.py`](splinter_functions.py) | SPLINTER functions (knots, change points, GAM fitting, power, EBAS file discovery/writer). The top of the file documents the input file format in detail |
| [`example_data/`](example_data) | Seven small ready-to-run series: five real EBAS files and two synthetic ones made from the Excel template |
| [`excel_template/`](excel_template) | `SPLINTER_data_template.xlsx` (enter data + metadata) and `excel_to_splinter_nc.py` (Excel → EBAS-style NetCDF) |
| [`SPLINTER_Plot_V001.ipynb`](SPLINTER_Plot_V001.ipynb), [`SPLINTER_Plot/`](SPLINTER_Plot) | Stacked comparison plots of several SPLINTER results, with plotting data of three example series |
| [`SPLINTER_UserGuidelines.docx`](SPLINTER_UserGuidelines.docx) | User guide: notebook options, workflow, output files and interpretation |
| [`requirements.txt`](requirements.txt), [`splinter.yml`](splinter.yml) | pip / conda environments |
| [`LICENSE`](LICENSE) | MIT license |

## Installation

Visual Studio Code with the Python and Jupyter extensions is recommended for running the notebook.

* **conda (recommended):** `conda env create -f splinter.yml`, then `conda activate SPLINTER`
* **pip:** `pip install -r requirements.txt` (Python 3.11 or newer)

Select this environment as the notebook kernel. The last test run used Python 3.14.10, numpy 2.5.4, pandas 3.1.0,
xarray 2026.9.0, scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, matplotlib 3.11.2, netCDF4 1.7.4, ruptures 1.0.6 and
openpyxl 3.1.5 on Windows 11.

## Quick start: run the test data

1. Open `SPLINTER_V014.ipynb` in VS Code and select the SPLINTER kernel.
2. Keep the default `input_path = .../example_data` in the first cell.
3. Press **Save** (Ctrl+S) and then **Run All**. The notebook analyses the first series live, then the final *Batch Advance* cell loops
   through the other six (about one minute in total).
4. Results appear in a new `outputdirs/` folder next to `example_data/`, one sub-folder per series.

The two synthetic series (station `XX0001R`) were generated with known trends (ln-slopes of -0.06 and -0.10 per year, i.e. about -6 and -10 %/yr), so you can check that SPLINTER
recovers them: it finds about -0.055 and -0.124 per year, and the half-life confidence intervals contain the true half-lives (11.6 and 6.9 years).

## Input data

SPLINTER analyses every **series** found in `input_path`. A series is one combination of
`ebas_station_code`, `ebas_instrument_type`, `component` and `ebas_matrix`. All files of a series are joined in time, so a long record may be delivered as
several files. File names do not matter, but files must end in `.nc` and sit directly in the input folder (sub-folders are not searched).

### EBAS files

Download NetCDF files from EBAS and put them into one folder. Since 2026 EBAS exports name the variables of a component `<c>` as
`v_<c>`, `qc_<c>` and `meta_<c>`; older exports use `<c>`, `<c>_qc` and `<c>_ebasmetadata`. **SPLINTER reads both layouts**, even mixed within one series, and takes
the component name from the variable name (without the `v_`). The metadata attributes it uses are:

| Attribute | Use |
|---|---|
| `ebas_station_code`, `ebas_instrument_type`, `ebas_matrix` | together with the component they identify the series |
| `units` (variable attribute) | axis labels |
| `ebas_platform_code`, `ebas_station_gaw_id` | plot titles and output file names (optional) |
| QC variable (`qc_<c>`) | flags 780 / 147 (below detection limit, value reported) and 781 (below detection limit, value = detection limit); handled as set by `handle_flag_780` / `handle_flag_781` in the inputs cell |

Alternative matrix spellings can be merged in `MATRIX_ALIASES` in the inputs cell (default: `air+pm10` → `air+aerosol`).
The full file format, including time encoding and what happens when attributes are missing, is described at the top of `splinter_functions.py`.

To see what SPLINTER will find in a folder without running any analysis, run the inputs cell, or:

```
python excel_template/excel_to_splinter_nc.py --check path/to/folder
```

**Things to check in your EBAS download**

* SPLINTER prints a warning when the files of one series use different units (for example `ng/m3` and `pmol/mol`). Such series should be separated or converted before analysis.
* If a station has changed its code over time, give all its files the same `ebas_station_code` (see the snippet below) so that they are analysed as one record.
* Series with very few observations or a record shorter than about 3 months cannot be fitted meaningfully; SPLINTER may stop on them with an error, and the batch loop then continues with the next series (they are listed as skipped at the end).

<details><summary>Example: merge two station codes by editing the metadata</summary>

```python
import xarray as xr
ds = xr.open_dataset("in/NO0002R_file.nc", decode_cf=False).load()
for attrs in [ds.attrs] + [v.attrs for v in ds.variables.values()]:
    for key in ("ebas_station_code", "ebas_platform_code"):
        if isinstance(attrs.get(key), str):
            attrs[key] = attrs[key].replace("NO0002", "NO0001")
ds.to_netcdf("merged/NO0002R_file.nc")      # write to a different folder than the one you read from
```
</details>

### Your own data

1. Open [`excel_template/SPLINTER_data_template.xlsx`](excel_template/SPLINTER_data_template.xlsx) and read the *Instructions* sheet.
2. Describe each time series in the **Series** sheet (station, instrument type, matrix, component and unit are required; coordinates, laboratory etc. are optional).
3. Enter the samples in the **Data** sheet: `series_id`, sampling `start_time` and `end_time` (UTC), `value` and an optional `flag`
   (780 = below detection limit, value measured; 781 = below detection limit, value is the detection limit).
4. Convert:

   ```
   python excel_template/excel_to_splinter_nc.py my_data.xlsx my_netcdf_folder
   ```

   One EBAS-style NetCDF file is written per series (current EBAS variable layout, CF-1.8/ACDD-1.3 conventions, EBAS-style file names). The script reports
   problems it finds (missing metadata, unreadable dates, non-positive values, ...), and finishes by running SPLINTER's own series discovery on the result.
5. Set `input_path` in the notebook to that folder and run.

The two example series in the template are synthetic random numbers: delete their rows before entering your own data.

## Running SPLINTER

* **Options** (first cell): output formats, spline/knot settings (`MaxKnotPeriod`, `MinKnotInterval`, `StartPad`, `EndPad`/`LastKnotYear`), seasonal harmonics (`harmonics_range`),
  model selection criterion (`model_selection_criterion`, default BIC), outlier threshold (`outlier_z_threshold`), change-point detection (`cp_*`),
  below-detection-limit handling (`handle_flag_780`, `handle_flag_781`), statistical power (`power_target`, `power_trend_pcts`) and the two-point trend years (`scenario_year_2`, `scenario_year_3`).
* **Output** (`outputdirs/<station>_<component>_<instrument>_<matrix>_output_<notebook>_<timestamp>/`), numbered files per series:

  | File | Content |
  |---|---|
  | 01, 02 | run settings; below-detection-limit handling |
  | 03 | final summary plot (data, SPLINTER fit, trend, derivative, seasonal cycle) |
  | 04 | plotting data (data points and model curves as CSV) |
  | 05 | half-life table and statistical power / years of monitoring needed |
  | 06 | concise summary figure with the half-life table |
  | 07, 08 | two-point half-life / % change per year table and plots (entire record and from two chosen years) |
  | 09, 10, 11 | candidate breakpoints and top-ranked models |
  | 12 | residual distributions |

* **Several CPU cores:** one notebook uses about one core. To use more, save a copy of the notebook for each worker (e.g. `SPLINTER_V014_w2.ipynb`), set
  `notebook_name` in each copy to its own file name, and give every copy the same `n_workers` and a different `worker` (1 … `n_workers`) in the inputs cell; worker *k* then takes every
  *n*-th series. `batch_start` / `batch_stop` select a range of series instead (numbers as in the table printed by the inputs cell). Start with 2–3 workers; each needs memory for its own data and figures.
* The *Batch Advance* cell clears the output of each series before starting the next, so the notebook file stays small. Save the notebook (Ctrl+S) before *Run All*, and keep `notebook_name` equal to the notebook's file name.
* **Long runs:** with `batch_show_plots = False` (default) the *Batch Advance* cell does not display the figures of the batch (they are still saved to the output folders). Sending several MB of figures per series
  to the notebook window can make VS Code stop updating during runs of hundreds of series, even though the calculation continues. Set it to `True` to see every figure.
  The cell also writes a log file, `outputdirs/batch_log_<notebook_name>_<timestamp>.txt`, with one line per series (OK or SKIPPED with the reason) and a final summary, so progress can be followed even if the window freezes.

## Comparing series: stacked plots

`SPLINTER_Plot_V001.ipynb` reads the `*_SPLINTER_Final_Model_PlottingData_*.csv` file (output 04) of every SPLINTER output folder in `SPLINTER_Plot/` and draws five stacked figures
(model, trend, trend derivative, seasonal cycle, concise summary), one row per series, so that series can be compared directly. To use it with your own results, copy the output folders
(or just their 04 CSV files in sub-folders) into `SPLINTER_Plot/`. As delivered, `SPLINTER_Plot/` contains three results from `example_data` and *Run All* writes the figures to `SPLINTER_Plot/stacked_plots/`.
Options (y-axis scaling, percentage of data shown, separate or unified panels, output formats) are in the first cell.

## Example data and acknowledgement

Five files in `example_data/` are unmodified EBAS NetCDF files (stations CA0420G, DK0010G, IS0091R, NO0042G and SE0014R); the data originators, citation and DOI are in each file's
global attributes (`citation`, `doi`, `ebas_originator`). EBAS data are provided under CC BY 4.0, so please acknowledge the originators if you reuse them.
The two `XX0001R` files are synthetic.

## Authors and Contributors

SPLINTER was developed and is maintained by [Matthew MacLeod](https://www.su.se/english/profiles/m/mmacl), Stockholm University, with contributions from:

* Xiaoyu Zhang ([`@xy2gh`](https://github.com/xy2gh)), Stockholm University
* Silke Cornelissen ([`@silkenc`](https://github.com/silkenc))
* Ida Rahu ([`@idarahu`](https://github.com/idarahu))

The code was developed as a resource for the Arctic Monitoring and Assessment Programme (AMAP). Claude (Anthropic) was used as a development tool.

## License

MIT, see [`LICENSE`](LICENSE).
