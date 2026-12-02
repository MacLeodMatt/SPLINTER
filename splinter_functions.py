# -*- coding: utf-8 -*-
'''
Author: Xiaoyu Zhang (xiaoyu.zhang@aces.su.se)
Date: 2026-05-27 16:39:03
LastEditTime: 2026-06-03 16:01:49
Description: Functions for SPLINTER:
             - generate valid knot configurations
             - change point detection
             - GAM modeling and analysis

'''


import os
from datetime import datetime
import warnings
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats as sp_stats
from itertools import combinations, product
import ruptures as rpt
import time
import gc

# Okabe-Ito colour-blind-safe palette (yellow is the darker amber #F5C710 rather than #F0E442)
OKABE_ITO = {'black': '#000000', 'orange': '#E69F00', 'sky_blue': '#56B4E9', 'bluish_green': '#009E73',
             'yellow': '#F5C710', 'blue': '#0072B2', 'vermillion': '#D55E00', 'reddish_purple': '#CC79A7'}
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=[OKABE_ITO[k] for k in
    ('blue', 'vermillion', 'bluish_green', 'orange', 'sky_blue', 'reddish_purple', 'yellow', 'black')])



# ═════════════════════════════════════════════════════════════════════════════════════════════════
#  EBAS NetCDF INPUT FILES — WHAT SPLINTER READS
#  (guide for humans AND for AI agents who must write code that converts Excel / CSV data into
#   EBAS-style NetCDF files that SPLINTER can analyse)
# ═════════════════════════════════════════════════════════════════════════════════════════════════
# Official format description (EBAS NetCDF, ebas-io package):
#   https://ebas.pages.nilu.no/ebas-io/fileformat_netcdf/index.html
#   sub-pages: metadata.html, dimensions.html, variables.html, examples.html; the complete list of metadata
#   elements is gen_ebas_metadata.html (column "NetCDF Tag": the attribute name is  "ebas_" + tag).
#
# THE FILE NAME IS NOT USED.  SPLINTER identifies every time series from the metadata INSIDE the file
# (see discover_ebas_nc_series below).  Any file name works as long as it ends in ".nc" and the file sits
# directly in the input folder (sub-folders are not searched).  The EBAS file-name convention
#   {station}.{startdate}.{revisiondate}.{instrument_type}.{component}.{matrix}.{period}.{resolution}.
#   {lab_instrument}.{lab_method}.lev{N}.nc   is only a LAST-RESORT fallback for files that lack the attributes
# listed in section 4 (older Excel-converted files); it is never needed for files that have them.
#
# 1. WHAT IS A "SERIES"
#    SPLINTER analyses one series at a time = one (station_code, instrument_type, component, matrix)
#    combination.  All files (and all measurement variables inside them) that share these four values are
#    concatenated in time, so a long record may be delivered as several files (e.g. successive time slices).
#    "component" = the NAME OF THE MEASUREMENT VARIABLE in the file (for EBAS files this equals the
#    global/variable attribute ebas_component, e.g. 'fluoranthene', 'PCB_153', 'alpha_HCH').
#
# 2. STRUCTURE OF ONE FILE  (names verified against real EBAS files; <c> = component = measurement name)
#    Dimensions
#      time                 N observations (may be unlimited)
#      tbnds                2  (start, end)
#      metadata_time        >= 1  (1 when the metadata do not change over time; n+1 if they change n times)
#      qc_<c>_flags         >= 1  (EBAS: the largest number of simultaneous QC flags on any observation)
#    Coordinate variables
#      time           (time)           datetime64: MID-POINT of each sample.  On disk float64 'days since
#                                      1900-01-01T00:00:00Z', calendar 'standard'; attrs standard_name='time',
#                                      axis='T', bounds='time_bnds'.  SPLINTER opens files with decode_times=True,
#                                      so 'time' MUST carry CF time units (xarray does this for datetime64 data).
#      time_bnds      (time, tbnds)    datetime64 sample start / end (not read by SPLINTER; required by CF/EBAS)
#      metadata_time, metadata_time_bnds   same idea for the metadata intervals (not read by SPLINTER)
#    Per measurement variable there are THREE NetCDF variables.  Two naming layouts are accepted:
#
#      CURRENT EBAS layout (EBAS exports since 2026)         LEGACY layout (older EBAS exports / older converters)
#        v_<c>     (time)                                       <c>                (time)
#        qc_<c>    (qc_<c>_flags, time)                         <c>_qc             (<c>_qc_flags, time)
#        meta_<c>  (metadata_time)                              <c>_ebasmetadata   (metadata_time)
#
#      v_<c> / <c>        float64, concentration; missing = NaN.  Attributes: units (e.g. 'ng/m3'; SPLINTER uses it
#                         for axis labels), standard_name, cell_methods='time: mean', ancillary_variables (names of
#                         the two companions) plus the ebas_* attributes of section 4.
#      qc_<c> / <c>_qc    QC flag variable.  NOTE the dimension ORDER: flag dimension FIRST, time second.  Real files:
#                         int32 on disk with _FillValue=0, i.e. "no flag" reads back as NaN.  Attributes
#                         standard_name='status_flag', units='1'.
#      meta_<c> / <c>_ebasmetadata
#                         string; JSON text with the ebas_* metadata valid in each metadata interval (not read by SPLINTER).
#    SPLINTER finds the measurement variables of a file with ebas_series_variables(): "every variable with a time
#    dimension that has a companion QC variable" (v_<c> + qc_<c>, or <c> + <c>_qc).  The component <c> is the variable
#    name without the 'v_' prefix.  Several measurement variables per file are allowed; each is its own series, and
#    the files of one series may even mix the two layouts.  No pre-processing or renaming of EBAS files is needed.
#
# 3. QC FLAGS (EBAS numeric flags) — only these values are interpreted by SPLINTER (see the notebook options
#    handle_flag_780 / handle_flag_781):
#      780 or 147   below detection limit, the measured value is reported
#      781          below detection limit, the value stored in <v> IS the detection limit (MDL)
#    All other values, NaN and 0 mean "no special treatment" (EBAS uses many other codes, e.g. 999 = missing).
#    Observations whose concentration is NaN, zero or negative are dropped (SPLINTER takes ln(c)).
#    An observation can carry SEVERAL flags: the QC variable has one slot per flag (flag dimension) and 780/781/147 can sit
#    in any slot, so the notebook (loader cell) searches ALL slots and collapses them into one mask per MDL flag.  If an
#    observation carries both 781 and 780/147, 781 wins (its stored value is the MDL itself).  Converters may use a
#    single flag slot, which is the simplest correct choice.
#
# 4. GLOBAL ATTRIBUTES (every ebas_* attribute may also be repeated as an attribute of <v>; the variable
#    attribute wins).  Read by SPLINTER:
#      ebas_station_code     series key + titles/file names.  EBAS station code, e.g. 'CA0420G', 'NO0042G'
#      ebas_instrument_type  series key.  e.g. 'high_vol_sampler', 'passive_puf'
#      ebas_matrix           series key.  e.g. 'air', 'air+aerosol', 'aerosol', 'precip+dry_dep'.  Alternative
#                            spellings that should be treated as one matrix are merged through MATRIX_ALIASES in
#                            the notebook inputs cell (e.g. 'air+pm10' -> 'air+aerosol').
#      ebas_platform_code    plot label (e.g. 'CA0420S'); optional
#      ebas_station_gaw_id   plot label (e.g. 'ALT'); optional
#      units / ebas_unit     measurement unit (variable attribute 'units' is what the plots print)
#    Recommended for EBAS compliance (not read by SPLINTER): Conventions='CF-1.8, ACDD-1.3',
#    featureType='timeSeries', title, ebas_component, ebas_laboratory_code, ebas_method_ref,
#    ebas_instrument_name, ebas_station_name, ebas_station_latitude / _longitude / _altitude, ebas_framework_acronym,
#    ebas_data_level, ebas_resolution_code, ebas_sample_duration, ebas_statistics ('arithmetic mean'),
#    ebas_originator, ebas_submitter, ... (full list: gen_ebas_metadata.html).
#    If ebas_station_code / ebas_instrument_type / ebas_matrix is missing, discover_ebas_nc_series falls back
#    (station: ebas_station_gaw_id -> file name -> ebas_platform_code; instrument and matrix: file name) and finally to
#    'UNKNOWN_*' placeholders, and prints what it did.  Fallback values can merge unrelated files into one series (e.g. a
#    converter that wrote the same ebas_platform_code for every site), so always write ebas_station_code,
#    ebas_instrument_type and ebas_matrix.
#
# 5. CONVERTING EXCEL / CSV  ->  SPLINTER-READY NetCDF  (recipe)
#      a. One table per (station, component, matrix, instrument type); columns: sample START and END datetime
#         (UTC), concentration, optional "below detection limit" indicator.
#      b. concentration -> float64, NaN for missing.  time = mid-point of start/end; time_bnds = (start, end).
#      c. QC flag per sample: 781 if only the detection limit is known (store the MDL as the value), 780 if the
#         measured value is below the limit but reported, otherwise 0 (= no flag).  One flag slot is enough.
#      d. Name the measurement variable v_<component> (component: letters/digits/underscore; no spaces), add the
#         companions qc_<component> and meta_<component>, and write the global attributes of section 4.
#      e. write_ebas_style_netcdf() below does exactly this and is the tested reference implementation (it is what
#         excel_template/excel_to_splinter_nc.py uses).  Check a result with discover_ebas_nc_series(folder).
# ═════════════════════════════════════════════════════════════════════════════════════════════════


def ebas_series_variables(ds):
    """
    Find the measurement variables of an opened EBAS-style dataset.

    Returns a list of (component, data_var, qc_var) tuples, e.g. ('HCB', 'v_HCB', 'qc_HCB') for the current EBAS
    layout (v_<c> + qc_<c>) or ('HCB', 'HCB', 'HCB_qc') for the legacy layout (<c> + <c>_qc).
    """
    found = []
    for v in ds.data_vars:
        if 'time' not in ds[v].dims:
            continue
        if f'{v}_qc' in ds.variables:                                    # legacy layout
            found.append((str(v), str(v), f'{v}_qc'))
        elif str(v).startswith('v_') and f'qc_{str(v)[2:]}' in ds.variables:   # current EBAS layout
            found.append((str(v)[2:], str(v), f'qc_{str(v)[2:]}'))
    return found


def discover_ebas_nc_series(input_path, matrix_aliases=None, verbose=True):
    """
    Find every series (station / instrument / component / matrix) in the *.nc files of `input_path`
    from the METADATA INSIDE the files.  File names are not needed (see the structure guide above).

    For every measurement variable (v_<c> with qc_<c>, or <c> with <c>_qc; see ebas_series_variables):
      station_code    <- ebas_station_code (variable attribute, then global) -> ebas_station_gaw_id
                         -> first field of an EBAS-style file name -> ebas_platform_code -> 'UNKNOWN_STATION'
      instrument_type <- ebas_instrument_type -> 4th field of an EBAS-style file name -> 'UNKNOWN_INSTRUMENT'
      matrix          <- ebas_matrix -> 6th field of an EBAS-style file name -> 'UNKNOWN_MATRIX'
                         (then mapped through `matrix_aliases`)
      component       <- the variable name without the 'v_' prefix (<c>)

    Returns (batch_combinations, combo_files, notes)
      batch_combinations : sorted list of (station_code, instrument_type, component, matrix) tuples
      combo_files        : {combination: sorted list of .nc file paths that contain that series}
      notes              : list of (file name, variable, field, source) for every value that had to be taken
                           from somewhere other than the standard ebas_* attributes
    """
    import glob
    import xarray as xr

    matrix_aliases = matrix_aliases or {}
    combo_files, combo_units, notes, skipped = {}, {}, [], []

    for path in sorted(glob.glob(os.path.join(input_path, '*.nc'))):
        base = os.path.basename(path)
        try:
            ds = xr.open_dataset(path, decode_times=False, decode_cf=False)
        except Exception as exc:
            skipped.append((base, f'cannot be opened ({type(exc).__name__}: {exc})'))
            continue
        try:
            glob_attrs = ds.attrs
            name_parts = base.split('.')
            name_ok = len(name_parts) >= 7            # EBAS-style file name: used only as a last-resort fallback
            meas_vars = ebas_series_variables(ds)
            if not meas_vars:
                skipped.append((base, 'no measurement variable (needs v_<name> with a time dimension and a companion '
                                      'qc_<name>, or <name> with <name>_qc)'))
                continue
            for var, data_var, _qc_var in meas_vars:
                var_attrs = ds[data_var].attrs

                def pick(key):
                    val = var_attrs.get(key)
                    if val in (None, ''):
                        val = glob_attrs.get(key)
                    return None if val in (None, '') else str(val).strip()

                def field(label, sources, default):
                    """First non-empty value from `sources` = [('attr', ebas_key) | ('name', file-name field index), ...].
                    The first source is the standard one; using any later source (or the default) is reported in `notes`."""
                    for rank, (kind, key) in enumerate(sources):
                        val = pick(key) if kind == 'attr' else (name_parts[key] if name_ok and name_parts[key] else None)
                        if val:
                            if rank > 0:
                                notes.append((base, var, label, 'file name' if kind == 'name' else key))
                            return val
                    notes.append((base, var, label, 'placeholder'))
                    return default

                station = field('station_code', [('attr', 'ebas_station_code'), ('attr', 'ebas_station_gaw_id'), ('name', 0),
                                                 ('attr', 'ebas_platform_code')], 'UNKNOWN_STATION')
                instrument = field('instrument_type', [('attr', 'ebas_instrument_type'), ('name', 3)], 'UNKNOWN_INSTRUMENT')
                matrix = field('matrix', [('attr', 'ebas_matrix'), ('name', 5)], 'UNKNOWN_MATRIX')
                matrix = matrix_aliases.get(matrix, matrix)
                combo = (station, instrument, var, matrix)
                combo_files.setdefault(combo, []).append(path)
                combo_units.setdefault(combo, set()).add(pick('units') or pick('ebas_unit') or '?')
        finally:
            ds.close()

    for combo in combo_files:
        combo_files[combo] = sorted(set(combo_files[combo]))
    batch_combinations = sorted(combo_files)

    if verbose:
        if notes:
            print('Note: some identifying values were not found in the standard ebas_* attributes:')
            for (label, source), grp in sorted(_group_notes(notes).items()):
                print(f"  {len(grp):5d} x {label:<16s} taken from {source:<18s} e.g. {grp[0][0]}")
            print('  (placeholders / file-name values can merge unrelated files into one series: add the attributes '
                  'ebas_station_code, ebas_instrument_type and ebas_matrix to the files; see the guide in splinter_functions.py)')
        if skipped:
            print(f'Skipped {len(skipped)} file(s):')
            for base, why in skipped[:10]:
                print(f'  {base}: {why}')
            if len(skipped) > 10:
                print(f'  ... and {len(skipped) - 10} more')
        for combo, units in combo_units.items():
            if len(units) > 1:
                print(f"WARNING: series {combo} mixes units {sorted(units)} across files: check before analysing")

    return batch_combinations, combo_files, notes


def _group_notes(notes):
    out = {}
    for base, var, label, source in notes:
        out.setdefault((label, source), []).append((base, var))
    return out


def write_ebas_style_netcdf(path, start_times, end_times, values, flags=None, *, station_code, instrument_type,
                            component, matrix, units, platform_code=None, station_gaw_id=None, station_name=None,
                            latitude=None, longitude=None, altitude_m=None, laboratory_code=None,
                            instrument_name=None, method_ref=None, title=None, extra_ebas_attrs=None,
                            legacy_names=False):
    """
    REFERENCE WRITER: one measurement variable -> one EBAS-style NetCDF file that SPLINTER can read
    (structure described in the guide at the top of this section).  Used by excel_template/excel_to_splinter_nc.py.

    start_times, end_times : sample start / end (anything pandas.to_datetime accepts, interpreted as UTC)
    values                 : concentrations (float, NaN = missing).  Must be > 0 to be used by SPLINTER.
    flags                  : optional integer per sample: 781 (below MDL, value stored = MDL), 780 (below MDL, value
                             reported), 0/None = no flag.  Stored in ONE flag slot.
    component              : EBAS component name (written to ebas_component).  The NetCDF variable name is derived from it
                             by replacing every character other than letters, digits and '_' with '_' (e.g. 'PCB-28+31'
                             -> 'PCB_28_31'); SPLINTER uses that sanitised name as the component.
    legacy_names           : False (default) = current EBAS variable names v_<c> / qc_<c> / meta_<c>;
                             True = old names <c> / <c>_qc / <c>_ebasmetadata.  SPLINTER reads both.
    The file name is irrelevant for SPLINTER; EBAS style would be
    {station}.{start:%Y%m%d%H%M%S}.{created:%Y%m%d%H%M%S}.{instrument_type}.{component}.{matrix}.{period}.{resolution}.
    {lab_instrument}.{lab_method}.lev{N}.nc
    """
    import json
    import re
    import xarray as xr

    t0 = pd.to_datetime(pd.Series(start_times)).reset_index(drop=True)
    t1 = pd.to_datetime(pd.Series(end_times)).reset_index(drop=True)
    vals = np.asarray(values, dtype='float64')
    flg = np.zeros(len(vals), dtype='int32') if flags is None else np.nan_to_num(np.asarray(flags, dtype='float64')).astype('int32')
    order = np.argsort((t0 + (t1 - t0) / 2).values, kind='stable')       # SPLINTER expects time order
    t0, t1, vals, flg = t0.iloc[order].reset_index(drop=True), t1.iloc[order].reset_index(drop=True), vals[order], flg[order]
    tmid = (t0 + (t1 - t0) / 2).values.astype('datetime64[ns]')

    var = re.sub(r'[^0-9A-Za-z_]', '_', str(component))
    if legacy_names:
        v_name, qc_name, meta_name, qc_dim = var, f'{var}_qc', f'{var}_ebasmetadata', f'{var}_qc_flags'
    else:
        v_name, qc_name, meta_name, qc_dim = f'v_{var}', f'qc_{var}', f'meta_{var}', f'qc_{var}_flags'

    ebas = {'ebas_station_code': station_code, 'ebas_platform_code': platform_code or station_code,
            'ebas_instrument_type': instrument_type, 'ebas_component': str(component), 'ebas_matrix': matrix,
            'ebas_unit': units, 'ebas_statistics': 'arithmetic mean'}
    for key, val in (('ebas_station_gaw_id', station_gaw_id), ('ebas_station_name', station_name),
                     ('ebas_station_latitude', latitude), ('ebas_station_longitude', longitude),
                     ('ebas_station_altitude', None if altitude_m is None else f'{altitude_m} m'),
                     ('ebas_laboratory_code', laboratory_code), ('ebas_instrument_name', instrument_name),
                     ('ebas_method_ref', method_ref)):
        if val is not None:
            ebas[key] = str(val)
    ebas.update({k: str(v) for k, v in (extra_ebas_attrs or {}).items()})

    # the same time encoding as current EBAS files (decoded by xarray / cftime without any special handling)
    time_units = {'units': 'days since 1900-01-01T00:00:00Z', 'calendar': 'standard', 'dtype': 'float64'}
    meta_mid = (t0.min() + (t1.max() - t0.min()) / 2)
    ds = xr.Dataset(
        data_vars={
            'time_bnds': (('time', 'tbnds'), np.column_stack([t0.values, t1.values]).astype('datetime64[ns]'),
                          {'long_name': 'time bounds for measurement'}),
            'metadata_time_bnds': (('metadata_time', 'tbnds'),
                                   np.array([[t0.min().to_datetime64(), t1.max().to_datetime64()]], dtype='datetime64[ns]'),
                                   {'long_name': 'time bounds for ebas metadata intervals'}),
            v_name: (('time',), vals, {'units': units, 'cell_methods': 'time: mean',
                                       'ancillary_variables': f'{qc_name} {meta_name}', **ebas}),
            qc_name: ((qc_dim, 'time'), flg[None, :], {'standard_name': 'status_flag', 'units': '1'}),
            meta_name: (('metadata_time',), np.array([json.dumps(ebas, indent=4)]),
                        {'long_name': 'ebas metadata for different time intervals; json encoded'}),
        },
        coords={
            'time': ('time', tmid, {'standard_name': 'time', 'long_name': 'time of measurement', 'axis': 'T', 'bounds': 'time_bnds'}),
            'metadata_time': ('metadata_time', np.array([meta_mid.to_datetime64()], dtype='datetime64[ns]'),
                              {'standard_name': 'time', 'long_name': 'time of ebas metadata intervals', 'axis': 'T',
                               'bounds': 'metadata_time_bnds'}),
        },
        attrs={'Conventions': 'CF-1.8, ACDD-1.3', 'featureType': 'timeSeries',
               'title': title or f'{component} at {station_code}', **ebas},
    )
    encoding = {'time': dict(time_units), 'time_bnds': dict(time_units), 'metadata_time': dict(time_units),
                'metadata_time_bnds': dict(time_units),
                v_name: {'dtype': 'float64', '_FillValue': np.nan},
                qc_name: {'dtype': 'int32', '_FillValue': 0}}      # 0 = no flag (reads back as NaN)
    ds.to_netcdf(path, encoding=encoding)
    return path


#  0. Global Helper Functions

def generate_valid_knot_configurations(t, time_span, breaks_df, StartPad, EndPad, MaxKnotPeriod, MinKnotInterval):
    """
    Generate valid knot configurations using possible knot positions from breaks_df:
    - All combinations of possible knot positions from breaks_df that fulfill requirements

    Parameters:
    -----------
    t : array
        Time values
    time_span : float
        Total time span
    breaks_df : pd.DataFrame
        DataFrame containing possible breakpoint positions
    Returns:
    --------
    list of arrays : Valid knot configurations
    """
    from itertools import combinations

    # Get possible knot positions from breaks_df
    try:
        if breaks_df is not None and not breaks_df.empty:
            possible_knots = sorted(breaks_df['Decimal Year'].astype(float).values)
        else:
            return [[]]
    except:
        return [[]]
    
    # Exclude knots within StartPad years of start and EndPad years of end
    start_limit = t[0] + StartPad
    end_limit = t[-1] - EndPad
    possible_knots = [k for k in possible_knots if k >= start_limit and k <= end_limit]

    max_knots = int(time_span / MaxKnotPeriod)
    min_spacing = MinKnotInterval
    valid_configs = [[]]  # Always include empty configuration (no interior knots)

    # For each number of knots from 1 to max_knots
    for n_knots in range(1, max_knots + 1):
        for knot_combo in combinations(possible_knots, n_knots):
            # Check minimum spacing between knots (endpoints excluded)
            if all((knot_combo[j+1] - knot_combo[j]) >= min_spacing for j in range(len(knot_combo)-1)):
                valid_configs.append(np.array(knot_combo))
    return valid_configs



#  1. Function for change point detection

def detect_changepoints(data_df, data_label, max_breakpoints, use_data_driven=True,
                        pen_value=3, min_size=2, jump_size=1,
                        input_subst=None, station_label=None, visualization=True):
    """
    Perform change point detection on time series data using PELT algorithm with RBF kernel.
    
    Supports two modes:
    1. Data-driven (default): Automatically calculates penalty, min_size, jump based on data size
    2. Fixed parameters: Use the supplied pen_value, min_size, jump_size
    
    Parameters:
    -----------
    data_df : pd.DataFrame
        Input dataframe containing 'ln_c' (log concentration) and 'time_y' (decimal year) columns
    data_label : str
        Label for the data type, e.g., 'raw' or 'cleaned' (used in titles and output names)
    max_breakpoints : int
        Maximum number of candidate breakpoints returned. If PELT detects more, they are
        reduced to this many cluster centres with KMeans.
    use_data_driven : bool, optional
        If True (default), automatically calculate pen, min_size, jump based on log2(n)
        If False, use the provided pen_value, min_size, jump_size parameters
    pen_value, min_size, jump_size : optional
        PELT penalty, minimum segment length and jump (subsampling) step.
        Only used when use_data_driven is False.
    input_subst : str, optional
        Component name for plot title
    station_label : str, optional
        Station label for plot title
    visualization : bool, optional
        Whether to plot the detected breakpoints (default=True)
    
    Returns:
    --------
    dict : Dictionary containing:
        - 'breaks_df': DataFrame with detected breakpoints (Decimal Year)
        - 'break_years_data': List of breakpoint years
        - 'lnc_data': Array of log concentrations
        - 'x_data': Array of time values (decimal years)
        - 'bkps_raw': Raw breakpoint indices from PELT algorithm
        - 'pelt_params': Dict with actual PELT parameters used
    """
    from sklearn.cluster import KMeans
    
    # Extract data
    lnc_data = data_df['ln_c'].dropna().values
    x_data = data_df.loc[data_df['ln_c'].notna(), 'time_y'].values
    
    n = len(lnc_data)
    
    # Determine PELT parameters
    if use_data_driven:
        # Data-driven approach: auto-calculate parameters based on log2(n)
        log2n = np.log2(n)
        min_size = max(2, int(0.5 * log2n))
        pen_value = 0.5 * log2n
        jump_size = max(1, int(0.5 * log2n))
        
        print(f"\n Data-Driven PELT Parameters:")
        print(f"   n={n}, log₂(n)={log2n:.2f}")
        print(f"   min_size={min_size}, pen={pen_value:.2f}, jump={jump_size}")
    else:
        # Fixed parameters: use the values supplied by the caller
        print(f"\n Fixed PELT Parameters:")
        print(f"   n={n}")
        print(f"   min_size={min_size}, pen={pen_value}, jump={jump_size}")
    
    # Stack for PELT (requires 2D input)
    signal = np.column_stack((lnc_data, x_data))
    
    # Run PELT algorithm with RBF kernel
    algo = rpt.Pelt(model="rbf", min_size=min_size, jump=jump_size).fit(signal)
    bkps_raw = algo.predict(pen=pen_value)
    
    # Convert breakpoint indices to decimal years
    break_years_data = [float(x_data[idx-1]) for idx in bkps_raw[:-1]]
    
    # Create DataFrame with results
    breaks_df = pd.DataFrame({
        'Breakpoint #': range(1, len(break_years_data) + 1),
        'Decimal Year': [float(by) for by in break_years_data]
    })
    
    # Plot if requested
    if visualization:
        fig = plt.figure(figsize=(12, 4))
        plt.plot(x_data, lnc_data, label=f'ln_c ({data_label})')
        
        for i, by in enumerate(break_years_data):
            plt.axvline(x=by, color=OKABE_ITO['vermillion'], linestyle='--', alpha=0.7,
                       label='Breakpoint' if i == 0 else None)
        
        title_str = f'{input_subst} – Change Point Detection on ln_c ({data_label})'
        if station_label:
            title_str += f'\n{station_label}'
        plt.title(title_str)
        plt.xlabel('Decimal Year (time_y)')
        plt.ylabel('ln_c')
        plt.legend()
        plt.tight_layout()
        plt.show()
        plt.close(fig)
    
    # Print results
    breaks_text = breaks_df.to_string(index=False)
    print(f'✓ Detected {len(break_years_data)} breakpoints (by decimal year) [{data_label}]:')
    print(breaks_text)
    print("")
    
    # Reduce to max_breakpoints if too many using KMeans
    if len(breaks_df) > max_breakpoints:
        breakpoints = breaks_df["Decimal Year"].astype(float).values.reshape(-1, 1)
        kmeans = KMeans(n_clusters=max_breakpoints, random_state=0).fit(breakpoints)
        refined_breaks = sorted([float(center[0]) for center in kmeans.cluster_centers_])
        
        breaks_df = pd.DataFrame({'Decimal Year': refined_breaks})
        print(f'Too many breakpoints detected. Using KMeans clustering to reduce to {max_breakpoints} breakpoints [{data_label}]:')
        print(breaks_df.to_string(index=False))
    
    return {
        'breaks_df': breaks_df,
        'break_years_data': break_years_data,
        'lnc_data': lnc_data,
        'x_data': x_data,
        'bkps_raw': bkps_raw,
        'pelt_params': {
            'n': n,
            'min_size': min_size,
            'pen': pen_value,
            'jump': jump_size,
            'use_data_driven': use_data_driven
        }
    }
    


#  2. Functions for GAM modeling and analysis

def fourier_basis_1year(t, n_harmonics):
    X_list, labels = [], []
    omega = 2 * np.pi / 1.0
    for k in range(1, n_harmonics + 1):
        X_list.append(np.sin(k * omega * t))
        labels.append(f'sin_1y_h{k}')
        X_list.append(np.cos(k * omega * t))
        labels.append(f'cos_1y_h{k}')
    return np.column_stack(X_list), labels

def create_spline_basis(t, knot_positions):
    if len(knot_positions) == 0:
        return np.column_stack([np.ones_like(t), t])
    basis = [np.ones_like(t), t]
    for knot in knot_positions:
        basis.append(np.maximum(t - knot, 0))
    return np.column_stack(basis)

def fit_gam_model(t, y, n_harmonics, knot_positions):
    X_components = []
    component_indices = {}
    idx = 0
    if n_harmonics > 0:
        X_seas, _ = fourier_basis_1year(t, n_harmonics)
        X_components.append(X_seas)
        component_indices['seasonal'] = (idx, idx + X_seas.shape[1])
        idx += X_seas.shape[1]
    else:
        component_indices['seasonal'] = None
    X_spline = create_spline_basis(t, knot_positions)
    X_components.append(X_spline)
    component_indices['trend'] = (idx, idx + X_spline.shape[1])
    X = np.column_stack(X_components)
    coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
    y_pred = X @ coeffs
    residuals = y - y_pred
    n, p = len(y), X.shape[1]
    rss = np.sum(residuals**2)
    bic = n * np.log(rss / n) + p * np.log(n)
    aic = n * np.log(rss / n) + 2 * p
    aicc = aic + 2 * p * (p + 1) / (n - p - 1) if n - p - 1 > 0 else np.inf     # small-sample corrected AIC
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - rss / ss_tot if ss_tot != 0 else np.nan
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p) if (n - p > 0 and np.isfinite(r2)) else np.nan
    rmse = np.sqrt(rss / n)
    components = {}
    for name, indices in component_indices.items():
        if indices is None:
            components[name] = np.zeros_like(t)
        else:
            s, e = indices
            Xc = X[:, s:e]
            components[name] = Xc @ coeffs[s:e]
    return {
        'coeffs': coeffs, 'y_pred': y_pred, 'residuals': residuals,
        'bic': bic, 'aic': aic, 'aicc': aicc, 'r2': r2, 'adj_r2': adj_r2, 'rmse': rmse,
        'n_params': p, 'components': components, 'knot_positions': knot_positions,
        'component_indices': component_indices, 'X': X,
        'n_harmonics': n_harmonics, 'n_knots': len(knot_positions)
    }


# ─────────────────────────────────────────────────────────────────────────────
# Selection of the "best" model among all fitted candidates
# ─────────────────────────────────────────────────────────────────────────────
# User-facing option names (case-insensitive) -> (internal key, label used in printouts and plots)
MODEL_SELECTION_CRITERIA = {
    'bic':       ('bic',       'lowest BIC'),
    'aic':       ('aic',       'lowest AIC'),
    'aicc':      ('aicc',      'lowest AICc'),
    'r2':        ('r2',        'highest R²'),
    'adjr2':     ('adj_r2',    'highest adjusted R²'),
    'parsimony': ('parsimony', 'parsimony rule (fewest parameters within the BIC tolerance)'),
    'cv':        ('cv',        'lowest cross-validation RMSE'),
}


def resolve_selection_criterion(criterion):
    """Validate the user's criterion name and return (internal key, label)."""
    key = str(criterion).strip().lower().replace('_', '').replace(' ', '').replace('²', '2')
    if key not in MODEL_SELECTION_CRITERIA:
        raise ValueError(f"Unknown model selection criterion {criterion!r}. "
                         "Options: 'BIC' (default), 'AIC', 'AICc', 'R2', 'adjR2', 'parsimony', 'CV'.")
    return MODEL_SELECTION_CRITERIA[key]


def blocked_cv_rmse(X, y, n_folds=5):
    """Blocked (contiguous-in-time) k-fold cross-validation RMSE of a linear model with design matrix X.
    Rows must be in time order. Each fold is one block of consecutive observations that is predicted by a fit to all
    the other blocks, so serial correlation between neighbouring observations cannot leak into the score
    (a random split would flatter flexible models). Knots that fall in the held-out block are extrapolated by the
    neighbouring segments, which is what penalises over-flexible trends."""
    n = len(y)
    n_folds = int(min(max(n_folds, 2), n))
    sq_err = 0.0
    for fold in np.array_split(np.arange(n), n_folds):
        train = np.ones(n, dtype=bool)
        train[fold] = False
        coef = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
        sq_err += np.sum((y[fold] - X[fold] @ coef) ** 2)
    return float(np.sqrt(sq_err / n))


def rank_models(all_models, criterion='BIC', parsimony_delta_bic=2.0):
    """Return the candidate models (light summaries from run_gam_model) sorted best first by the chosen criterion.
    BIC / AIC / AICc / CV: lowest first.  R2 / adjR2: highest first.
    parsimony: every model within `parsimony_delta_bic` BIC units of the best BIC is acceptable; the acceptable model with the
    fewest parameters wins (ties -> lowest BIC); all other models follow in BIC order."""
    key, _ = resolve_selection_criterion(criterion)
    if key in ('bic', 'aic', 'aicc', 'cv'):
        return sorted(all_models, key=lambda m: (m[key] if np.isfinite(m[key]) else np.inf))
    if key in ('r2', 'adj_r2'):
        return sorted(all_models, key=lambda m: -(m[key] if np.isfinite(m[key]) else -np.inf))
    bic_min = min(m['bic'] for m in all_models)
    return sorted(all_models, key=lambda m: (0, m['n_params'], m['bic']) if m['bic'] <= bic_min + parsimony_delta_bic
                  else (1, m['bic'], 0))

def run_gam_model(data_df,
                  breaks_df,
                  model_name,             # str: 'Model1' or 'Model2'
                  data_description,       # str: 'Raw Data' or 'Cleaned Data'
                  input_subst,
                  station_label,
                  station_label_fn,
                  MaxKnotPeriod,
                  MinKnotInterval,
                  StartPad,
                  EndPad,
                  harmonics_range,
                  LastKnotYear=None,
                  _user_EndPad=None,
                  save_plots=False,
                  selection_criterion='BIC',      # 'BIC' (default), 'AIC', 'AICc', 'R2', 'adjR2', 'parsimony', 'CV'
                  parsimony_delta_bic=2.0,        # only used by 'parsimony'
                  cv_folds=5):                    # only used by 'CV'
    """
    execute GAM modeling, print analysis results and plots.
    return: updated dataframe (with added residuals and other columns) and best model dictionary.
    The "best" model is chosen with `selection_criterion` (see rank_models); every fitted model is returned in
    best_model['all_models_sorted'], ordered best first by that criterion.
    """
    criterion_key, criterion_label = resolve_selection_criterion(selection_criterion)
    print("=" * 80)
    print(f"GAM DECOMPOSITION WITH ITERATIVE MODEL SELECTION ({model_name}: {data_description})")
    print(f"Model selection criterion: {criterion_label}")
    print("=" * 80)

    # prepare data
    gam_data = data_df.copy().sort_values('time_y').reset_index(drop=True)
    t = gam_data['time_y'].values
    y = gam_data['ln_c'].values
    time_span = t.max() - t.min()
    n_obs = len(t)

    # process LastKnotYear / EndPad
    if LastKnotYear is not None:
        if LastKnotYear < t[-1]:
            EndPad = t[-1] - LastKnotYear
            print(f"LastKnotYear = {LastKnotYear} → EndPad = {t[-1]:.4f} − {LastKnotYear} = {EndPad:.4f} years ({model_name})")
        else:
            EndPad = _user_EndPad if _user_EndPad is not None else EndPad
            print(f"LastKnotYear = {LastKnotYear} is at or beyond data end ({t[-1]:.4f}); reverting to user EndPad = {EndPad:.4f} yr ({model_name})")

    print(f"Time span: {time_span:.2f} years")
    print(f"Number of observations: {n_obs}")
    print(f"Time range: {t.min():.2f} to {t.max():.2f}")

    # generate valid knot configurations
    valid_knot_configs = generate_valid_knot_configurations(t, time_span, breaks_df, StartPad, EndPad, MaxKnotPeriod, MinKnotInterval)

    print(f"\nTesting {len(harmonics_range)} seasonal harmonic options")
    print(f"Testing {len(valid_knot_configs)} valid knot configurations")
    total_models = len(harmonics_range) * len(valid_knot_configs)
    print(f"Total models to evaluate: {total_models}")

    start_time = time.time()
    all_models = []
    for n_harm in harmonics_range:
        for knot_config in valid_knot_configs:
            try:
                model = fit_gam_model(t, y, n_harm, knot_config)
                light = {k: model[k] for k in ['bic', 'aic', 'aicc', 'r2', 'adj_r2', 'rmse', 'n_params', 'n_harmonics', 'n_knots', 'knot_positions']}
                light.update({'n_harmonics': n_harm, 'n_knots': len(knot_config)})
                light['cv_rmse'] = blocked_cv_rmse(model['X'], y, cv_folds) if criterion_key == 'cv' else np.nan
                all_models.append(light)
            except Exception as e:
                print(f"  Model failed (h={n_harm}, k={len(knot_config)}): {str(e)}")
                continue
    end_time = time.time()
    print(f"\n✓ Fitted {len(all_models)} models successfully in {end_time - start_time:.3f} seconds")

    # Rank all candidates with the chosen criterion (the 'cv' ranking uses the blocked-CV RMSE computed above)
    for m in all_models:
        m['cv'] = m['cv_rmse']
    all_models_sorted = rank_models(all_models, criterion_key, parsimony_delta_bic)
    print("\n" + "=" * 80)
    print(f"TOP 10 MODELS: {criterion_label} ({model_name})")
    print("=" * 80)
    show_cv = criterion_key == 'cv'
    print(f"{'Rank':<6} {'Harm.':<7} {'Knots':<7} {'Params':<8} {'BIC':<11} {'AIC':<11} {'AICc':<11} {'R²':<9} {'adj.R²':<9} {'RMSE':<9}"
          + (f" {'CV RMSE':<9}" if show_cv else ""))
    print("-" * 80)
    for i, m in enumerate(all_models_sorted[:10]):
        print(f"{i+1:<6} {m['n_harmonics']:<7} {m['n_knots']:<7} {m['n_params']:<8} {m['bic']:<11.2f} {m['aic']:<11.2f} {m['aicc']:<11.2f} "
              f"{m['r2']:<9.5f} {m['adj_r2']:<9.5f} {m['rmse']:<9.5f}" + (f" {m['cv_rmse']:<9.5f}" if show_cv else ""))
    if criterion_key == 'r2':
        print("NOTE: R² never decreases when terms are added, so 'highest R²' selects the most complex model allowed (over-fitting).")

    best_light = all_models_sorted[0]
    best_model = fit_gam_model(t, y, best_light['n_harmonics'], best_light['knot_positions'])
    best_model['n_harmonics'] = best_light['n_harmonics']
    best_model['n_knots'] = best_light['n_knots']

    # ─────────────────────────────────────────────────────────────────────────
    # CHECK: If Fourier coefficients are not statistically significant,
    #        re-fit without seasonal component (0 harmonics)
    # ─────────────────────────────────────────────────────────────────────────
    if best_model['n_harmonics'] > 0 and best_model['component_indices']['seasonal'] is not None:
        # Calculate coefficient significance
        try:
            coeffs = best_model['coeffs']
            X = best_model['X']
            residuals = best_model['residuals']
            n_obs, p = len(residuals), X.shape[1]
            
            sigma2 = np.sum(residuals**2) / (n_obs - p)
            cov_matrix = sigma2 * np.linalg.pinv(X.T @ X)
            std_errors = np.sqrt(np.diag(cov_matrix))
            t_stats = coeffs / std_errors
            p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n_obs - p))
            
            # Check seasonal (Fourier) coefficients only
            s, e = best_model['component_indices']['seasonal']
            seas_p_values = p_values[s:e]
            
            # If ALL seasonal coefficients have p >= 0.05, refit with 0 harmonics
            if np.all(seas_p_values >= 0.05):
                print(f"\n⚠ WARNING: Fourier coefficients are not statistically significant")
                print(f"  All p-values >= 0.05 for seasonal component")
                print(f"  Re-fitting model with 0 harmonics (no seasonal component)...")
                
                original_bic = best_model['bic']
                best_model = fit_gam_model(t, y, 0, best_light['knot_positions'])
                best_model['n_harmonics'] = 0
                best_model['n_knots'] = best_light['n_knots']
                
                print(f"  ✓ Model re-fitted without seasonal component")
                print(f"    Original BIC (with {best_light['n_harmonics']} harmonics): {original_bic:.2f}")
                print(f"    New BIC (0 harmonics): {best_model['bic']:.2f}")
                print()
        except (TypeError, ValueError, ZeroDivisionError) as e:
            print(f"\n⚠ WARNING: Error checking Fourier significance: {type(e).__name__}: {e}")
            print(f"  Skipping significance check, using model as-is")
            print()

    print("\n" + "=" * 80)
    print(f"BEST MODEL SELECTED ({model_name})")
    print("=" * 80)
    print(f"Selected by: {criterion_label}")
    print(f"Seasonal harmonics (1-year period): {best_model['n_harmonics']}")
    print(f"Spline knots: {best_model['n_knots']}")
    print(f"Total parameters: {best_model['n_params']}")
    print(f"BIC: {best_model['bic']:.2f}")
    print(f"AIC: {best_model['aic']:.2f}")
    print(f"AICc: {best_model['aicc']:.2f}")
    print(f"R²: {best_model['r2']:.6f}")
    print(f"Adjusted R²: {best_model['adj_r2']:.6f}")
    print(f"RMSE: {best_model['rmse']:.6f}")

    # ---------- save fitted values to gam_data ----------
    gam_data['gam_fitted'] = best_model['y_pred']
    gam_data['gam_residuals'] = best_model['residuals']
    gam_data['gam_seasonal'] = best_model['components']['seasonal']
    gam_data['gam_trend'] = best_model['components']['trend']

    # ---------- confidence intervals ----------
    print("\n" + "=" * 80)
    print(f"CALCULATING 95% CONFIDENCE INTERVALS ({model_name})")
    print("=" * 80)
    n = len(y)
    p = best_model['n_params']
    sigma2 = np.sum(best_model['residuals']**2) / (n - p)
    X = best_model['X']
    cov_matrix = sigma2 * np.linalg.inv(X.T @ X)
    best_model['cov_matrix'] = cov_matrix
    se_fitted = np.sqrt(np.diag(X @ cov_matrix @ X.T))
    t_crit = sp_stats.t.ppf(0.975, n - p)
    best_model['t_critical'] = t_crit
    best_model['ci_lower'] = best_model['y_pred'] - t_crit * se_fitted
    best_model['ci_upper'] = best_model['y_pred'] + t_crit * se_fitted
    best_model['se_fitted'] = se_fitted

    # trend component confidence intervals
    trend_start, trend_end = best_model['component_indices']['trend']
    X_trend = X[:, trend_start:trend_end]
    cov_trend = cov_matrix[trend_start:trend_end, trend_start:trend_end]
    se_trend = np.sqrt(np.diag(X_trend @ cov_trend @ X_trend.T))
    best_model['trend_ci_lower'] = best_model['components']['trend'] - t_crit * se_trend
    best_model['trend_ci_upper'] = best_model['components']['trend'] + t_crit * se_trend
    print(f"✓ 95% confidence intervals calculated for {model_name}")
    print(f"  Critical t-value (df={n-p}): {t_crit:.4f}")

    # ---------- detailed component analysis ----------
    print("\n" + "=" * 80)
    print(f"DETAILED COMPONENT ANALYSIS ({model_name})")
    print("=" * 80)
    trend_comp = best_model['components']['trend']
    deriv = np.gradient(trend_comp, t)
    gam_data['gam_trend_derivative'] = deriv

    # coefficients significance
    coeffs = best_model['coeffs']
    std_errors = np.sqrt(np.diag(cov_matrix))
    t_stats = coeffs / std_errors
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n - p))
    sig = p_values < 0.05

    print("\n" + "-" * 80)
    print(f"COMPONENT 1: SEASONAL (1-YEAR PERIOD) ({model_name})")
    print("-" * 80)
    if best_model['component_indices']['seasonal'] is not None:
        s, e = best_model['component_indices']['seasonal']
        seas_coeffs = coeffs[s:e]
        seas_pvals = p_values[s:e]
        seas_sig = sig[s:e]
        n_h = best_model['n_harmonics']
        print(f"Number of harmonics: {n_h}")
        print(f"Total parameters: {len(seas_coeffs)}")
        print(f"Significant parameters (p < 0.05): {np.sum(seas_sig)}")
        idx = 0
        for k in range(1, n_h + 1):
            sin_c, cos_c = seas_coeffs[idx], seas_coeffs[idx+1]
            amp = np.sqrt(sin_c**2 + cos_c**2)
            phase = np.arctan2(sin_c, cos_c)
            print(f"  Harmonic {k}: sin={sin_c:+.6f}, cos={cos_c:+.6f}, amplitude={amp:.6f}, phase={phase:.4f} rad")
            idx += 2
    else:
        print("No seasonal component in model")

    print("\n" + "-" * 80)
    print(f"COMPONENT 2: TREND (LINEAR SPLINE) ({model_name})")
    print("-" * 80)
    ts, te = best_model['component_indices']['trend']
    trend_coeffs = coeffs[ts:te]
    trend_pvals = p_values[ts:te]
    trend_sig = sig[ts:te]
    print(f"Total parameters: {len(trend_coeffs)}")
    print(f"Significant parameters (p < 0.05): {np.sum(trend_sig)}")
    print(f"Number of knots: {best_model['n_knots']}")
    print(f"  Intercept: {trend_coeffs[0]:+.6f} (p={trend_pvals[0]:.4f}){'*' if trend_sig[0] else ''}")
    print(f"  Linear term: {trend_coeffs[1]:+.6f} (p={trend_pvals[1]:.4f}){'*' if trend_sig[1] else ''}")
    for i, knot in enumerate(best_model['knot_positions']):
        print(f"  Knot at {knot:.2f}: coeff={trend_coeffs[2+i]:+.6f} (p={trend_pvals[2+i]:.4f}){'*' if trend_sig[2+i] else ''}")
    print(f"\nTrend derivative: mean={np.mean(deriv):.6f}, median={np.median(deriv):.6f}, range=[{np.min(deriv):.6f}, {np.max(deriv):.6f}] ln/year")

    # residual diagnostics
    res = best_model['residuals']
    if len(res) >= 50:
        stat, p_norm = stats.kstest(res, stats.norm(loc=res.mean(), scale=res.std()).cdf)
        test_name = "Kolmogorov-Smirnov"
        stat_label = "D"
    else:
        stat, p_norm = stats.shapiro(res)
        test_name = "Shapiro-Wilk"
        stat_label = "W"
    print("\n" + "-" * 80)
    print(f"MODEL DIAGNOSTICS ({model_name})")
    print("-" * 80)
    print(f"Total parameters: {p}")
    print(f"Significant parameters (p < 0.05): {np.sum(sig)}")
    print(f"Residual Normality ({test_name}): {stat_label}={stat:.4f}, p={p_norm:.4f} → {'Normal' if p_norm > 0.05 else 'Not normal'}")

    # ---------- visualization ----------
    fig1, axes = plt.subplots(5, 1, figsize=(16, 15))
    fig1.suptitle(f'{input_subst} – GAM Decomposition - {model_name} - {data_description} (h={best_model["n_harmonics"]}, k={best_model["n_knots"]})\n{station_label}',
                  fontsize=16, fontweight='bold')
    axes[0].scatter(t, y, alpha=0.4, s=20, c='black', label='Observed')
    axes[0].plot(t, best_model['y_pred'], color=OKABE_ITO['vermillion'], lw=2, label='GAM Fit')
    axes[0].set_ylabel('ln(Concentration)')
    axes[0].set_title(f'{data_description} vs GAM Fit (R²={best_model["r2"]:.4f})')
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(t, best_model['components']['seasonal'], color=OKABE_ITO['bluish_green'], lw=1.5)
    axes[1].axhline(0, color='gray', ls='--', alpha=0.5)
    axes[1].set_ylabel('Seasonal'); axes[1].set_title(f'Seasonal Component (1-year Fourier, h={best_model["n_harmonics"]})'); axes[1].grid(alpha=0.3)
    axes[2].plot(t, best_model['components']['trend'], color=OKABE_ITO['vermillion'], lw=2)
    for knot in best_model['knot_positions']:
        axes[2].axvline(knot, color=OKABE_ITO['orange'], ls=':', alpha=0.7)
    axes[2].set_ylabel('Trend'); axes[2].set_title(f'Trend Component (Linear Spline, {best_model["n_knots"]} knots)'); axes[2].grid(alpha=0.3)
    axes[3].plot(t, deriv, color=OKABE_ITO['reddish_purple'], lw=1.5)
    axes[3].axhline(0, color=OKABE_ITO['black'], ls='--', lw=1.5)
    axes[3].set_ylabel('Derivative (ln/year)'); axes[3].set_title('Trend Derivative'); axes[3].grid(alpha=0.3)
    axes[4].scatter(t, best_model['residuals'], alpha=0.5, s=20, c=OKABE_ITO['reddish_purple'])
    axes[4].axhline(0, color=OKABE_ITO['black'], ls='--', lw=1.5)
    axes[4].set_ylabel('Residuals'); axes[4].set_xlabel('Time (years)'); axes[4].set_title(f'Residuals (RMSE={best_model["rmse"]:.6f})'); axes[4].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    if save_plots:
        from splinter_functions import save_plot
        save_plot(fig1, f'GAM_{model_name}_Decomposition_{input_subst}_{station_label_fn}')
    plt.close(fig1)

    fig2, axes2 = plt.subplots(2, 2, figsize=(18, 10))
    fig2.suptitle(f'{input_subst} – GAM Diagnostic Plots - {model_name} - {data_description}\n{station_label}',
                  fontsize=16, fontweight='bold')
    axes2[0,0].scatter(y, best_model['y_pred'], alpha=0.5, s=20, c=OKABE_ITO['blue'])
    axes2[0,0].plot([y.min(), y.max()], [y.min(), y.max()], color=OKABE_ITO['black'], ls='--', lw=1.5)
    axes2[0,0].set_xlabel('Observed ln(Concentration)'); axes2[0,0].set_ylabel('Fitted Values')
    axes2[0,0].set_title(f'R²={best_model["r2"]:.4f}, RMSE={best_model["rmse"]:.6f}'); axes2[0,0].grid(alpha=0.3)
    axes2[0,1].scatter(t, best_model['residuals'], alpha=0.5, s=20, c=OKABE_ITO['blue'])
    axes2[0,1].axhline(0, color=OKABE_ITO['black'], ls='--', lw=1.5)
    axes2[0,1].set_xlabel('Time (years)'); axes2[0,1].set_ylabel('Residuals')
    axes2[0,1].set_title(f'Residuals over Time (std={np.std(best_model["residuals"]):.6f})'); axes2[0,1].grid(alpha=0.3)
    axes2[1,0].hist(best_model['residuals'], bins=40, alpha=0.7, color=OKABE_ITO['blue'], edgecolor='black')
    axes2[1,0].set_xlabel('Residual Value'); axes2[1,0].set_ylabel('Frequency')
    axes2[1,0].set_title(f'Residual Distribution\n{test_name} p={p_norm:.4f}'); axes2[1,0].axvline(0, color=OKABE_ITO['black'], ls='--', lw=1.5); axes2[1,0].grid(alpha=0.3, axis='y')
    stats.probplot(best_model['residuals'], dist="norm", plot=axes2[1,1])
    axes2[1,1].get_lines()[0].set(markerfacecolor=OKABE_ITO['blue'], markeredgecolor=OKABE_ITO['blue'])
    axes2[1,1].get_lines()[1].set_color(OKABE_ITO['vermillion'])
    axes2[1,1].set_title('Q-Q Plot of Residuals'); axes2[1,1].grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    if save_plots:
        save_plot(fig2, f'GAM_{model_name}_Diagnostics_{input_subst}_{station_label_fn}')
    plt.close(fig2)

    # ---------- save residuals to original data frame ----------
    # choose a column name that won't conflict with existing columns
    col_resid = f'{model_name}_residuals'
    data_df[col_resid] = np.nan
    data_df.loc[gam_data.index, col_resid] = best_model['residuals']
    print("\n" + "=" * 80)
    print(f"RESIDUALS SAVED TO DATA DATAFRAME ({model_name})")
    print("=" * 80)
    print(f"Column '{col_resid}' added to data dataframe")
    print(f"Non-NaN values: {data_df[col_resid].notna().sum()}")
    print("=" * 80)
    
    # ---------- summary ----------
    print("\n" + "=" * 80)
    print(f"SUMMARY ({model_name})")
    print("=" * 80)
    print(f"✓ Model components:")
    print(f"  - Seasonal: 1-year Fourier with {best_model['n_harmonics']} harmonics")
    print(f"  - Trend: Linear spline with {best_model['n_knots']} knots")
    print(f"✓ Model performance:")
    print(f"  - BIC: {best_model['bic']:.2f}")
    print(f"  - R²: {best_model['r2']:.6f}")
    print(f"  - RMSE: {best_model['rmse']:.6f}")
    print(f"✓ Execution time: {end_time - start_time:.3f} seconds")
    print("=" * 80)

    # light summaries (bic, aic, aicc, r2, adj_r2, rmse, n_params, n_harmonics, n_knots, knot_positions; cv_rmse when criterion='CV')
    # of every fitted model, best first by the selection criterion
    best_model['all_models_sorted'] = all_models_sorted
    best_model['selection_criterion'] = criterion_key
    best_model['selection_label'] = criterion_label

    # clean up large objects to save memory
    best_model.pop('X', None)
    gc.collect()

    return data_df, best_model



# ─────────────────────────────────────────────────────────────────────────────
# Statistical power / trend detectability
# ─────────────────────────────────────────────────────────────────────────────
from scipy.optimize import brentq as _brentq


def _trend_se(T, sigma, phi, obs_per_year):
    """Std. error of a fitted linear slope (ln units / yr) for T years of regularly sampled data
    with residual SD `sigma` and lag-1 autocorrelation `phi` (AR(1) variance inflation)."""
    return sigma * np.sqrt((1.0 + phi) / (1.0 - phi)) * np.sqrt(12.0 / (obs_per_year * T ** 3))


def _crit_sum(T, phi, obs_per_year, confidence, power):
    """t(1-alpha/2) + t(power); power=0.5 -> just significant. df uses the autocorrelation-reduced sample size."""
    n_eff = max(obs_per_year * T * (1.0 - phi) / (1.0 + phi), 3.0)
    df = n_eff - 2.0
    out = sp_stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df)
    if power > 0.5:
        out += sp_stats.t.ppf(power, df)
    return out


def trend_detection_years(trend_ln_per_year, sigma, phi, obs_per_year, confidence=0.95, power=0.5):
    """Years of monitoring needed before a true linear trend of `trend_ln_per_year` (ln units/yr) is
    detected as significant (two-sided, `confidence`) with probability `power`.
    power=0.5 gives the record length at which the trend just reaches significance on average.
    Returns np.nan if inputs are unusable and np.inf if more than 1000 years would be needed."""
    w = abs(float(trend_ln_per_year))
    if not (np.isfinite(w) and w > 0 and sigma > 0 and obs_per_year > 0):
        return np.nan
    f = lambda T: w / _trend_se(T, sigma, phi, obs_per_year) - _crit_sum(T, phi, obs_per_year, confidence, power)
    lo, hi = 0.05, 1000.0
    if f(lo) >= 0:
        return lo
    if f(hi) < 0:
        return np.inf
    return _brentq(f, lo, hi)


def min_detectable_trend(T, sigma, phi, obs_per_year, confidence=0.95, power=0.8):
    """Smallest |linear trend| (ln units/yr) detectable in T years of data."""
    return _crit_sum(T, phi, obs_per_year, confidence, power) * _trend_se(T, sigma, phi, obs_per_year)


def trend_power(slope, se, df, confidence=0.95):
    """Probability that a two-sided test at `confidence` detects a true slope, given its standard error."""
    if not (np.isfinite(slope) and np.isfinite(se) and se > 0 and df > 0):
        return np.nan
    tc = sp_stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df)
    nc = slope / se
    return float(sp_stats.nct.sf(tc, df, nc) + sp_stats.nct.cdf(-tc, df, nc))


def build_power_summary(residuals, times, seg_periods, seg_slopes, seg_ses, df_resid,
                        trend_pcts=(1, 2, 3, 5, 10), power_target=0.80, confidence=0.95, overall_trend=None):
    """Plain-text statistical-power report for the final SPLINTER model.
    residuals/times : final-model residuals (ln units) and their decimal-year times
    seg_periods     : label per spline segment;  seg_slopes / seg_ses : mean slope (ln/yr) and its SE per segment
    overall_trend   : optional linear slope (ln/yr) of the SPLINTER trend over the whole record
    """
    res = np.asarray(residuals, float)
    t = np.asarray(times, float)
    o = np.argsort(t)
    res, t = res[o], t[o]
    n = len(res)
    record_yr = float(t[-1] - t[0])
    r = n / record_yr if record_yr > 0 else np.nan
    sigma = float(np.sqrt(np.sum(res ** 2) / df_resid)) if df_resid > 0 else float(np.std(res, ddof=1))
    phi_raw = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if n > 3 else 0.0
    phi = float(np.clip(phi_raw if np.isfinite(phi_raw) else 0.0, 0.0, 0.95))
    infl = np.sqrt((1 + phi) / (1 - phi))
    n_eff = n * (1 - phi) / (1 + phi)
    pc = lambda s: 100.0 * np.expm1(s)
    yr = lambda x: 'n/a' if not np.isfinite(x) and not np.isinf(x) else ('> 1000' if np.isinf(x) else f'{x:.1f}')
    conf_pct, pw_pct = f'{confidence * 100:g}', f'{power_target * 100:g}'
    L = []
    bar = '=' * 78
    L += [bar, 'STATISTICAL POWER AND TREND DETECTABILITY (based on the full SPLINTER model fit)', bar, '']
    L += [f'*** YEARS OF MONITORING NEEDED TO DETECT A SIGNIFICANT TREND ({conf_pct}% confidence) ***', '']

    if overall_trend is not None and np.isfinite(overall_trend):
        o50 = trend_detection_years(overall_trend, sigma, phi, r, confidence, 0.5)
        opw = trend_detection_years(overall_trend, sigma, phi, r, confidence, power_target)
        L += [f'  Overall long-term trend (straight line through the SPLINTER trend, {record_yr:.1f} yr): {pc(overall_trend):+.2f} %/yr',
              f'    Years of data needed for a trend of this size to be significant ({conf_pct}% confidence) : {yr(o50):>8s} yr',
              f'    Years of data needed to detect it with {pw_pct}% power ({conf_pct}% confidence)      : {yr(opw):>8s} yr', '']
    if len(seg_slopes):
        s_last = float(seg_slopes[-1])
        y50 = trend_detection_years(s_last, sigma, phi, r, confidence, 0.5)
        ypw = trend_detection_years(s_last, sigma, phi, r, confidence, power_target)
        L += [f'  Most recent trend segment ({seg_periods[-1]}): {pc(s_last):+.1f} %/yr  (ln slope {s_last:+.4f}/yr)',
              f'    Years of data needed for a trend of this size to be significant ({conf_pct}% confidence) : {yr(y50):>8s} yr',
              f'    Years of data needed to detect it with {pw_pct}% power ({conf_pct}% confidence)      : {yr(ypw):>8s} yr',
              f'    (the {record_yr:.1f} yr record analysed here is {"longer" if record_yr >= (ypw if np.isfinite(ypw) else np.inf) else "shorter"} than the {pw_pct}%-power requirement)', '']

    L += [f'  Years of data needed to detect a steady linear trend of a given size ({conf_pct}% confidence):',
          f'  {"Trend (%/yr)":>14s}  {"Significant on average":>24s}  {pw_pct + "% power":>12s}',
          f'  {"":>14s}  {"(50% power), yr":>24s}  {"yr":>12s}']
    for p in trend_pcts:
        w = np.log1p(p / 100.0)
        L.append(f'  {"+/-" + format(p, "g"):>14s}  {yr(trend_detection_years(w, sigma, phi, r, confidence, 0.5)):>24s}  '
                 f'{yr(trend_detection_years(w, sigma, phi, r, confidence, power_target)):>12s}')
    L += ['  (Sized as an increase of p %/yr, i.e. ln(1+p/100) per year; a decline of p %/yr is a slightly',
          '   larger ln trend and needs slightly fewer years.)', '']

    mdt80 = min_detectable_trend(record_yr, sigma, phi, r, confidence, power_target)
    mdt50 = min_detectable_trend(record_yr, sigma, phi, r, confidence, 0.5)
    L += [f'  Smallest steady linear trend detectable over the full {record_yr:.1f} yr record:',
          f'    with {pw_pct}% power : {pc(mdt80):.2f} %/yr',
          f'    with 50% power : {pc(mdt50):.2f} %/yr (trends smaller than this are usually not significant)', '']

    L += ['PER-SEGMENT POWER (using the SPLINTER standard error of each segment slope)', '-' * 78]
    hdr = ['Period', 'Trend %/yr', 'Power achieved', f'Min. detectable %/yr ({pw_pct}% pw)', f'Years to detect ({pw_pct}% pw)']
    rows = []
    for per, s, se in zip(seg_periods, seg_slopes, seg_ses):
        pw = trend_power(s, se, df_resid, confidence)
        mds = (sp_stats.t.ppf(1 - (1 - confidence) / 2, df_resid) + sp_stats.t.ppf(power_target, df_resid)) * se if np.isfinite(se) else np.nan
        rows.append([str(per), f'{pc(s):+.1f}', f'{pw * 100:.0f}%' if np.isfinite(pw) else 'N/A',
                     f'{pc(mds):.1f}' if np.isfinite(mds) else 'N/A',
                     yr(trend_detection_years(s, sigma, phi, r, confidence, power_target))])
    w_ = [max(len(hdr[i]), max((len(rw[i]) for rw in rows), default=0)) for i in range(len(hdr))]
    L.append('  '.join(f'{h:<{w_[i]}}' if i == 0 else f'{h:>{w_[i]}}' for i, h in enumerate(hdr)))
    for rw in rows:
        L.append('  '.join(f'{v:<{w_[i]}}' if i == 0 else f'{v:>{w_[i]}}' for i, v in enumerate(rw)))
    L.append('')

    L += ['NOISE CHARACTERISTICS USED', '-' * 78,
          f'  Observations used in model          : {n}  over {record_yr:.1f} yr  ({r:.1f} per year on average)',
          f'  Residual SD of full SPLINTER fit    : {sigma:.4f} ln units  (about {100 * np.expm1(sigma):.0f}% of the concentration)',
          f'  Lag-1 residual autocorrelation      : {phi_raw:+.3f}' + ('  (set to 0 for the calculation)' if phi_raw < 0 else ''),
          f'  Autocorrelation variance inflation  : x{infl:.2f} on the slope standard error',
          f'  Effective independent observations  : {n_eff:.0f}', '']

    L += ['HOW TO READ THIS', '-' * 78,
          '  * A trend is "detected" when a linear fit to the data has a slope that differs from zero',
          f'    at the {conf_pct}% confidence level (two-sided t-test).',
          '  * The slope standard error is SE = sigma * sqrt((1+phi)/(1-phi)) * sqrt(12 / (r * T^3)), where sigma is',
          '    the residual SD of the full SPLINTER model (trend + seasonal cycle removed), phi the lag-1',
          '    autocorrelation of the residuals, r the number of observations per year and T the record length',
          '    in years (Weatherhead et al., 1998, J. Geophys. Res. 103, 17149). SE falls as T^-1.5, so the',
          '    required record length varies as (noise / trend)^(2/3): halving the trend needs ~1.6x more years.',
          '  * "50% power" = the record length at which a trend of that size just reaches significance on average;',
          f'    "{pw_pct}% power" = the record length at which the trend would be detected in {pw_pct}% of repeated',
          '    monitoring records. Use the latter when planning monitoring.',
          '  * Per-segment "power achieved" uses the same model standard errors as the slope p-values in the',
          '    half-life table; these do not fully allow for autocorrelated noise, so they can be optimistic.',
          '    "Years to detect" uses the autocorrelation-adjusted formula above and is the more cautious figure.',
          '  * Assumptions: regular sampling at the average rate, AR(1) noise, constant noise level and a constant',
          '    trend over T. Changes in trend direction, gaps, or changes in analytical noise make real-world',
          '    detection times longer than these estimates.']
    return '\n'.join(L)
