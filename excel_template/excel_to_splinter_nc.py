#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
excel_to_splinter_nc.py  -  convert an Excel data template into SPLINTER-ready, EBAS-style NetCDF files.

    python excel_to_splinter_nc.py my_data.xlsx                 # writes ./netcdf_out/*.nc
    python excel_to_splinter_nc.py my_data.xlsx my_output_dir   # choose the output folder
    python excel_to_splinter_nc.py --make-template [file.xlsx]  # write a fresh template (with synthetic example rows)
    python excel_to_splinter_nc.py --check folder_with_nc       # list the series SPLINTER will find in a folder

The workbook needs two sheets (see SPLINTER_data_template.xlsx and its "Instructions" sheet):
    Series   one row per time series: station / instrument / matrix / component / unit (+ optional metadata)
    Data     one row per sample: series_id, start_time, end_time, value, flag
One NetCDF file is written per series, with the current EBAS variable layout (v_<c>, qc_<c>, meta_<c>) that SPLINTER
reads directly.  Times are interpreted as UTC.  Each file is checked with SPLINTER's own discovery function at the end.
"""

import argparse
import os
import re
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # splinter_functions.py lives one folder up
from splinter_functions import write_ebas_style_netcdf, discover_ebas_nc_series   # noqa: E402

SERIES_REQUIRED = ['series_id', 'station_code', 'instrument_type', 'matrix', 'component', 'unit']
SERIES_OPTIONAL = ['station_name', 'platform_code', 'station_gaw_id', 'latitude', 'longitude', 'altitude_m',
                   'instrument_name', 'laboratory_code', 'method_ref', 'data_level', 'originator', 'submitter',
                   'framework', 'comment']
DATA_COLUMNS = ['series_id', 'start_time', 'end_time', 'value', 'flag']

# values offered in the template drop-down lists (any other text is accepted too)
INSTRUMENT_TYPES = ['high_vol_sampler', 'low_vol_sampler', 'passive_puf', 'ads_tube', 'steel_canister']
MATRICES = ['air', 'aerosol', 'air+aerosol', 'pm10', 'precip']
FLAG_HELP = {780: 'below detection limit; the value in the Data sheet is the measured (reported) value',
             781: 'below detection limit; the value in the Data sheet IS the detection limit (MDL)',
             147: 'treated exactly like 780'}


# ───────────────────────────────────────────────────── conversion ─────────────────────────────────────────────────────
def _clean_text(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == '' else str(x).strip()


def _period_code(span_days):
    if span_days >= 330:
        return f'{max(1, round(span_days / 365.25))}y'
    if span_days >= 45:
        return f'{max(1, round(span_days / 30.4))}mo'
    if span_days >= 10:
        return f'{max(1, round(span_days / 7))}w'
    return f'{max(1, round(span_days))}d'


def _resolution_code(sample_days):
    if sample_days >= 27:
        return f'{max(1, round(sample_days / 30.4))}mo'
    if sample_days >= 6.5:
        return f'{max(1, round(sample_days / 7))}w'
    if sample_days >= 0.95:
        return f'{max(1, round(sample_days))}d'
    return f'{max(1, round(sample_days * 24))}h'


def _file_safe(text):
    return re.sub(r'[^0-9A-Za-z_+\-]', '_', str(text))


def read_workbook(xlsx):
    """Return (series_df, data_df) with normalised column names."""
    try:
        series = pd.read_excel(xlsx, sheet_name='Series', dtype=object)
        data = pd.read_excel(xlsx, sheet_name='Data', dtype=object)
    except ValueError as exc:
        raise SystemExit(f"ERROR: the workbook needs sheets named 'Series' and 'Data' ({exc})")
    series.columns = [str(c).strip().lower().rstrip('*').strip() for c in series.columns]
    data.columns = [str(c).strip().lower().rstrip('*').strip() for c in data.columns]
    series = series.dropna(how='all')
    data = data.dropna(how='all')
    missing = [c for c in SERIES_REQUIRED if c not in series.columns]
    if missing:
        raise SystemExit(f"ERROR: 'Series' sheet is missing column(s): {', '.join(missing)}")
    missing = [c for c in DATA_COLUMNS[:4] if c not in data.columns]
    if missing:
        raise SystemExit(f"ERROR: 'Data' sheet is missing column(s): {', '.join(missing)}")
    return series, data


def convert(xlsx, out_dir):
    """Convert every series of the workbook.  Returns (files_written, problems)."""
    series, data = read_workbook(xlsx)
    os.makedirs(out_dir, exist_ok=True)
    problems, written = [], []
    now = datetime.now(timezone.utc)

    ids = [_clean_text(s) for s in series['series_id']]
    for dup in {i for i in ids if i is not None and ids.count(i) > 1}:
        problems.append(f"series_id '{dup}' appears more than once in the 'Series' sheet")
    data = data.copy()
    data['series_id'] = [_clean_text(s) for s in data['series_id']]
    unknown = sorted(set(data['series_id'].dropna()) - set(i for i in ids if i))
    for u in unknown:
        problems.append(f"Data sheet: series_id '{u}' is not defined in the 'Series' sheet (rows ignored)")

    for _, row in series.iterrows():
        sid = _clean_text(row['series_id'])
        if sid is None:
            continue
        meta = {k: _clean_text(row.get(k)) for k in SERIES_REQUIRED[1:] + SERIES_OPTIONAL}
        lacking = [k for k in SERIES_REQUIRED[1:] if meta[k] is None]
        if lacking:
            problems.append(f"[{sid}] required field(s) empty in 'Series' sheet: {', '.join(lacking)} -> series skipped")
            continue

        d = data[data['series_id'] == sid].copy()
        if d.empty:
            problems.append(f"[{sid}] no rows in the 'Data' sheet -> series skipped")
            continue
        d['t0'] = pd.to_datetime(d['start_time'], errors='coerce')
        d['t1'] = pd.to_datetime(d['end_time'], errors='coerce') if 'end_time' in d else pd.NaT
        d['v'] = pd.to_numeric(d['value'], errors='coerce')
        d['f'] = pd.to_numeric(d['flag'], errors='coerce') if 'flag' in d else np.nan
        bad_t = d['t0'].isna()
        if bad_t.any():
            problems.append(f"[{sid}] {int(bad_t.sum())} row(s) with an unreadable start_time were dropped")
            d = d[~bad_t]
        no_end = d['t1'].isna()
        if no_end.any():
            problems.append(f"[{sid}] {int(no_end.sum())} row(s) without end_time: end set equal to start (instantaneous sample)")
            d.loc[no_end, 't1'] = d.loc[no_end, 't0']
        for col in ('t0', 't1'):                                     # UTC, timezone-naive
            if getattr(d[col].dt, 'tz', None) is not None:
                d[col] = d[col].dt.tz_convert('UTC').dt.tz_localize(None)
        neg = d['t1'] < d['t0']
        if neg.any():
            problems.append(f"[{sid}] {int(neg.sum())} row(s) with end_time before start_time were dropped")
            d = d[~neg]
        blank_v = d['v'].isna()
        if blank_v.any():
            problems.append(f"[{sid}] {int(blank_v.sum())} row(s) without a numeric value were dropped (SPLINTER needs a value)")
            d = d[~blank_v]
        nonpos = d['v'] <= 0
        if nonpos.any():
            print(f"  note [{sid}]: {int(nonpos.sum())} value(s) <= 0 are written, but SPLINTER ignores them (it analyses ln(concentration))")
        odd = d['f'].notna() & ~d['f'].isin([0, 147, 780, 781])
        if odd.any():
            print(f"  note [{sid}]: flag value(s) {sorted(set(d.loc[odd, 'f'].astype(int)))} are stored but not interpreted by SPLINTER "
                  "(only 780, 147 and 781 mean 'below detection limit')")
        if d.empty:
            problems.append(f"[{sid}] no usable rows left -> series skipped")
            continue
        if d.duplicated(['t0', 't1']).any():
            print(f"  note [{sid}]: {int(d.duplicated(['t0', 't1']).sum())} duplicate sampling period(s): check your data")

        d = d.sort_values('t0')
        span = (d['t1'].max() - d['t0'].min()).total_seconds() / 86400
        samp = float(np.median((d['t1'] - d['t0']).dt.total_seconds() / 86400))
        level = meta['data_level'] or '2'
        lab = meta['laboratory_code']
        extra = {'ebas_data_definition': 'EBAS_1.1', 'ebas_timezone': 'UTC', 'ebas_data_level': level,
                 'ebas_period_code': _period_code(span), 'ebas_resolution_code': _resolution_code(samp),
                 'ebas_startdate': f"{d['t0'].min():%Y-%m-%dT%H:%M:%S.000000Z}",
                 'ebas_revision_date': f'{now:%Y-%m-%dT%H:%M:%S.000000Z}',
                 'ebas_software': 'SPLINTER excel_to_splinter_nc.py'}
        for key, field in (('ebas_framework_acronym', 'framework'), ('ebas_originator', 'originator'),
                           ('ebas_submitter', 'submitter'), ('comment', 'comment')):
            if meta[field]:
                extra[key] = meta[field]
        method = _file_safe(meta['method_ref'] or 'method')
        if lab and not method.startswith(_file_safe(lab)):          # EBAS style: method_ref normally already starts with the lab code
            method = f"{_file_safe(lab)}_{method}"
        fname = '.'.join([_file_safe(meta['station_code']), f"{d['t0'].min():%Y%m%d%H%M%S}", f'{now:%Y%m%d%H%M%S}',
                          _file_safe(meta['instrument_type']), _file_safe(meta['component']), _file_safe(meta['matrix']),
                          extra['ebas_period_code'], extra['ebas_resolution_code'],
                          f"{_file_safe(lab or 'XX00L')}_{_file_safe(meta['instrument_name'] or 'instrument')}",
                          method, f'lev{level}.nc'])
        try:
            write_ebas_style_netcdf(
                os.path.join(out_dir, fname), d['t0'], d['t1'], d['v'].astype(float).values,
                flags=d['f'].fillna(0).values,
                station_code=meta['station_code'], instrument_type=meta['instrument_type'], component=meta['component'],
                matrix=meta['matrix'], units=meta['unit'], platform_code=meta['platform_code'],
                station_gaw_id=meta['station_gaw_id'], station_name=meta['station_name'],
                latitude=meta['latitude'], longitude=meta['longitude'], altitude_m=meta['altitude_m'],
                laboratory_code=lab, instrument_name=meta['instrument_name'], method_ref=meta['method_ref'],
                extra_ebas_attrs=extra)
        except Exception as exc:                                             # keep going with the other series
            problems.append(f"[{sid}] could not write NetCDF: {type(exc).__name__}: {exc}")
            continue
        written.append(fname)
        print(f"  [{sid}] {meta['station_code']} | {meta['instrument_type']} | {meta['component']} | {meta['matrix']}: "
              f"{len(d)} samples -> {fname}")
    return written, problems


def check_folder(folder):
    combos, _files, _notes = discover_ebas_nc_series(folder, verbose=True)
    print(f"\nSPLINTER will analyse {len(combos)} series found in '{folder}':")
    for i, (stn, ins, comp, mx) in enumerate(combos, 1):
        print(f'  {i:4d}  {stn:<10s} {ins:<18s} {comp:<30s} {mx}')
    return combos


# ───────────────────────────────────────────────────── template ───────────────────────────────────────────────────────
def _synthetic(rng, start, n, step_days, sample_days, level, slope, amp, noise, flag_share=0.0, flag_code=0, mdl=None):
    t = (pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * step_days, unit='D')).floor('D')
    yrs = np.arange(n) * step_days / 365.25
    lnc = np.log(level) + slope * yrs + amp * np.cos(2 * np.pi * (yrs - 0.6)) + rng.normal(0, noise, n)
    c = np.exp(lnc)
    flags = np.zeros(n, dtype=int)
    if flag_share > 0:
        low = np.argsort(c)[: int(n * flag_share)]
        flags[low] = flag_code
        if flag_code == 781:
            c[low] = mdl
    return pd.DataFrame({'start_time': t, 'end_time': t + pd.Timedelta(days=sample_days), 'value': np.round(c, 4),
                         'flag': np.where(flags == 0, None, flags)})


def make_template(path):
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    rng = np.random.default_rng(42)
    ex1 = _synthetic(rng, '2010-01-04', 400, 7, 1, 8.0, -0.06, 0.45, 0.25, 0.08, 780)           # weekly, 1-day samples
    ex2 = _synthetic(rng, '2008-01-01', 44, 91.3, 91, 3.0, -0.10, 0.35, 0.22, 0.12, 781, mdl=0.8)  # quarterly passive samplers
    series_rows = [
        ['EX1', 'XX0001R', 'high_vol_sampler', 'air+aerosol', 'PCB_153', 'pg/m3', 'Example station (SYNTHETIC DATA)',
         'XX0001S', 'EXS', 60.0, 15.0, 100, 'HVS-1', 'XX01L', 'XX01L_example_method', 2, 'Your Name', 'Your Name', 'Example',
         'Synthetic example series: replace or delete'],
        ['EX2', 'XX0001R', 'passive_puf', 'air', 'alpha_HCH', 'pg/m3', 'Example station (SYNTHETIC DATA)',
         'XX0001S', 'EXS', 60.0, 15.0, 100, 'PUF-1', 'XX01L', 'XX01L_example_method', 2, 'Your Name', 'Your Name', 'Example',
         'Synthetic example series with flag 781 (value = detection limit)'],
    ]
    wb = Workbook()

    # Instructions -----------------------------------------------------------------------------------------------
    ws = wb.active
    ws.title = 'Instructions'
    text = [
        ('SPLINTER Excel data template', 'title'),
        ('', None),
        ('What this workbook does', 'h'),
        ('Enter your time series (and their metadata) in the "Series" and "Data" sheets, then run', None),
        ('    python excel_to_splinter_nc.py SPLINTER_data_template.xlsx my_netcdf_folder', 'code'),
        ('The script writes one EBAS-style NetCDF file per series; point SPLINTER (input_path in the notebook) at that folder.', None),
        ('', None),
        ('"Series" sheet: one row per time series (a series = one station + instrument type + component + matrix)', 'h'),
        ('  Required (bold, blue header): series_id, station_code, instrument_type, matrix, component, unit.', None),
        ('  series_id      free label (EX1, A, ...) that links the rows of the Data sheet to the series. Must be unique.', None),
        ('  station_code   EBAS-style code, e.g. NO0042G. Series with the same station_code / instrument_type / component / matrix are one series for SPLINTER.', None),
        ('  instrument_type, matrix   e.g. high_vol_sampler / passive_puf and air / aerosol / air+aerosol (drop-down lists; other text is accepted).', None),
        ('  component      substance name; letters, digits and _ (other characters become _), e.g. PCB_153, alpha_HCH.', None),
        ('  unit           e.g. pg/m3, ng/m3. Keep ONE unit per series (SPLINTER warns if files of a series mix units).', None),
        ('  Optional: station_name, platform_code, station_gaw_id (used in plot labels), latitude, longitude, altitude_m,', None),
        ('  instrument_name, laboratory_code, method_ref, data_level, originator, submitter, framework, comment. All are written into the file metadata.', None),
        ('', None),
        ('"Data" sheet: one row per sample', 'h'),
        ('  series_id    must exist in the Series sheet', None),
        ('  start_time, end_time   sampling period, UTC. Real Excel dates/times or text like 2020-03-15 08:00. SPLINTER uses the mid-point.', None),
        ('  value        concentration in the unit given in the Series sheet; leave a row out (or the cell empty) for no data. SPLINTER takes ln(value), so values must be > 0.', None),
        ('  flag         optional (see the Lists sheet): 780 = below detection limit, value is the measured value;', None),
        ('               781 = below detection limit, value is the detection limit itself (MDL); leave empty otherwise.', None),
        ('               How SPLINTER treats flagged values is set in the notebook (handle_flag_780 / handle_flag_781).', None),
        ('', None),
        ('The two example series (EX1, EX2; station XX0001R) are SYNTHETIC random numbers for testing the workflow only. Delete the rows and enter your data.', 'warn'),
    ]
    for r, (txt, kind) in enumerate(text, 1):
        c = ws.cell(row=r, column=1, value=txt)
        if kind == 'title':
            c.font = Font(size=16, bold=True)
        elif kind == 'h':
            c.font = Font(bold=True, size=12)
        elif kind == 'code':
            c.font = Font(name='Consolas')
        elif kind == 'warn':
            c.font = Font(bold=True, color='C00000')
    ws.column_dimensions['A'].width = 140

    head_fill = PatternFill('solid', fgColor='DDEBF7')
    req_fill = PatternFill('solid', fgColor='9DC3E6')

    # Series ------------------------------------------------------------------------------------------------------
    ss = wb.create_sheet('Series')
    cols = SERIES_REQUIRED + SERIES_OPTIONAL
    for j, name in enumerate(cols, 1):
        c = ss.cell(row=1, column=j, value=name + ('*' if name in SERIES_REQUIRED else ''))
        c.font = Font(bold=True)
        c.fill = req_fill if name in SERIES_REQUIRED else head_fill
        ss.column_dimensions[c.column_letter].width = max(14, len(name) + 4)
    order = ['series_id', 'station_code', 'instrument_type', 'matrix', 'component', 'unit', 'station_name', 'platform_code',
             'station_gaw_id', 'latitude', 'longitude', 'altitude_m', 'instrument_name', 'laboratory_code', 'method_ref',
             'data_level', 'originator', 'submitter', 'framework', 'comment']
    for i, rowvals in enumerate(series_rows, 2):
        for name, val in zip(order, rowvals):
            ss.cell(row=i, column=cols.index(name) + 1, value=val)
    ss.column_dimensions['G'].width = 34
    ss.column_dimensions['T'].width = 50
    ss.freeze_panes = 'A2'
    ss['A1'].comment = Comment('Required columns have a darker blue header. See the Instructions sheet.', 'SPLINTER')

    # Data --------------------------------------------------------------------------------------------------------
    sd = wb.create_sheet('Data')
    for j, (name, w) in enumerate(zip(DATA_COLUMNS, (12, 20, 20, 14, 10)), 1):
        c = sd.cell(row=1, column=j, value=name + ('*' if name != 'flag' else ''))
        c.font = Font(bold=True)
        c.fill = head_fill if name == 'flag' else req_fill
        sd.column_dimensions[c.column_letter].width = w
    r = 2
    for sid, ex in (('EX1', ex1), ('EX2', ex2)):
        for _, rw in ex.iterrows():
            sd.cell(row=r, column=1, value=sid)
            sd.cell(row=r, column=2, value=rw['start_time'].floor('s').to_pydatetime()).number_format = 'yyyy-mm-dd hh:mm'
            sd.cell(row=r, column=3, value=rw['end_time'].floor('s').to_pydatetime()).number_format = 'yyyy-mm-dd hh:mm'
            sd.cell(row=r, column=4, value=float(rw['value']))
            if rw['flag'] is not None and not pd.isna(rw['flag']):
                sd.cell(row=r, column=5, value=int(rw['flag']))
            r += 1
    sd.freeze_panes = 'A2'
    for col in ('B', 'C'):                                   # keep the date format for rows the user adds below
        for rr in range(r, r + 2000):
            sd[f'{col}{rr}'].number_format = 'yyyy-mm-dd hh:mm'

    # Lists + drop-downs ------------------------------------------------------------------------------------------
    sl = wb.create_sheet('Lists')
    sl['A1'], sl['B1'], sl['C1'], sl['E1'], sl['F1'] = 'instrument_type', 'matrix', 'flag', 'flag', 'meaning'
    for c in ('A1', 'B1', 'C1', 'E1', 'F1'):
        sl[c].font = Font(bold=True)
    for i, v in enumerate(INSTRUMENT_TYPES, 2):
        sl.cell(row=i, column=1, value=v)
    for i, v in enumerate(MATRICES, 2):
        sl.cell(row=i, column=2, value=v)
    for i, v in enumerate([780, 781, 147], 2):
        sl.cell(row=i, column=3, value=v)
        sl.cell(row=i, column=5, value=v)
        sl.cell(row=i, column=6, value=FLAG_HELP[v])
    sl.column_dimensions['A'].width = 20
    sl.column_dimensions['B'].width = 14
    sl.column_dimensions['F'].width = 90

    def dropdown(ws_, rng_, formula):
        dv = DataValidation(type='list', formula1=formula, allow_blank=True, showErrorMessage=False)   # other text allowed
        ws_.add_data_validation(dv)
        dv.add(rng_)

    dropdown(ss, 'C2:C500', f'=Lists!$A$2:$A${len(INSTRUMENT_TYPES) + 1}')
    dropdown(ss, 'D2:D500', f'=Lists!$B$2:$B${len(MATRICES) + 1}')
    dropdown(sd, 'E2:E200000', '=Lists!$C$2:$C$4')
    wb.save(path)
    return path


# ───────────────────────────────────────────────────── command line ───────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description='Excel template -> SPLINTER-ready EBAS-style NetCDF files')
    ap.add_argument('xlsx', nargs='?', help='filled-in workbook (.xlsx); with --make-template: the file to create; '
                                            'with --check: the folder to inspect')
    ap.add_argument('out_dir', nargs='?', default='netcdf_out', help='output folder (default: ./netcdf_out)')
    ap.add_argument('--make-template', action='store_true', help='write a new template workbook (with synthetic examples)')
    ap.add_argument('--check', action='store_true', help='list the series SPLINTER finds in a folder of .nc files')
    args = ap.parse_args(argv)

    if args.make_template:
        path = args.xlsx or os.path.join(HERE, 'SPLINTER_data_template.xlsx')
        print('Template written:', make_template(path))
        return 0
    if not args.xlsx:
        ap.print_help()
        return 2
    if args.check:
        return 0 if check_folder(args.xlsx) else 1

    print(f'Reading {args.xlsx}')
    written, problems = convert(args.xlsx, args.out_dir)
    print(f'\n{len(written)} NetCDF file(s) written to {os.path.abspath(args.out_dir)}')
    if problems:
        print('\nProblems found:')
        for p in problems:
            print('  -', p)
    if written:
        print('\nChecking the result with SPLINTER\'s own series discovery:')
        check_folder(args.out_dir)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
