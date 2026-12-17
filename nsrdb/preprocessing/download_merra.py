"""Download MERRA data for cloud, surface, or aerosol properties"""

import argparse
import calendar
import datetime as dt
import os
import tempfile
import time

import earthaccess
import xarray as xr

MAX_ATTEMPTS = 5
RETRY_WAIT = 30


def get_var_list(source):
    """Get list of variables for given source. Source can be either rad, slv,
    aer, or flx"""

    if source.lower() == 'rad':
        VARIABLES = [
            'CLDHGH',
            'CLDLOW',
            'CLDMID',
            'CLDTOT',
            'TAUHIGH',
            'TAULOW',
            'TAUMID',
            'TAUTOT',
        ]

    elif source.lower() == 'slv':
        VARIABLES = [
            'PS',
            'QV2M',
            'T2M',
            'TO3',
            'TQV',
            'U2M',
            'V2M',
            'U10M',
            'V10M',
        ]

    elif source.lower() == 'aer':
        VARIABLES = ['TOTANGSTR', 'TOTEXTTAU', 'TOTSCATAU']

    elif source.lower() == 'flx':
        VARIABLES = ['PRECTOT', 'PRECTOTCORR', 'PRECSNO']

    else:
        msg = (
            f'Unrecognized merra source type: {source}. '
            'This must be either "rad", "slv", "aer", or "flx"'
        )
        raise ValueError(msg)
    return VARIABLES


def get_date(year, day):
    """Get string date format for given year and day"""
    date = dt.datetime(year, 1, 1) + dt.timedelta(day - 1)
    date = date.strftime('%Y%m%d')
    return date


def download_merra(date, source):
    """Download merra file for the given date string (YYYYMMDD) and subset it
    to the variables for the given source"""
    day = f'{date[:4]}-{date[4:6]}-{date[6:8]}'
    results = earthaccess.search_data(
        short_name=f'M2T1NX{source.upper()}',
        version='5.12.4',
        temporal=(f'{day}T00:00:00', f'{day}T23:59:59'),
    )
    if not results:
        print(f'No granule found for {source} on {date}')
        return

    out_dir = f'/projects/pxs/ancillary/merra/tavg1_2d_{source.lower()}_Nx/'
    name = os.path.basename(results[0].data_links()[0])
    outfile = os.path.join(out_dir, name.replace('.nc4', '.SUB.nc'))
    if os.path.exists(outfile):
        print(f'{outfile} already exists')
        return

    print(f'Downloading {outfile}.')
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                (path,) = earthaccess.download(results[:1], tmp_dir)
                break
            except earthaccess.exceptions.DownloadFailure as e:
                if attempt == MAX_ATTEMPTS:
                    print(f'Giving up on {date} after {attempt} tries: {e}')
                    return
                print(f'Attempt {attempt} failed for {date}: {e}')
                time.sleep(RETRY_WAIT * attempt)
        with xr.open_dataset(path) as ds:
            ds[get_var_list(source)].to_netcdf(outfile)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Download MERRA-2 data for a given year and source type.'
    )
    parser.add_argument(
        '--year', type=int, required=True, help='Year to download.'
    )
    parser.add_argument(
        '--source',
        type=str,
        required=True,
        help="""Source type to download. This is either "rad", "slv", "aer",
        or "flx".""",
    )
    args = parser.parse_args()

    # Uses ~/.netrc or EARTHDATA_USERNAME/EARTHDATA_PASSWORD, else prompts
    earthaccess.login()

    days = range(1, 367) if calendar.isleap(args.year) else range(1, 366)

    for day in days:
        date = get_date(args.year, day)
        download_merra(date, args.source)
