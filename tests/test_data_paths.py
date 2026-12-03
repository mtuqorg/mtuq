#!/usr/bin/env python

#
# Tests how locations of data and Green's functions are resolved
#
# Runs offline; no data files are required. Any files are written to a
# temporary directory.
#
# Usage: python tests/test_data_paths.py  or  pytest tests/test_data_paths.py
#

import os
import tempfile

import obspy

import mtuq
import mtuq.io.clients.syngine
import mtuq.util.syngine
from os.path import join
from unittest import mock

from mtuq import Origin, Station
from mtuq.util import basepath, fullpath


def _environment_without_data_path():
    environment = dict(os.environ)
    environment.pop('MTUQ_DATA_PATH', None)
    return environment


def test_fullpath_without_environment_variable():
    with tempfile.TemporaryDirectory() as base:
        os.makedirs(join(base, 'data', 'examples', 'EVT'))

        with mock.patch.dict(os.environ, _environment_without_data_path(),
                             clear=True),\
             mock.patch('mtuq.util.basepath', return_value=base):

            for args in [
                ('data/examples/EVT/*.[zrt]',),
                ('data', 'examples', 'EVT'),
                ('data/greens_tensor/syngine/cache/',),
                ('data',),
                ('mtuq/graphics/_gmt/cpt', 'polar.cpt'),
                (),
                ]:
                assert fullpath(*args) == join(base, *args)


def test_fullpath_follows_environment_variable():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(join(root, 'examples', 'EVT'))
        os.makedirs(join(root, 'tests', 'greens', 'scak'))

        with mock.patch.dict(os.environ, {'MTUQ_DATA_PATH': root}):
            assert fullpath('data/examples/EVT/*.[zrt]') ==\
                join(root, 'examples', 'EVT', '*.[zrt]')

            assert fullpath('data', 'tests', 'greens', 'scak') ==\
                join(root, 'tests', 'greens', 'scak')

            assert fullpath('data/greens_tensor/syngine/cache/') ==\
                join(root, 'greens_tensor', 'syngine', 'cache', '')

            assert fullpath('data') == root

            # paths outside the data directory are unaffected
            assert fullpath('mtuq/graphics/_gmt/cpt', 'polar.cpt') ==\
                join(basepath(), 'mtuq/graphics/_gmt/cpt', 'polar.cpt')

            assert fullpath() == basepath()


def test_missing_data_error():
    with tempfile.TemporaryDirectory() as root:

        # with MTUQ_DATA_PATH set
        with mock.patch.dict(os.environ, {'MTUQ_DATA_PATH': root}):
            try:
                fullpath('data/examples/EVT/*.[zrt]')
            except FileNotFoundError as error:
                message = str(error)
            else:
                raise AssertionError('Missing data were not reported')

        assert join(root, 'examples', 'EVT') in message
        assert 'MTUQ_DATA_PATH is set' in message
        assert 'bash data/examples/unpack.bash' in message

        # with MTUQ_DATA_PATH not set
        with mock.patch.dict(os.environ, _environment_without_data_path(),
                             clear=True),\
             mock.patch('mtuq.util.basepath', return_value=root):
            try:
                fullpath('data/tests/benchmark_cap/greens/scak')
            except FileNotFoundError as error:
                message = str(error)
            else:
                raise AssertionError('Missing data were not reported')

        assert join(root, 'data', 'tests', 'benchmark_cap', 'greens', 'scak')\
            in message
        assert 'MTUQ_DATA_PATH is not set' in message
        assert 'bash data/tests/download.bash' in message


def test_syngine_cache_default_follows_environment_variable():
    with tempfile.TemporaryDirectory() as root:
        cache_path = join(root, 'greens_tensor', 'syngine', 'cache')
        os.makedirs(cache_path)

        with mock.patch.dict(os.environ, {'MTUQ_DATA_PATH': root}):
            assert os.path.normpath(mtuq.util.syngine._check(None)) ==\
                cache_path


class _StopDownload(Exception):
    pass


def test_download_greens_passes_cache_path():
    origin = Origin({
        'time': obspy.UTCDateTime(2009, 4, 7, 20, 12, 55),
        'latitude': 61.45,
        'longitude': -149.74,
        'depth_in_m': 10000.,
        })

    station = Station({
        'network': 'XX',
        'station': 'S0',
        'location': '',
        'id': 'XX.S0.',
        'latitude': 62.,
        'longitude': -149.74,
        'npts': 8,
        'delta': 0.1,
        'starttime': origin.time,
        'endtime': origin.time + 0.7,
        })

    # stands in for the function that performs the download, recording its
    # arguments rather than contacting syngine
    recorded = {}
    def download(url, model, station, origin, cache_path=None, **kwargs):
        recorded['cache_path'] = cache_path
        raise _StopDownload

    with tempfile.TemporaryDirectory() as cache_path,\
         mock.patch.object(mtuq.io.clients.syngine,
                           'download_unzip_mt_response', download):
        try:
            mtuq.download_greens([station], [origin], model='ak135',
                cache_path=cache_path)
        except _StopDownload:
            pass

    assert recorded['cache_path'] == cache_path



if __name__ == '__main__':
    tests = [function for name, function in list(globals().items())
        if name.startswith('test_') and callable(function)]

    for test in tests:
        print(test.__name__)
        test()

    print('SUCCESS')
