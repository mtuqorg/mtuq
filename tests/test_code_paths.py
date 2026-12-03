#!/usr/bin/env python

#
# Tests code paths that previously failed whenever they were called
#
# Runs offline; no data files are required. Any files are written to a
# temporary directory.
#
# Usage: python tests/test_code_paths.py  or  pytest tests/test_code_paths.py
#

import builtins
import pickle
import tempfile
import tomllib
import types
import warnings

import numpy as np
import obspy

import mtuq
import mtuq.util
from obspy.core.util.attribdict import AttribDict as ObspyAttribDict
from os.path import dirname, join
from unittest import mock

from mtuq import Dataset, GreensTensorList, Origin, Station
from mtuq.event import CompositeSource, Force, MomentTensor
from mtuq.graphics.uq.hypocenter import plot_likelihood_latlon
from mtuq.greens_tensor.base import GreensTensor
from mtuq.grid import DoubleCoupleGridRegular, FullMomentTensorGridRandom
from mtuq.grid_search import (MTUQDataArray, MTUQDataFrame, grid_search,
    open_ds, _is_mpi_env, _to_dataarray, _to_dataframe)
from mtuq.io.readers import SAC
from mtuq.util.cap import remove_unused_stations
from mtuq.util.math import apply_cov


NPTS = 8
DELTA = 0.1


def _origin():
    return Origin({
        'id': 'EVT',
        'time': obspy.UTCDateTime(2009, 4, 7, 20, 12, 55),
        'latitude': 61.45,
        'longitude': -149.74,
        'depth_in_m': 10000.,
        })


def _station(name, latitude, origin):
    return Station({
        'network': 'XX',
        'station': name,
        'location': '',
        'id': 'XX.%s.' % name,
        'latitude': latitude,
        'longitude': -149.74,
        'npts': NPTS,
        'delta': DELTA,
        'starttime': origin.time,
        'endtime': origin.time + (NPTS-1)*DELTA,
        })


def _trace(name, channel):
    trace = obspy.Trace(np.zeros(NPTS))
    trace.stats.network = 'XX'
    trace.stats.station = name
    trace.stats.channel = channel
    trace.stats.delta = DELTA
    return trace


def _greens(latitudes=(63., 62., 64.), **kwargs):
    """ Builds a GreensTensorList with one tensor per station latitude
    """
    origin = _origin()
    tensors = []
    for _i, latitude in enumerate(latitudes):
        name = 'S%d' % _i
        tensors += [GreensTensor(
            traces=[_trace(name, component) for component in 'ZRT'],
            station=_station(name, latitude, origin),
            origin=origin,
            tags=['units:m'])]
    return GreensTensorList(tensors, id='EVT', **kwargs)


def _dataset(names=('S0', 'S1')):
    """ Builds a Dataset with one stream per station name
    """
    origin = _origin()
    streams = []
    for _i, name in enumerate(names):
        stream = obspy.Stream(
            [_trace(name, 'BH'+component) for component in 'ZRT'])
        stream.station = _station(name, 62.+_i, origin)
        stream.origin = origin
        streams += [stream]
    return Dataset(streams, id='EVT', tags=['units:m'])


def _write_sac_files(path):
    """ Writes one three-component station to SAC files
    """
    for component in 'ZRT':
        trace = _trace('S0', 'BH'+component)
        trace.stats.sac = ObspyAttribDict({
            'stla': 62., 'stlo': -149.74,
            'evla': 61.45, 'evlo': -149.74, 'evdp': 10.,
            'nzyear': 2009, 'nzjday': 97, 'nzhour': 20, 'nzmin': 12,
            'nzsec': 55, 'nzmsec': 0})
        trace.write(join(path, 'XX.S0..BH%s.sac' % component), format='SAC')
    return join(path, '*.sac')


#
# GreensTensorList
#

def test_greens_tensor_list_accepts_tags():
    greens = _greens(tags=['model:test'])
    for tensor in greens:
        assert 'model:test' in tensor.tags


def test_greens_tensor_list_write_and_load():
    greens = _greens()
    with tempfile.TemporaryDirectory() as path:
        filename = join(path, 'greens.pkl')
        greens.write(filename)
        with open(filename, 'rb') as file:
            loaded = pickle.load(file)

    assert type(loaded) is GreensTensorList
    assert [tensor.id for tensor in loaded] == [tensor.id for tensor in greens]
    assert loaded[0].station.latitude == greens[0].station.latitude
    assert loaded[0].origin == greens[0].origin
    assert loaded[0].tags == greens[0].tags


def test_greens_tensor_list_sort_by_distance():
    greens = _greens(latitudes=(63., 62., 64.))
    greens.sort_by_distance()
    distances = [tensor.distance_in_m for tensor in greens]
    assert distances == sorted(distances)
    assert [tensor.station.station for tensor in greens] == ['S1', 'S0', 'S2']


#
# Dataset
#

def test_dataset_write_pickle():
    data = _dataset()
    with tempfile.TemporaryDirectory() as path:
        filename = join(path, 'data.pkl')
        data.write(filename, format='pickle')
        with open(filename, 'rb') as file:
            loaded = pickle.load(file)

    assert type(loaded) is Dataset
    assert [stream.id for stream in loaded] == [stream.id for stream in data]
    assert loaded[0].station.latitude == data[0].station.latitude
    assert loaded[0].origin == data[0].origin
    assert loaded[0].tags == data[0].tags


#
# sources
#

def test_composite_source_of_moment_tensor_and_force():
    source = CompositeSource([
        MomentTensor([1., 2., 3., 4., 5., 6.]),
        Force([7., 8., 9.])])
    assert source.size == 9
    assert np.array_equal(source._array, np.arange(1., 10.))


def test_cast_raises_not_implemented():
    for source in [MomentTensor([1., 1., 1., 0., 0., 0.]), Force([1., 0., 0.])]:
        try:
            source.cast('NED')
        except NotImplementedError as error:
            assert 'up-south-east' in str(error)
        else:
            raise AssertionError('cast() did not raise NotImplementedError')


#
# grid search results
#

def test_open_ds_detects_file_format():
    origins = [_origin()]

    regular = DoubleCoupleGridRegular(npts_per_axis=2, magnitudes=[4.])
    da = _to_dataarray(origins, regular,
        np.arange(regular.size, dtype=float).reshape(-1, 1))

    random = FullMomentTensorGridRandom(npts=5, magnitudes=[4.])
    df = _to_dataframe(origins, random,
        np.arange(random.size, dtype=float).reshape(-1, 1))

    with tempfile.TemporaryDirectory() as path:
        # NetCDF4, as written by MTUQDataArray.save
        da.save(join(path, 'misfit.nc'))
        result = open_ds(join(path, 'misfit.nc'))
        assert type(result) is MTUQDataArray
        assert np.array_equal(result.values, da.values)

        # HDF5, as written by MTUQDataFrame.save
        df.save(join(path, 'misfit.h5'))
        result = open_ds(join(path, 'misfit.h5'))
        assert type(result) is MTUQDataFrame
        assert np.array_equal(result.values, df.values)

        # NetCDF3, which is not an HDF5 file
        da.to_netcdf(join(path, 'misfit3.nc'), format='NETCDF3_64BIT')
        result = open_ds(join(path, 'misfit3.nc'))
        assert type(result) is MTUQDataArray
        assert np.array_equal(result.values, da.values)


#
# math
#

def test_apply_cov_scalar_vector_matrix():
    r = np.array([1., 2., 3.])
    variances = np.array([1., 2., 4.])

    expected = np.sum(r**2/2.)
    assert np.isclose(apply_cov(2., r), expected)
    assert np.isclose(apply_cov(np.float64(2.), r), expected)

    expected = np.sum(r**2/variances)
    assert np.isclose(apply_cov(variances, r), expected)
    assert np.isclose(apply_cov(np.diag(variances), r), expected)


#
# SAC reader
#

def test_sac_read_does_not_modify_tags():
    with tempfile.TemporaryDirectory() as path:
        filenames = _write_sac_files(path)

        tags = ['units:m']
        data = mtuq.read(filenames, format='sac', tags=tags)
        assert tags == ['units:m']
        assert 'origin_type:preliminary' in data[0].tags

        # the default argument must not grow from one call to the next
        mtuq.read(filenames, format='sac')
        mtuq.read(filenames, format='sac')
        assert SAC.read.__defaults__[-1] == []


def test_sac_origin_with_unreadable_event_location():
    class HeadersWithUnreadableLocation(ObspyAttribDict):
        @property
        def evla(self):
            raise ValueError

    with tempfile.TemporaryDirectory() as path:
        _write_sac_files(path)
        stream = obspy.read(join(path, 'XX.S0..BHZ.sac'))

    stream[0].stats.sac = HeadersWithUnreadableLocation(
        dict(stream[0].stats.sac))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        origin = SAC._get_origin(stream, 'EVT')

    assert np.isnan(origin.latitude)
    assert np.isnan(origin.longitude)


#
# graphics
#

def test_plot_likelihood_latlon():
    origin = _origin()
    origins = [origin, origin.copy()]
    origins[1].latitude += 0.1

    grid = DoubleCoupleGridRegular(npts_per_axis=2, magnitudes=[4.])
    values = np.random.default_rng(0).uniform(size=(grid.size, 2))
    da = _to_dataarray(origins, grid, values)

    # records the values that would be plotted, so that no figure is needed
    plotted = {}
    def backend(filename, lon, lat, values, **kwargs):
        plotted['values'] = values

    plot_likelihood_latlon('unused.png', da, origins, var=1.,
        backend=backend)

    assert len(plotted['values']) == 2
    assert np.all(np.isfinite(plotted['values']))
    assert np.all(plotted['values'] > 0.)


#
# CAP weight files
#

def test_remove_unused_stations():
    data = _dataset(names=('S0', 'S1', 'S2'))

    with tempfile.TemporaryDirectory() as path:
        # S0 is used, S1 has all zero weights, S2 is not listed
        filename = join(path, 'weights.dat')
        with open(filename, 'w') as file:
            file.write('EVT.XX.S0..BH 100.0 1 1 1 1 1 0 0 0 0 0 0\n')
            file.write('EVT.XX.S1..BH 150.0 0 0 0 0 0 0 0 0 0 0 0\n')

        remove_unused_stations(data, filename)

    assert [stream.id for stream in data] == ['XX.S0.']


#
# MPI detection
#

def test_grid_search_without_mpi_library():
    # mpi4py raises RuntimeError on import of mpi4py.MPI when it is installed
    # but no MPI library can be loaded
    real_import = builtins.__import__

    def import_without_mpi_library(name, *args, **kwargs):
        if name == 'mpi4py':
            return types.ModuleType('mpi4py')
        if name == 'mpi4py.MPI':
            raise RuntimeError('cannot load MPI library')
        return real_import(name, *args, **kwargs)

    def misfit(data, greens, sources, *args):
        return np.zeros((len(sources), 1))

    origin = _origin()
    grid = DoubleCoupleGridRegular(npts_per_axis=2, magnitudes=[4.])

    with mock.patch('builtins.__import__', import_without_mpi_library):
        assert _is_mpi_env() is False
        assert mtuq.util.is_mpi_env() is False

        results = grid_search(_dataset(), _greens(), misfit, [origin], grid,
            verbose=0, timed=False)

    assert results.size == grid.size


#
# entry points
#

class _EntryPoint(object):
    """ Stands in for importlib.metadata.EntryPoint
    """
    def __init__(self, name, value, loaded):
        self.name = name
        self.value = value
        self.loaded = loaded

    def load(self):
        self.loaded.append(self.name)
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def test_open_db_loads_only_requested_client():
    loaded = []

    def client(path_or_url=None, **kwargs):
        return ('client', path_or_url)

    entry_points = [
        _EntryPoint('SEISCLOUD', ModuleNotFoundError(
            "No module named 'seisgen'"), loaded),
        _EntryPoint('FK', client, loaded),
        ]

    with mock.patch('mtuq._iter_group', lambda group: entry_points):
        assert mtuq.open_db('path', format='fk') == ('client', 'path')
        assert loaded == ['FK']

        try:
            mtuq.open_db('path', format='unknown')
        except ValueError as error:
            assert 'UNKNOWN' in str(error)
            assert 'FK, SEISCLOUD' in str(error)
        else:
            raise AssertionError('Unknown format was not reported')


def test_read_loads_only_requested_reader():
    loaded = []

    def reader(path, **kwargs):
        return ('reader', path)

    entry_points = [
        _EntryPoint('BROKEN', ModuleNotFoundError(
            "No module named 'missing'"), loaded),
        _EntryPoint('SAC', reader, loaded),
        ]

    with mock.patch('mtuq._iter_group', lambda group: entry_points):
        assert mtuq.read('path', format='sac') == ('reader', 'path')
        assert loaded == ['SAC']

        try:
            mtuq.read('path', format='unknown')
        except ValueError as error:
            assert 'BROKEN, SAC' in str(error)
        else:
            raise AssertionError('Unknown format was not reported')


#
# packaging
#

def test_imported_packages_are_declared():
    with open(join(dirname(dirname(__file__)), 'pyproject.toml'), 'rb') as file:
        dependencies = tomllib.load(file)['project']['dependencies']

    for package in ['matplotlib', 'numba', 'six']:
        assert package in dependencies, package



if __name__ == '__main__':
    tests = [function for name, function in list(globals().items())
        if name.startswith('test_') and callable(function)]

    for test in tests:
        print(test.__name__)
        test()

    print('SUCCESS')
